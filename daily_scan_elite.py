"""
R6 Pro Elite-A 日频扫描器
==========================
每日收盘后运行,列出当天满足 Elite-A 的个股清单。

规则:
  R1  T 日阴线 close < open
  R2  HC% (high→close) ≥ 6%
  R3  近 5 日内有 ≥7% 大涨
  R4  T 日成交额 ≥ 5 亿
  R5  T 日量比(vs MA20) ≥ 1.5
  R6  60 日涨幅 ∈ [25%, 60%]
  R7  C ≥ MA5
  R8  10 日涨幅 < 30%
  ---- Elite-A 加强 ----
  E1  成交额 ≥ 10 亿
  E2  换手率 ≥ 15%   (需要流通股本)
  E3  60 日涨幅 ∈ [30%, 50%]   (在 R6 内进一步收紧)

数据源:
  - 历史 K 线: AKShare stock_zh_a_hist (前复权)
  - 流通股本: float_shares.parquet (本地缓存)
  - 股票池:   target_b_codes.json   (沪深主板优选池)

用法:
  python3 daily_scan_elite.py                # 扫今天
  python3 daily_scan_elite.py 2026-04-22     # 扫指定日期
"""
import sys
import json
import time
import warnings
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore")

BASE = Path("/home/mira/.session/108742591507")
CACHE_DIR = BASE / "stock_scanner" / "cache"
DAILY_CACHE = BASE / "elite_daily_cache"
DAILY_CACHE.mkdir(exist_ok=True)

# ---------- 阈值 ----------
MIN_HC_PCT = 6.0
LOOKBACK_BIGRISE = 5
MIN_BIGRISE = 7.0
MIN_AMT_BASE = 5e8       # R4
MIN_AMT_ELITE = 10e8     # E1
MIN_VOL_RATIO = 1.5
LOOKBACK_RISE = 60
RISE60_BASE_MIN, RISE60_BASE_MAX = 25.0, 60.0
RISE60_ELITE_MIN, RISE60_ELITE_MAX = 30.0, 50.0
RISE10_MAX = 30.0
MA5_OFFSET_MIN = 0.0
MIN_TURNOVER = 15.0      # E2 (%)


def load_universe():
    """股票池: 优先用 target_b_codes.json,没有则用 float_shares 全量主板。"""
    f1 = BASE / "target_b_codes.json"
    if f1.exists():
        return json.load(open(f1))
    fdf = pd.read_parquet(BASE / "float_shares.parquet")
    return fdf["code"].astype(str).str.zfill(6).tolist()


def load_float_map():
    fdf = pd.read_parquet(BASE / "float_shares.parquet")
    fdf["code"] = fdf["code"].astype(str).str.zfill(6)
    fmap = dict(zip(fdf["code"], fdf["float_shares"]))
    nmap = dict(zip(fdf["code"], fdf["名称"])) if "名称" in fdf.columns else {}
    return fmap, nmap


def rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    dn = -delta.clip(upper=0)
    rs = up.rolling(period).mean() / dn.rolling(period).mean().replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def fetch_hist(code: str, end_date: str) -> pd.DataFrame | None:
    """优先读本地缓存的全量 parquet;若缺失/陈旧则现拉。"""
    # 1) 试本地全量 parquet
    files = list(CACHE_DIR.glob(f"daily_raw_{code}_*.parquet"))
    if files:
        f = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[0]
        try:
            df = pd.read_parquet(f)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
            if df["date"].max() >= pd.Timestamp(end_date):
                return df
        except Exception:
            pass

    # 2) 当日缓存 (避免一天内重复请求)
    cf = DAILY_CACHE / f"{code}_{end_date}.parquet"
    if cf.exists():
        try:
            df = pd.read_parquet(cf)
            df["date"] = pd.to_datetime(df["date"])
            return df.sort_values("date").reset_index(drop=True)
        except Exception:
            pass

    # 3) 现拉(最近 130 天足够算 60 日涨幅)
    try:
        import akshare as ak
        end_dt = pd.Timestamp(end_date)
        start_dt = end_dt - pd.Timedelta(days=180)
        df = ak.stock_zh_a_hist(
            symbol=code, period="daily",
            start_date=start_dt.strftime("%Y%m%d"),
            end_date=end_dt.strftime("%Y%m%d"),
            adjust="qfq",
        )
        if df is None or len(df) == 0:
            return None
        cm = {"日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
              "最低": "low", "成交量": "volume", "成交额": "amount"}
        df = df.rename(columns=cm)[["date", "open", "high", "low", "close", "volume", "amount"]]
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        df.to_parquet(cf, index=False)
        return df
    except Exception:
        return None


def evaluate(code: str, df: pd.DataFrame, target_date: pd.Timestamp,
             float_map: dict, name_map: dict) -> dict | None:
    """对单只股票在 target_date 评估 R6 Pro + Elite-A。返回命中记录或 None。"""
    if df is None or len(df) < 80:
        return None
    sub = df[df["date"] <= target_date].reset_index(drop=True)
    if len(sub) < 80 or sub.iloc[-1]["date"] != target_date:
        return None
    i = len(sub) - 1
    T = sub.iloc[i]
    prev = sub.iloc[i - 1]

    pct = sub["close"].pct_change() * 100
    vol_ma20 = sub["volume"].rolling(20).mean()
    ma5 = sub["close"].rolling(5).mean()
    rsi14 = rsi(sub["close"], 14)

    HC = (T["high"] - T["close"]) / T["close"] * 100

    # R1-R8
    if T["close"] >= T["open"]:
        return None
    if HC < MIN_HC_PCT:
        return None
    win5 = pct.iloc[i - LOOKBACK_BIGRISE: i]
    if not (win5 >= MIN_BIGRISE).any():
        return None
    if T["amount"] < MIN_AMT_BASE:
        return None
    v_ma20 = vol_ma20.iloc[i - 1]
    if pd.isna(v_ma20) or T["volume"] < v_ma20 * MIN_VOL_RATIO:
        return None
    rise60 = (T["close"] / sub.iloc[i - LOOKBACK_RISE]["close"] - 1) * 100
    if not (RISE60_BASE_MIN <= rise60 <= RISE60_BASE_MAX):
        return None
    c_vs_ma5 = (T["close"] / ma5.iloc[i] - 1) * 100
    if c_vs_ma5 < MA5_OFFSET_MIN:
        return None
    rise10 = (T["close"] / sub.iloc[i - 10]["close"] - 1) * 100
    if rise10 >= RISE10_MAX:
        return None

    # Elite-A
    if T["amount"] < MIN_AMT_ELITE:
        return None
    if not (RISE60_ELITE_MIN <= rise60 <= RISE60_ELITE_MAX):
        return None
    float_sh = float_map.get(code)
    if not float_sh or pd.isna(float_sh):
        return None
    turnover = T["volume"] * 100 / float_sh * 100
    if turnover < MIN_TURNOVER:
        return None

    return {
        "code": code,
        "name": name_map.get(code, ""),
        "date": target_date.strftime("%Y-%m-%d"),
        "open": round(T["open"], 2),
        "high": round(T["high"], 2),
        "low": round(T["low"], 2),
        "close": round(T["close"], 2),
        "yday_close": round(prev["close"], 2),
        "pct_T": round((T["close"] / prev["close"] - 1) * 100, 2),
        "intraday_high_pct": round((T["high"] / prev["close"] - 1) * 100, 2),
        "HC_pct": round(HC, 2),
        "amt_yi": round(T["amount"] / 1e8, 2),
        "vol_ratio": round(T["volume"] / v_ma20, 2),
        "turnover_pct": round(turnover, 2),
        "rsi14": round(rsi14.iloc[i], 1) if not pd.isna(rsi14.iloc[i]) else None,
        "c_vs_ma5_pct": round(c_vs_ma5, 2),
        "rise10_pct": round(rise10, 1),
        "rise60_pct": round(rise60, 1),
    }


def scan_one(args):
    code, target_date, float_map, name_map = args
    try:
        df = fetch_hist(code, target_date.strftime("%Y-%m-%d"))
        return evaluate(code, df, target_date, float_map, name_map)
    except Exception:
        return None


def resolve_target_date(arg: str | None, all_dates: list[pd.Timestamp]) -> pd.Timestamp:
    """把 'today' / 'YYYY-MM-DD' 解析到最近一个可用交易日。"""
    if arg is None or arg == "today":
        cand = pd.Timestamp.now().normalize()
    else:
        cand = pd.Timestamp(arg)
    avail = [d for d in all_dates if d <= cand]
    if not avail:
        raise SystemExit(f"找不到 ≤{cand.date()} 的交易日")
    return max(avail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date", nargs="?", default=None,
                    help="目标日期 YYYY-MM-DD,默认今天(自动回退到最近交易日)")
    ap.add_argument("--workers", type=int, default=16, help="并发线程数")
    ap.add_argument("--no-cache-only", action="store_true",
                    help="允许现拉行情(默认仅用本地缓存,速度快)")
    args = ap.parse_args()

    print(f"[{time.strftime('%H:%M:%S')}] R6 Pro Elite-A 日频扫描器")

    universe = load_universe()
    float_map, name_map = load_float_map()
    print(f"  股票池: {len(universe)} 只 | 流通股本表: {len(float_map)} 条")

    # 用上证指数确定最近交易日
    sh = pd.read_parquet(BASE / "index_sh.parquet")
    sh["date"] = pd.to_datetime(sh["date"])
    target_date = resolve_target_date(args.date, sh["date"].tolist())
    print(f"  目标日期: {target_date.date()}")

    # 扫描
    t0 = time.time()
    hits = []
    tasks = [(c, target_date, float_map, name_map) for c in universe]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(scan_one, t): t[0] for t in tasks}
        done = 0
        for fut in as_completed(futs):
            done += 1
            r = fut.result()
            if r:
                hits.append(r)
            if done % 300 == 0:
                print(f"  [{time.strftime('%H:%M:%S')}] 进度 {done}/{len(tasks)}  命中 {len(hits)}")

    elapsed = time.time() - t0
    print(f"\n[完成] 耗时 {elapsed:.1f}s  命中 {len(hits)} 笔\n")

    if not hits:
        print("当日无 Elite-A 信号")
        return

    out = pd.DataFrame(hits).sort_values(
        ["amt_yi", "turnover_pct"], ascending=[False, False]
    ).reset_index(drop=True)

    cols = ["code", "name", "close", "pct_T", "intraday_high_pct", "HC_pct",
            "amt_yi", "vol_ratio", "turnover_pct", "rsi14",
            "c_vs_ma5_pct", "rise10_pct", "rise60_pct"]
    print(out[cols].to_string(index=False))

    # 保存
    out_csv = BASE / f"elite_signal_{target_date.strftime('%Y%m%d')}.csv"
    out.to_csv(out_csv, index=False)
    print(f"\n保存: {out_csv.name}")


if __name__ == "__main__":
    main()
