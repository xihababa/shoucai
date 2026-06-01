"""
港股实时扫描器 (HK R4 v1)
========================
- 数据源: ak.stock_hk_spot() (新浪, 容器内 ~20s 全量)
- 判定: 港股 5/5 (rules_hk.py, R4 阈值 8%)
- 提醒: 飞书 webhook (与 A 股共用)
- 窗口: 港股交易时段 09:30-12:00 / 13:00-16:00 (HKT), 每 5 分钟一轮
- 去重: 当日已触发不重复推送

注: Phase 1 快速版, 历史数据仅 80 个交易日 (够 R2 60 日 + 缓冲)

用法:
  python3 hk_scanner.py --mode live           # 实盘 (5min 间隔)
  python3 hk_scanner.py --mode replay --date 2026-05-04  # 回放
  python3 hk_scanner.py --mode once           # 跑一轮即退出
"""
import os, sys, time, json, argparse, traceback
from datetime import datetime, time as dtime
from pathlib import Path
sys.path.insert(0, '/home/mira/.session/108742591507/stock_scanner')

import pandas as pd
import requests
import importlib, rules_hk
importlib.reload(rules_hk)
from rules_hk import evaluate_hk

# ========== 飞书 Webhook ==========
FEISHU_WEBHOOK = os.getenv(
    "FEISHU_WEBHOOK",
    "https://open.larkoffice.com/open-apis/bot/v2/hook/cda84a53-0002-4d14-b3d8-39c4adb0dda5"
)
FEISHU_KEYWORD = os.getenv("FEISHU_KEYWORD", "收菜")

BASE = Path("/home/mira/.session/108742591507")
CACHE = BASE / "stock_scanner" / "cache_hk"
CODES = json.load(open(BASE / "hk_codes.json"))
NAME_MAP = pd.read_csv(BASE / "hk_name_map.csv", index_col=0)
NAME_MAP.index = NAME_MAP.index.astype(str).str.zfill(5)
NAME_MAP = NAME_MAP.iloc[:, 0].to_dict()

# 缓存文件命名 (Phase 1: 80 天)
HIST_START = "20260101"
HIST_END = "20260505"

# R4 阈值
BIGRISE_THRESHOLD = 8.0
AMOUNT_THRESHOLD = 5e7  # 5000 万 HKD


def load_hist(code: str):
    qfq_path = CACHE / f"daily_{code}_{HIST_START}_{HIST_END}.parquet"
    raw_path = CACHE / f"daily_raw_{code}_{HIST_START}_{HIST_END}.parquet"
    if not qfq_path.exists() or not raw_path.exists():
        return None, None
    qfq = pd.read_parquet(qfq_path)
    raw = pd.read_parquet(raw_path)
    qfq["date"] = pd.to_datetime(qfq["date"])
    raw["date"] = pd.to_datetime(raw["date"])
    return qfq.sort_values("date").reset_index(drop=True), raw.sort_values("date").reset_index(drop=True)


def build_today_row_from_spot(spot_row: pd.Series) -> dict:
    return {
        "date": pd.Timestamp.now().normalize(),
        "open": float(spot_row["今开"]),
        "high": float(spot_row["最高"]),
        "low": float(spot_row["最低"]),
        "close": float(spot_row["最新价"]),
        "volume": float(spot_row["成交量"]),
        "amount": float(spot_row["成交额"]),
    }


def evaluate_code_live(code: str, today_row: dict) -> dict:
    qfq, raw = load_hist(code)
    if qfq is None or raw is None or len(qfq) < 65:
        return None
    today_df = pd.DataFrame([today_row])
    qfq_full = pd.concat([qfq, today_df], ignore_index=True)
    raw_full = pd.concat([raw, today_df], ignore_index=True)
    res = evaluate_hk(qfq_full, raw_full, BIGRISE_THRESHOLD, AMOUNT_THRESHOLD)
    if res["all_pass"]:
        yday_close = float(raw["close"].iloc[-1])
        return {
            "code": code,
            "name": NAME_MAP.get(code, ""),
            "close": today_row["close"],
            "yday_close": yday_close,
            "open": today_row["open"],
            "high": today_row["high"],
            "low": today_row["low"],
            "amount": today_row["amount"],
            "pct_close": (today_row["close"] / yday_close - 1) * 100,
            "pct_high": (today_row["high"] / yday_close - 1) * 100,
            "rules": res,
        }
    return None


def fetch_spot_all() -> pd.DataFrame:
    import akshare as ak
    df = ak.stock_hk_spot()
    df["代码"] = df["代码"].astype(str).str.replace("hk", "", regex=False).str.zfill(5)
    df = df[df["代码"].isin(CODES)].reset_index(drop=True)
    # 数值化
    for col in ["最新价", "成交额", "昨收", "最高", "最低", "今开", "成交量"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["最新价", "今开", "最高", "最低"])
    return df


def push_feishu_webhook(hits: list, title_suffix: str = "") -> bool:
    if not hits:
        return False
    rows = ["| 代码 | 名称 | 现价 | 涨跌幅 | 盘中最高 | 成交额(亿HKD) |",
            "|---|---|---|---|---|---|"]
    for h in hits:
        rows.append(
            f"| {h['code']} | {h['name']} | {h['close']:.2f} | "
            f"{h['pct_close']:+.2f}% | {h['pct_high']:+.2f}% | {h['amount']/1e8:.2f} |"
        )
    elements = [
        {"tag": "div", "text": {"tag": "lark_md",
            "content": f"**时间**:{datetime.now():%Y-%m-%d %H:%M:%S}  \n"
                       f"**命中数**:{len(hits)} 支  \n"
                       f"**市场**:港股 (HK)\n---"}},
        {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(rows)}},
        {"tag": "hr"},
        {"tag": "note", "elements": [
            {"tag": "plain_text",
             "content": f"{FEISHU_KEYWORD} · 港股5选5 R4(≥{BIGRISE_THRESHOLD}%) {title_suffix}"}]},
    ]
    card = {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text",
                                 "content": f"🇭🇰 {FEISHU_KEYWORD}·港股信号 ({len(hits)})"},
                       "template": "red"},
            "elements": elements,
        }
    }
    try:
        r = requests.post(FEISHU_WEBHOOK, json=card, timeout=10)
        ok = r.status_code == 200 and r.json().get("code") == 0
        if not ok:
            print(f"  [webhook fail] {r.status_code} {r.text}")
        return ok
    except Exception as e:
        print(f"  [webhook err] {e}")
        return False


def scan_once(verbose: bool = True) -> list:
    """跑一轮全市场扫描, 返回命中列表"""
    t0 = time.time()
    spot = fetch_spot_all()
    if verbose:
        print(f"  [{datetime.now():%H:%M:%S}] 拉取快照 {len(spot)} 支, 耗时 {time.time()-t0:.1f}s")
    hits = []
    for _, row in spot.iterrows():
        code = row["代码"]
        try:
            today = build_today_row_from_spot(row)
            r = evaluate_code_live(code, today)
            if r:
                hits.append(r)
        except Exception:
            continue
    if verbose:
        print(f"  [{datetime.now():%H:%M:%S}] 扫描完成, 命中 {len(hits)} 支, 总耗时 {time.time()-t0:.1f}s")
    return hits


# ========== 实盘模式 ==========
def is_hk_trading_time(now: datetime) -> bool:
    """港股交易时段: 09:30-12:00, 13:00-16:00 (HKT)"""
    t = now.time()
    return (dtime(9, 30) <= t <= dtime(12, 0)) or (dtime(13, 0) <= t <= dtime(16, 0))


def run_live(interval: int = 300):
    sent_today = set()
    print(f"[{datetime.now()}] 港股实时扫描启动, 目标 {len(CODES)} 支, 5 分钟轮询")
    while True:
        now = datetime.now()
        if not is_hk_trading_time(now):
            t = now.time()
            if t > dtime(16, 0):
                print(f"[{now:%H:%M:%S}] 收盘退出")
                break
            if t < dtime(9, 30):
                print(f"[{now:%H:%M:%S}] 未到 09:30, 等待 60s...")
                time.sleep(60)
                continue
            if dtime(12, 0) < t < dtime(13, 0):
                print(f"[{now:%H:%M:%S}] 午休, 等待 60s...")
                time.sleep(60)
                continue
        try:
            hits = scan_once()
            new_hits = [h for h in hits if h["code"] not in sent_today]
            if new_hits:
                push_feishu_webhook(new_hits, title_suffix="(实时)")
                for h in new_hits:
                    sent_today.add(h["code"])
            print(f"  [{datetime.now():%H:%M:%S}] 本轮新增 {len(new_hits)}, 累计 {len(sent_today)}")
        except Exception as e:
            print(f"  [error] {e}")
            traceback.print_exc()
        time.sleep(interval)


# ========== 回放模式 ==========
def run_replay(date_str: str):
    target_date = pd.Timestamp(date_str)
    print(f"[回放] 模拟日期 {date_str}, 扫描 {len(CODES)} 支港股 (R4≥{BIGRISE_THRESHOLD}%)...")
    hits = []
    t0 = time.time()
    for i, code in enumerate(CODES):
        try:
            qfq, raw = load_hist(code)
            if qfq is None or len(qfq) < 65:
                continue
            mask = raw["date"] == target_date
            if not mask.any():
                continue
            idx = raw[mask].index[0]
            if idx < 65:
                continue
            row_raw = raw.iloc[idx]
            today = {
                "date": target_date,
                "open": float(row_raw["open"]),
                "high": float(row_raw["high"]),
                "low": float(row_raw["low"]),
                "close": float(row_raw["close"]),
                "volume": float(row_raw["volume"]),
                "amount": float(row_raw["amount"]),
            }
            qfq_mask = qfq["date"] == target_date
            if not qfq_mask.any():
                continue
            qfq_idx = qfq[qfq_mask].index[0]
            qfq_hist = qfq.iloc[:qfq_idx]
            raw_hist = raw.iloc[:idx]
            qfq_full = pd.concat([qfq_hist, pd.DataFrame([today])], ignore_index=True)
            raw_full = pd.concat([raw_hist, pd.DataFrame([today])], ignore_index=True)
            res = evaluate_hk(qfq_full, raw_full, BIGRISE_THRESHOLD, AMOUNT_THRESHOLD)
            if res["all_pass"]:
                yday_close = float(raw_hist["close"].iloc[-1]) if len(raw_hist) > 0 else today["close"]
                hits.append({
                    "code": code,
                    "name": NAME_MAP.get(code, ""),
                    "close": today["close"],
                    "yday_close": yday_close,
                    "open": today["open"],
                    "high": today["high"],
                    "low": today["low"],
                    "amount": today["amount"],
                    "pct_close": (today["close"] / yday_close - 1) * 100,
                    "pct_high": (today["high"] / yday_close - 1) * 100,
                })
        except Exception:
            continue
        if (i + 1) % 200 == 0:
            print(f"  进度 {i+1}/{len(CODES)} 命中 {len(hits)} 耗时 {time.time()-t0:.1f}s")
    print(f"\n[回放完成] {date_str}: 命中 {len(hits)}, 耗时 {time.time()-t0:.1f}s")
    if hits:
        print("\n命中清单:")
        for h in hits:
            print(f"  {h['code']} {h['name']:<15s} 现价 {h['close']:.2f}  "
                  f"涨 {h['pct_close']:+.2f}%  盘中最高 {h['pct_high']:+.2f}%  "
                  f"成交额 {h['amount']/1e8:.2f} 亿")
    return hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["live", "replay", "once"], default="once")
    ap.add_argument("--date", default="2026-05-04", help="回放日期")
    ap.add_argument("--interval", type=int, default=300, help="实盘轮询间隔(秒), 默认 300=5min")
    ap.add_argument("--push", action="store_true", help="once/replay 模式是否推送飞书")
    args = ap.parse_args()

    if args.mode == "live":
        run_live(args.interval)
    elif args.mode == "once":
        hits = scan_once()
        if hits:
            print("\n命中清单:")
            for h in hits:
                print(f"  {h['code']} {h['name']:<15s} 现价 {h['close']:.2f}  "
                      f"涨 {h['pct_close']:+.2f}%  盘中最高 {h['pct_high']:+.2f}%  "
                      f"成交额 {h['amount']/1e8:.2f} 亿")
            if args.push:
                push_feishu_webhook(hits, title_suffix="(快照)")
                print("已推送飞书")
    else:
        hits = run_replay(args.date)
        if hits and args.push:
            push_feishu_webhook(hits, title_suffix=f"(回放 {args.date})")
