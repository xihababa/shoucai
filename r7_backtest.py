"""
R7 全年回测
==========
对 2024-2025 每个交易日跑 R7 扫描,记录命中,然后统计 T+1/T+3/T+5/T+8 收益分布
与 Elite-A 对比

优化:
- 一次性加载全市场 parquet 到内存 (1284 支)
- 避免重复 IO
- 按日期循环, 在每日切片上算 metrics
"""
import json
import time
import warnings
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
CACHE = BASE / "stock_scanner" / "cache"

# 同 r7_scanner 参数
from r7_scanner import R7_DEFAULT_PARAMS, _check_rules, _rule_order


def load_all(codes):
    """一次性加载全部 raw parquet 到内存。返回 dict: code -> DataFrame"""
    out = {}
    for c in codes:
        files = list(CACHE.glob(f"daily_raw_{c}_*.parquet"))
        if not files:
            continue
        f = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[0]
        try:
            df = pd.read_parquet(f)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
            if len(df) >= 130:
                out[c] = df
        except Exception:
            continue
    return out


def precompute_rollings(df):
    """预计算 rolling 指标,避免每个 target_date 重算"""
    out = df.copy()
    c = out["close"]; v = out["volume"]
    out["ma5"]  = c.rolling(5).mean()
    out["ma10"] = c.rolling(10).mean()
    out["ma20"] = c.rolling(20).mean()
    out["ma60"] = c.rolling(60).mean()
    out["volma20"] = v.rolling(20).mean()
    out["volma60"] = v.rolling(60).mean()
    return out


def metrics_at(df, i, name=""):
    """在索引 i 处计算 metrics(df 已含 ma5/10/20/60/volma20/volma60)"""
    if i < 130:
        return None
    T = df.iloc[i]; prev = df.iloc[i-1]
    close = df["close"]; high = df["high"]; low = df["low"]; vol = df["volume"]
    ma5 = df["ma5"]; ma10 = df["ma10"]; ma20 = df["ma20"]; ma60 = df["ma60"]
    volma20 = df["volma20"]; volma60 = df["volma60"]

    # 找近 30 日低点
    look = 30
    lo_window = df.iloc[i - look : i + 1]
    low_idx = int(lo_window["low"].idxmin())
    days_since_low = i - low_idx

    # 蓄水池
    pre_start = max(0, low_idx - 60)
    pre = df.iloc[pre_start : low_idx + 1]
    if len(pre) < 30:
        return None
    base_range = (pre["high"].max() / pre["low"].min() - 1) * 100
    cross = (
        (close.iloc[pre_start:low_idx+1] > ma20.iloc[pre_start:low_idx+1])
        .astype(int).diff().abs().sum()
    )
    base_chg_start = max(0, i - 80)
    base_chg = (T["close"] / close.iloc[base_chg_start] - 1) * 100
    vol_cv = pre["volume"].std() / pre["volume"].mean() if pre["volume"].mean() else np.nan

    # 位置
    hi60 = high.iloc[i - 59 : i + 1].max()
    pos = T["close"] / hi60 * 100

    rise60 = (T["close"] / close.iloc[i - 60] - 1) * 100
    rise20 = (T["close"] / close.iloc[i - 20] - 1) * 100
    rise5  = (T["close"] / close.iloc[i - 5] - 1) * 100

    # 量能 (T 或 T-1 取大)
    vr_t = T["volume"] / volma20.iloc[i - 1] if not pd.isna(volma20.iloc[i - 1]) else np.nan
    vr_prev = prev["volume"] / volma20.iloc[i - 2] if i >= 2 and not pd.isna(volma20.iloc[i - 2]) else np.nan
    vals = [v for v in [vr_t, vr_prev] if not pd.isna(v)]
    vol_ratio = max(vals) if vals else np.nan
    v60_t = T["volume"] / volma60.iloc[i - 1] if not pd.isna(volma60.iloc[i - 1]) else np.nan
    v60_prev = prev["volume"] / volma60.iloc[i - 2] if i >= 2 and not pd.isna(volma60.iloc[i - 2]) else np.nan
    vals60 = [v for v in [v60_t, v60_prev] if not pd.isna(v)]
    vol_60 = max(vals60) if vals60 else np.nan

    body = (T["close"] - T["open"]) / T["open"] * 100 if T["open"] else 0
    is_yang = T["close"] > T["open"]
    pct3 = close.pct_change().iloc[i - 2 : i + 1] * 100
    has_zt = bool((pct3 >= 9.5).any())

    new20h_t = T["close"] >= high.iloc[i - 19 : i].max() if i >= 20 else False
    new20h_prev = i >= 21 and prev["close"] >= high.iloc[i - 20 : i - 1].max()
    new20h = bool(new20h_t or new20h_prev)

    ma_align = bool(
        not pd.isna(ma60.iloc[i])
        and ma5.iloc[i] > ma10.iloc[i] > ma20.iloc[i] > ma60.iloc[i]
    )

    return {
        "T": T, "prev": prev, "i": i,
        "low_idx": low_idx, "days_since_low": days_since_low,
        "base_range": base_range, "cross": int(cross),
        "base_chg": base_chg, "vol_cv": vol_cv, "pos": pos,
        "rise60": rise60, "rise20": rise20, "rise5": rise5,
        "vol_ratio": vol_ratio, "vol_60": vol_60,
        "body": body, "is_yang": is_yang, "has_zt_3d": has_zt,
        "new20h": new20h, "ma_align": ma_align,
    }


def forward_returns(df, entry_idx):
    """计算 entry_idx 买入后各时点收益"""
    if entry_idx + 8 >= len(df):
        return None
    entry_close = float(df.iloc[entry_idx]["close"])
    if entry_close <= 0:
        return None

    def ret_at(k):
        if entry_idx + k >= len(df):
            return np.nan
        return (float(df.iloc[entry_idx + k]["close"]) / entry_close - 1) * 100

    def max_high_in(k):
        end = min(entry_idx + k + 1, len(df))
        window = df.iloc[entry_idx + 1 : end]
        if len(window) == 0:
            return np.nan
        return (float(window["high"].max()) / entry_close - 1) * 100

    def min_low_in(k):
        end = min(entry_idx + k + 1, len(df))
        window = df.iloc[entry_idx + 1 : end]
        if len(window) == 0:
            return np.nan
        return (float(window["low"].min()) / entry_close - 1) * 100

    return {
        "T+1_close": ret_at(1), "T+3_close": ret_at(3),
        "T+5_close": ret_at(5), "T+8_close": ret_at(8),
        "T+5_high":  max_high_in(5), "T+8_high": max_high_in(8),
        "T+5_low":   min_low_in(5),  "T+8_low":  min_low_in(8),
    }


def run_backtest(years=(2024, 2025), params=None):
    if params is None:
        params = R7_DEFAULT_PARAMS.copy()

    codes = json.load(open(BASE / "target_b_codes.json"))
    print(f"[{time.strftime('%H:%M:%S')}] 加载 {len(codes)} 只股票历史数据...")
    t0 = time.time()
    all_df = load_all(codes)
    print(f"  加载完成 {len(all_df)} 只  耗时 {time.time()-t0:.1f}s")

    print(f"[{time.strftime('%H:%M:%S')}] 预计算 rolling 指标...")
    t0 = time.time()
    all_df = {c: precompute_rollings(df) for c, df in all_df.items()}
    print(f"  完成  耗时 {time.time()-t0:.1f}s")

    # 取任一股票的日期轴
    sample_df = next(iter(all_df.values()))
    all_dates = sample_df["date"].tolist()
    target_dates = [d for d in all_dates
                    if pd.Timestamp(d).year in years
                    and pd.Timestamp(d) <= pd.Timestamp("2026-04-18")]  # 留 8 天前瞻
    print(f"[{time.strftime('%H:%M:%S')}] 将回测 {len(target_dates)} 个交易日")

    order = _rule_order()
    signals = []  # 每条: code, date, metrics, forward_returns
    t_scan = time.time()

    # 按交易日循环
    for di, tdate in enumerate(target_dates):
        for code, df in all_df.items():
            # 找到 tdate 在这只股票的索引
            idx_arr = df.index[df["date"] == tdate]
            if len(idx_arr) == 0:
                continue
            i = int(idx_arr[0])
            m = metrics_at(df, i, code)
            if m is None:
                continue
            r = _check_rules(m, params)
            if all(r.values()):
                fr = forward_returns(df, i)
                if fr is None:
                    continue
                T = m["T"]; prev = m["prev"]
                signals.append({
                    "date": tdate,
                    "code": code,
                    "close": float(T["close"]),
                    "pct": (T["close"] / prev["close"] - 1) * 100,
                    "amount_yi": float(T["amount"]) / 1e8,
                    "rise60": m["rise60"], "rise20": m["rise20"],
                    "pos": m["pos"], "vol_60": m["vol_60"],
                    **fr,
                })
        if (di + 1) % 20 == 0 or di == len(target_dates) - 1:
            print(f"  [{time.strftime('%H:%M:%S')}] 进度 {di+1}/{len(target_dates)}  "
                  f"累计命中 {len(signals)}  耗时 {time.time()-t_scan:.0f}s")

    return pd.DataFrame(signals)


def print_stats(df, label="R7"):
    if df.empty:
        print(f"{label}: 零信号")
        return
    print(f"\n{'='*80}")
    print(f"【{label}】 {len(df)} 笔信号 · 年度分布")
    print(f"{'='*80}")
    df["year"] = pd.to_datetime(df["date"]).dt.year
    print(df.groupby("year").size().to_frame("信号数").to_string())

    print(f"\n--- 收益分布 ---")
    rows = []
    for col, name in [
        ("T+1_close","T+1 收盘"),
        ("T+3_close","T+3 收盘"),
        ("T+5_close","T+5 收盘"),
        ("T+8_close","T+8 收盘"),
        ("T+5_high","T+5 期间最高"),
        ("T+8_high","T+8 期间最高"),
        ("T+5_low","T+5 期间最低"),
        ("T+8_low","T+8 期间最低"),
    ]:
        s = df[col].dropna()
        if len(s) == 0: continue
        rows.append({
            "窗口": name,
            "均值": round(s.mean(), 2),
            "中位": round(s.median(), 2),
            "胜率>0%": f"{(s > 0).mean()*100:.1f}%",
            "≥5%":   f"{(s >= 5).mean()*100:.1f}%",
            "≥8%":   f"{(s >= 8).mean()*100:.1f}%",
            "≥10%":  f"{(s >= 10).mean()*100:.1f}%",
            "≥15%":  f"{(s >= 15).mean()*100:.1f}%",
            "≤-3%":  f"{(s <= -3).mean()*100:.1f}%" if "low" not in col else "",
            "≤-5%":  f"{(s <= -5).mean()*100:.1f}%" if "low" not in col else "",
        })
    stat = pd.DataFrame(rows)
    print(stat.to_string(index=False))


if __name__ == "__main__":
    # 用放宽版默认参数 (和 v4 推荐的一致)
    params = R7_DEFAULT_PARAMS.copy()
    params["base_chg_max"] = 90.0
    params["r20_max"] = 80.0

    print(f"\n{'='*80}")
    print(f"R7 全年回测 (2024-2025) · 基准参数 (base_chg_max=90, r20_max=80)")
    print(f"{'='*80}\n")
    df = run_backtest(years=(2024, 2025), params=params)
    df.to_parquet("r7_backtest_2024_2025.parquet")
    df.to_csv("r7_backtest_2024_2025.csv", index=False, encoding="utf-8-sig")
    print_stats(df, "R7 (2024-2025)")
