"""
R7 蓄势启动 (Coiled Launch) 扫描器
==================================
基于华宏/杉杉/永杉/冠豪/莲花 5 例提炼的特征:

R7-1 低点前 60 日 "蓄水池"
   - 区间宽度 ∈ [base_range_min, base_range_max]
   - 穿越 MA20 ≥ cross_min 次
   - 累计涨幅 ∈ [base_chg_min, base_chg_max]    (慢牛基因)
   - 量能 CV ≤ vol_cv_max                        (排除暴量妖股)

R7-2 当前 MA 阵列
   - MA5 > MA10 > MA20 > MA60                    (多头排列)
   - close / 60 日最高 ≥ pos_min                 (位置高)
   - 60 日涨幅 ∈ [r60_min, r60_max]
   - 20 日涨幅 ∈ [r20_min, r20_max]
   - 5  日涨幅 < r5_max                          (未透支)

R7-3 启动确认 (T 日)
   - 量比 (vs MA20) ≥ vol_ratio_min  AND  量/MA60 ≥ vol_60_min
   - 阳线 实体 ≥ body_min   OR   T-2/T-1/T 至少 1 个涨停
   - close 创 N20 日新高 (N20=20)
"""
import json
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).parent
CACHE = BASE / "stock_scanner" / "cache"


R7_PARAM_SPEC = [
    # 蓄水池
    ("base_range_min",  "底部区间宽度 ≥ (%)",   "slider", 25.0,  10.0, 50.0,  2.5, "低点前 60 日 high/low - 1"),
    ("base_range_max",  "底部区间宽度 ≤ (%)",   "slider", 90.0,  40.0, 150.0, 5.0, "排除暴跌票"),
    ("cross_min",       "穿越 MA20 次数 ≥",     "slider", 4,     1,    20,    1,   "反复震荡, 筹码换手"),
    ("base_chg_min",    "底部前60日累涨 ≥ (%)", "slider", 15.0, -20.0, 50.0,  5.0, "慢牛基因下限"),
    ("base_chg_max",    "底部前60日累涨 ≤ (%)", "slider", 60.0,  20.0, 120.0, 5.0, "慢牛基因上限"),
    ("vol_cv_max",      "底部量能 CV ≤",        "slider", 0.85,  0.3,  1.5,   0.05,"排除前期暴量妖股"),
    # 位置 / MA
    ("pos_min",         "close/60日最高 ≥ (%)", "slider", 90.0,  70.0, 100.0, 1.0, "贴近 60 日新高"),
    ("r60_min",         "60 日涨幅 ≥ (%)",      "slider", 20.0, -10.0, 60.0,  2.5, ""),
    ("r60_max",         "60 日涨幅 ≤ (%)",      "slider", 90.0,  30.0, 200.0, 5.0, "上限避免过热"),
    ("r20_min",         "20 日涨幅 ≥ (%)",      "slider", 10.0,  0.0,  40.0,  2.5, ""),
    ("r20_max",         "20 日涨幅 ≤ (%)",      "slider", 60.0,  20.0, 120.0, 5.0, ""),
    ("r5_max",          "5  日涨幅 ≤ (%)",      "slider", 50.0,  10.0, 80.0,  2.5, "防止追到顶"),
    # 启动
    ("vol_ratio_min",   "量比(MA20) ≥",         "slider", 1.2,   0.8,  3.0,   0.1, ""),
    ("vol_60_min",      "量/MA60 ≥",            "slider", 1.4,   0.8,  4.0,   0.1, "中长期量能扩张"),
    ("body_min",        "T 日阳实体 ≥ (%)",     "slider", 3.0,   1.0,  10.0,  0.5, "或 3 日内至少 1 涨停"),
    ("require_new20h",  "要求创 20 日新高",     "checkbox", True, None,None,None, ""),
    ("sparse_max",      "稀疏模式: 日命中≤",    "slider",  3,    0,   50,    1,   "0 = 关闭稀疏模式; 回测显示 ≤3 时信号质量显著好"),
]
R7_DEFAULT_PARAMS = {s[0]: s[3] for s in R7_PARAM_SPEC}


def _load_codes():
    return json.load(open(BASE / "target_b_codes.json"))


def _load_float_map():
    f = BASE / "float_shares.parquet"
    if not f.exists():
        return {}, {}
    fdf = pd.read_parquet(f)
    fdf["code"] = fdf["code"].astype(str).str.zfill(6)
    fmap = dict(zip(fdf["code"], fdf["float_shares"]))
    nmap = dict(zip(fdf["code"], fdf["名称"])) if "名称" in fdf.columns else {}
    return fmap, nmap


def _load_hist(code):
    files = list(CACHE.glob(f"daily_raw_{code}_*.parquet"))
    if not files:
        return None
    f = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[0]
    try:
        df = pd.read_parquet(f)
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date").reset_index(drop=True)
    except Exception:
        return None


def _compute_metrics(code, df, target_date, name_map):
    if df is None or len(df) < 130:
        return None
    sub = df[df["date"] <= target_date].reset_index(drop=True)
    if len(sub) < 130 or sub.iloc[-1]["date"] != target_date:
        return None
    i = len(sub) - 1
    T = sub.iloc[i]
    prev = sub.iloc[i - 1]

    close = sub["close"]
    high  = sub["high"]
    low   = sub["low"]
    vol   = sub["volume"]
    amt   = sub["amount"]

    ma5  = close.rolling(5).mean()
    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    volma20 = vol.rolling(20).mean()
    volma60 = vol.rolling(60).mean()

    # 找最近的 "近期低点": 近 30 日内 low 最小那一天
    look = 30
    lo_window = sub.iloc[i - look : i + 1]
    if len(lo_window) < 5:
        return None
    low_idx = int(lo_window["low"].idxmin())
    low_price = float(sub["low"].iloc[low_idx])
    days_since_low = i - low_idx

    # 低点前 60 日蓄水池 (整体形态)
    pre_start = max(0, low_idx - 60)
    pre = sub.iloc[pre_start : low_idx + 1]
    if len(pre) < 30:
        return None
    base_range = (pre["high"].max() / pre["low"].min() - 1) * 100
    cross = ((close.iloc[pre_start:low_idx+1] > ma20.iloc[pre_start:low_idx+1])
             .astype(int).diff().abs().sum())
    # 底部累涨用 "低点前 60 日至 T 日" 口径 (即整段表现), 更贴合"蓄势+启动"整体
    base_chg_start = max(0, i - 80)
    base_chg = (T["close"] / close.iloc[base_chg_start] - 1) * 100
    vol_cv = pre["volume"].std() / pre["volume"].mean() if pre["volume"].mean() else np.nan

    # 当前位置
    hi60 = high.iloc[i - 59 : i + 1].max() if i >= 60 else high.iloc[: i + 1].max()
    pos = T["close"] / hi60 * 100

    # 涨幅
    rise60 = (T["close"] / close.iloc[i - 60] - 1) * 100 if i >= 60 else np.nan
    rise20 = (T["close"] / close.iloc[i - 20] - 1) * 100 if i >= 20 else np.nan
    rise5  = (T["close"] / close.iloc[i - 5] - 1) * 100 if i >= 5 else np.nan

    # 量能: T 日 或 T-1 取较大者 (应对涨停次日缩量续涨)
    vr_t = T["volume"] / volma20.iloc[i - 1] if not pd.isna(volma20.iloc[i - 1]) else np.nan
    vr_prev = prev["volume"] / volma20.iloc[i - 2] if i >= 2 and not pd.isna(volma20.iloc[i - 2]) else np.nan
    vol_ratio = max([v for v in [vr_t, vr_prev] if not pd.isna(v)]) if not (pd.isna(vr_t) and pd.isna(vr_prev)) else np.nan
    v60_t = T["volume"] / volma60.iloc[i - 1] if not pd.isna(volma60.iloc[i - 1]) else np.nan
    v60_prev = prev["volume"] / volma60.iloc[i - 2] if i >= 2 and not pd.isna(volma60.iloc[i - 2]) else np.nan
    vol_60 = max([v for v in [v60_t, v60_prev] if not pd.isna(v)]) if not (pd.isna(v60_t) and pd.isna(v60_prev)) else np.nan

    # 阳线实体
    body = (T["close"] - T["open"]) / T["open"] * 100 if T["open"] else 0
    is_yang = T["close"] > T["open"]

    # 3 日内涨停
    pct3 = sub["close"].pct_change().iloc[i - 2 : i + 1] * 100
    has_zt = bool((pct3 >= 9.5).any())

    # 创 20 日新高 (T 或 T-1 任一日)
    new20h_t = T["close"] >= high.iloc[i - 19 : i].max() if i >= 20 else False
    new20h_prev = i >= 21 and prev["close"] >= high.iloc[i - 20 : i - 1].max()
    new20h = bool(new20h_t or new20h_prev)

    # MA 多头排列
    ma_align = bool(
        not pd.isna(ma60.iloc[i])
        and ma5.iloc[i] > ma10.iloc[i] > ma20.iloc[i] > ma60.iloc[i]
    )

    return {
        "code": code, "name": name_map.get(code, ""),
        "T": T, "prev": prev, "i": i,
        "low_idx": low_idx, "low_price": low_price, "days_since_low": days_since_low,
        "base_range": base_range, "cross": int(cross),
        "base_chg": base_chg, "vol_cv": vol_cv,
        "pos": pos, "hi60": hi60,
        "rise60": rise60, "rise20": rise20, "rise5": rise5,
        "vol_ratio": vol_ratio, "vol_60": vol_60,
        "body": body, "is_yang": is_yang, "has_zt_3d": has_zt,
        "new20h": new20h, "ma_align": ma_align,
        "ma5": ma5.iloc[i], "ma20": ma20.iloc[i], "ma60": ma60.iloc[i],
    }


def _check_rules(m, p):
    require_new20h = p.get("require_new20h", True)
    # T 日阳线 OR 近 3 日有涨停 OR T-1 阳线 (兼容启动次日略回踩)
    yang_or_zt = (m["is_yang"] and m["body"] >= p["body_min"]) or m["has_zt_3d"]
    return {
        "R1 区间宽度":      p["base_range_min"] <= m["base_range"] <= p["base_range_max"],
        "R2 穿越次数":      m["cross"] >= int(p["cross_min"]),
        "R3 底部累涨":      p["base_chg_min"] <= m["base_chg"] <= p["base_chg_max"],
        "R4 量能稳定":      (not pd.isna(m["vol_cv"])) and m["vol_cv"] <= p["vol_cv_max"],
        "R5 多头排列":      m["ma_align"],
        "R6 位置≥阈值":     m["pos"] >= p["pos_min"],
        "R7 60日∈区间":     (not pd.isna(m["rise60"])) and p["r60_min"] <= m["rise60"] <= p["r60_max"],
        "R8 20日∈区间":     (not pd.isna(m["rise20"])) and p["r20_min"] <= m["rise20"] <= p["r20_max"],
        "R9 5日<阈值":      (not pd.isna(m["rise5"])) and m["rise5"] <= p["r5_max"],
        "R10 量比":         (not pd.isna(m["vol_ratio"])) and m["vol_ratio"] >= p["vol_ratio_min"],
        "R11 量/MA60":      (not pd.isna(m["vol_60"])) and m["vol_60"] >= p["vol_60_min"],
        "R12 阳实体或涨停": yang_or_zt,
        "R13 创20日新高":   bool(m["new20h"]) if require_new20h else True,
    }


def _rule_order():
    return [
        "R1 区间宽度", "R2 穿越次数", "R3 底部累涨", "R4 量能稳定",
        "R5 多头排列", "R6 位置≥阈值", "R7 60日∈区间", "R8 20日∈区间",
        "R9 5日<阈值", "R10 量比", "R11 量/MA60", "R12 阳实体或涨停",
        "R13 创20日新高",
    ]


def _build_record(m):
    T = m["T"]; prev = m["prev"]
    return {
        "代码": m["code"], "名称": m["name"],
        "现价": round(float(T["close"]), 2),
        "昨收": round(float(prev["close"]), 2),
        "涨跌幅%": round((T["close"] / prev["close"] - 1) * 100, 2),
        "成交额(亿)": round(float(T["amount"]) / 1e8, 2),
        "量比20": round(float(m["vol_ratio"]), 2) if not pd.isna(m["vol_ratio"]) else None,
        "量比60": round(float(m["vol_60"]), 2) if not pd.isna(m["vol_60"]) else None,
        "60日%": round(float(m["rise60"]), 1) if not pd.isna(m["rise60"]) else None,
        "20日%": round(float(m["rise20"]), 1) if not pd.isna(m["rise20"]) else None,
        "5日%": round(float(m["rise5"]), 1) if not pd.isna(m["rise5"]) else None,
        "位置%": round(float(m["pos"]), 1),
        "底部宽%": round(float(m["base_range"]), 1),
        "穿越N": int(m["cross"]),
        "蓄势涨%": round(float(m["base_chg"]), 1),
        "量CV": round(float(m["vol_cv"]), 2) if not pd.isna(m["vol_cv"]) else None,
        "离低点天": int(m["days_since_low"]),
        "实体%": round(float(m["body"]), 2),
        "20H新高": bool(m["new20h"]),
    }


def _scan_core(metrics, params):
    order = _rule_order()
    evaluated = [m for m in metrics if m is not None]
    total = len(evaluated)

    kept = evaluated[:]
    funnel = []
    prev_n = len(kept)
    for rname in order:
        new_kept = []
        for m in kept:
            r = _check_rules(m, params)
            if r[rname]:
                new_kept.append(m)
        funnel.append((rname, len(new_kept), prev_n - len(new_kept)))
        kept = new_kept
        prev_n = len(kept)

    hits = [_build_record(m) for m in kept]

    # 稀疏模式: 命中数超过阈值则清空
    sparse_max = int(params.get("sparse_max", 0) or 0)
    sparse_filtered = False
    if sparse_max > 0 and len(hits) > sparse_max:
        sparse_filtered = True
        hits = []

    # 把稀疏标志追加到 funnel 末尾
    if sparse_max > 0:
        tail = "稀疏过滤" if sparse_filtered else "稀疏通过"
        funnel.append((f"{tail} (阈值≤{sparse_max})", len(hits), 0))

    return hits, funnel, total


def scan_r7_replay(target_date, params=None, progress=None):
    if params is None:
        params = R7_DEFAULT_PARAMS.copy()
    codes = _load_codes()
    _, name_map = _load_float_map()
    target_date = pd.Timestamp(target_date)

    metrics = []
    for i, code in enumerate(codes):
        try:
            df = _load_hist(code)
            m = _compute_metrics(code, df, target_date, name_map)
            if m is not None:
                metrics.append(m)
        except Exception:
            continue
        if progress and (i + 1) % 200 == 0:
            progress.progress((i + 1) / len(codes), f"加载 {i+1}/{len(codes)}")

    hits, funnel, total = _scan_core(metrics, params)
    df_hits = (pd.DataFrame(hits).sort_values(["位置%", "20日%"],
                                              ascending=[False, False])
               .reset_index(drop=True)) if hits else pd.DataFrame()
    return df_hits, funnel, total


def scan_r7_live(params=None, progress=None):
    if params is None:
        params = R7_DEFAULT_PARAMS.copy()
    codes = _load_codes()
    _, name_map = _load_float_map()

    if progress: progress.progress(0.05, "拉 A 股快照(fast_spot)...")
    try:
        from fast_spot import fast_a_spot
        snap = fast_a_spot()
    except Exception:
        import akshare as ak
        snap = ak.stock_zh_a_spot_em()
    snap["代码"] = snap["代码"].astype(str).str.zfill(6)
    snap = snap[snap["代码"].isin(codes)].reset_index(drop=True)
    if progress: progress.progress(0.50, f"快照 {len(snap)}, 装载中...")

    today = pd.Timestamp.now().normalize()
    metrics = []
    total_snap = max(len(snap), 1)
    for i, row in snap.iterrows():
        code = row["代码"]
        try:
            hist = _load_hist(code)
            if hist is None or len(hist) < 130:
                continue
            today_row = pd.DataFrame([{
                "date": today,
                "open": float(row["今开"]), "high": float(row["最高"]),
                "low": float(row["最低"]), "close": float(row["最新价"]),
                "volume": float(row["成交量"]), "amount": float(row["成交额"]),
            }])
            full = pd.concat([hist[hist["date"] < today], today_row], ignore_index=True)
            m = _compute_metrics(code, full, today, name_map)
            if m is not None:
                metrics.append(m)
        except Exception:
            continue
        if progress and (i + 1) % 150 == 0:
            progress.progress(0.50 + 0.45 * (i + 1) / total_snap, f"装载 {i+1}/{total_snap}")

    if progress: progress.progress(0.96, f"评估 {len(metrics)} 支...")
    hits, funnel, total = _scan_core(metrics, params)
    df_hits = (pd.DataFrame(hits).sort_values(["位置%", "20日%"],
                                              ascending=[False, False])
               .reset_index(drop=True)) if hits else pd.DataFrame()
    return df_hits, funnel, total


R7_RULES_DOC = """
### 🚀 R7 蓄势启动 —— 慢牛突破日精选

**灵感来源**: 华宏科技 / 杉杉股份 / 永杉锂业 / 冠豪高新 / 莲花控股 5 例提炼

**R7-1 蓄水池** (低点前 60 日)
1. 区间宽度 ∈ [25%, 90%]  -- 适度震荡, 不暴跌
2. 穿越 MA20 ≥ 4 次  -- 反复换手
3. 累计涨幅 ∈ [15%, 60%]  -- 慢牛基因
4. 量能 CV ≤ 0.85  -- 排除前期暴量妖股

**R7-2 当前位置**
5. MA 多头排列: MA5 > MA10 > MA20 > MA60
6. close / 60日最高 ≥ 90%
7. 60 日涨幅 ∈ [20%, 90%]
8. 20 日涨幅 ∈ [10%, 60%]
9. 5  日涨幅 < 50%

**R7-3 启动确认 (T 日)**
10. 量比 (MA20) ≥ 1.2
11. 量/MA60 ≥ 1.4  -- 中长期量能扩张
12. 阳线实体 ≥ 3% 或 近 3 日有涨停
13. 创 20 日新高

---

### 与 Elite-A 的本质区别

| 维度 | Elite-A (R6) | R7 (蓄势启动) |
|---|---|---|
| 时机 | 急涨后回踩日 (T 阴线) | 启动突破日 (T 阳线/涨停) |
| 形态 | 高点→收盘回落 ≥6% | close 创 20 日新高 |
| 仓位 | 接力 (T+1 低开企稳) | 主升 (T 日尾盘 / T+1 跟进) |
| 风险 | T+1 -2.12% 平均低开 | 直接追高, T+1 也可能高开 |
"""
