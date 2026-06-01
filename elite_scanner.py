"""
Elite-A 扫描器 (R6 Pro Elite-A 策略) - 可参数化版
================================================
公开:
  - scan_elite_live(params, progress=None) -> (DataFrame, funnel)
  - scan_elite_replay(date, params, progress=None) -> (DataFrame, funnel)
  - ELITE_DEFAULT_PARAMS: dict  默认参数
  - ELITE_PARAM_SPEC: list[(key, label, type, default, min, max, step, help)]
  - ELITE_RULES_DOC: str

返回值的 funnel 是 list[(rule_label, remaining_count, dropped_count)],
给 UI 渲染命中漏斗用。
"""
import json
import warnings
from pathlib import Path

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
CACHE = BASE / "stock_scanner" / "cache"


# ---------- 参数规格 (UI 滑条用) ----------
# (key, 中文标签, 控件类型, 默认值, min, max, step, 帮助)
ELITE_PARAM_SPEC = [
    ("min_hc_pct",      "R2 HC 回落 ≥ (%)",     "slider",  6.0,  3.0, 15.0, 0.5, "盘中最高→收盘 的回落幅度"),
    ("lookback_bigrise","R3 近 N 日有大涨",      "slider",  5,    3,   10,   1,   "近 N 个交易日内"),
    ("min_bigrise",     "R3 单日大涨阈值 ≥ (%)", "slider",  7.0,  5.0, 12.0, 0.5, "窗口内至少有 1 日涨幅 ≥ 此值"),
    ("min_amt_base_yi", "R4 基础成交额 ≥ (亿)", "slider",  5.0,  1.0, 20.0, 0.5, "T 日总成交额"),
    ("min_vol_ratio",   "R5 量比 ≥ (×)",         "slider",  1.5,  1.0, 5.0,  0.1, "相对前 20 日均量"),
    ("rise60_min",      "R6 60 日涨幅下限 (%)", "slider",  25.0, 0.0, 60.0, 5.0, "过去 60 交易日累计涨幅"),
    ("rise60_max",      "R6 60 日涨幅上限 (%)", "slider",  60.0, 30.0,120.0,5.0, "过滤涨太多的票"),
    ("ma5_offset_min",  "R7 MA5 偏离下限 (%)",  "slider", 0.0, -10.0,10.0, 0.5, "收盘 vs MA5 的偏离"),
    ("rise10_max",      "R8 10 日涨幅 < (%)",   "slider",  30.0, 10.0,50.0, 2.0, "避免过热"),
    # Elite 加强
    ("min_amt_elite_yi","E1 精英额 ≥ (亿)",     "slider",  10.0, 5.0, 50.0, 1.0, "规模门槛"),
    ("min_turnover",    "E2 换手率 ≥ (%)",       "slider",  15.0, 5.0, 40.0, 1.0, "流动性门槛"),
    ("rise60_elite_min","E3 精英 60 日下限 (%)","slider",  30.0, 15.0,60.0, 2.5, "甜区下限"),
    ("rise60_elite_max","E3 精英 60 日上限 (%)","slider",  50.0, 30.0,100.0,2.5, "甜区上限"),
    ("enable_elite",    "启用 E1-E3 精英加强",  "checkbox",True, None,None,None,"关闭后只跑 R6 Pro 8 条"),
]

ELITE_DEFAULT_PARAMS = {spec[0]: spec[3] for spec in ELITE_PARAM_SPEC}


# ---------- 数据加载 ----------
def _rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    dn = -delta.clip(upper=0)
    rs = up.rolling(period).mean() / dn.rolling(period).mean().replace(0, np.nan)
    return 100 - 100 / (1 + rs)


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


def _load_hist(code: str):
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


def _compute_metrics(code, df, target_date, float_map, name_map):
    """计算 T 日各维度值 + 返回指标字典(不做过滤)。"""
    if df is None or len(df) < 80:
        return None
    sub = df[df["date"] <= target_date].reset_index(drop=True)
    if len(sub) < 80 or sub.iloc[-1]["date"] != target_date:
        return None
    i = len(sub) - 1
    T = sub.iloc[i]; prev = sub.iloc[i-1]

    pct = sub["close"].pct_change() * 100
    vol_ma20 = sub["volume"].rolling(20).mean()
    ma5 = sub["close"].rolling(5).mean()
    rsi14 = _rsi(sub["close"], 14)

    HC = (T["high"] - T["close"]) / T["close"] * 100
    v_ma20 = vol_ma20.iloc[i - 1]
    vol_ratio = T["volume"] / v_ma20 if v_ma20 and not pd.isna(v_ma20) else np.nan
    c_vs_ma5 = (T["close"] / ma5.iloc[i] - 1) * 100 if not pd.isna(ma5.iloc[i]) else np.nan
    rise10 = (T["close"] / sub.iloc[i - 10]["close"] - 1) * 100
    rise60 = (T["close"] / sub.iloc[i - 60]["close"] - 1) * 100
    float_sh = float_map.get(code)
    turnover = (T["volume"] * 100 / float_sh * 100) if float_sh and not pd.isna(float_sh) else np.nan

    return {
        "code": code,
        "name": name_map.get(code, ""),
        "T": T, "prev": prev, "pct": pct, "i": i,
        "HC": HC, "vol_ratio": vol_ratio, "c_vs_ma5": c_vs_ma5,
        "rise10": rise10, "rise60": rise60, "turnover": turnover,
        "rsi14": rsi14.iloc[i] if not pd.isna(rsi14.iloc[i]) else np.nan,
    }


def _check_rules(m, params):
    """根据 params 逐条判定,返回 dict of rule -> bool。"""
    T = m["T"]; i = m["i"]
    win = m["pct"].iloc[i - int(params["lookback_bigrise"]): i]
    return {
        "R1 阴线":            T["close"] < T["open"],
        "R2 HC≥阈值":         m["HC"] >= params["min_hc_pct"],
        "R3 近N日大涨":       (win >= params["min_bigrise"]).any(),
        "R4 额≥基础":          T["amount"] >= params["min_amt_base_yi"] * 1e8,
        "R5 量比≥阈值":       (not pd.isna(m["vol_ratio"])) and m["vol_ratio"] >= params["min_vol_ratio"],
        "R6 60日∈区间":       params["rise60_min"] <= m["rise60"] <= params["rise60_max"],
        "R7 MA5 偏离":         (not pd.isna(m["c_vs_ma5"])) and m["c_vs_ma5"] >= params["ma5_offset_min"],
        "R8 10日 < 阈值":     m["rise10"] < params["rise10_max"],
        "E1 额≥精英":          T["amount"] >= params["min_amt_elite_yi"] * 1e8,
        "E2 换手≥阈值":       (not pd.isna(m["turnover"])) and m["turnover"] >= params["min_turnover"],
        "E3 精英60日∈区间":   params["rise60_elite_min"] <= m["rise60"] <= params["rise60_elite_max"],
    }


def _rule_order(params):
    base = ["R1 阴线", "R2 HC≥阈值", "R3 近N日大涨", "R4 额≥基础", "R5 量比≥阈值",
            "R6 60日∈区间", "R7 MA5 偏离", "R8 10日 < 阈值"]
    if params.get("enable_elite", True):
        base += ["E1 额≥精英", "E2 换手≥阈值", "E3 精英60日∈区间"]
    return base


def _build_record(m):
    """对过滤通过的 m 构造最终结果行。"""
    T = m["T"]; prev = m["prev"]
    return {
        "代码": m["code"],
        "名称": m["name"],
        "现价": round(T["close"], 2),
        "昨收": round(prev["close"], 2),
        "涨跌幅%": round((T["close"] / prev["close"] - 1) * 100, 2),
        "盘中最高%": round((T["high"] / prev["close"] - 1) * 100, 2),
        "HC回落%": round(m["HC"], 2),
        "成交额(亿)": round(T["amount"] / 1e8, 2),
        "量比": round(m["vol_ratio"], 2) if not pd.isna(m["vol_ratio"]) else None,
        "换手%": round(m["turnover"], 2) if not pd.isna(m["turnover"]) else None,
        "RSI14": round(m["rsi14"], 1) if not pd.isna(m["rsi14"]) else None,
        "MA5偏离%": round(m["c_vs_ma5"], 2) if not pd.isna(m["c_vs_ma5"]) else None,
        "10日涨%": round(m["rise10"], 1),
        "60日涨%": round(m["rise60"], 1),
    }


def _scan_core(metrics_iter, params):
    """统一过滤逻辑 + 漏斗统计。"""
    order = _rule_order(params)
    funnel_init = [0] * len(order)
    hits = []
    total = 0
    evaluated = []
    for m in metrics_iter:
        if m is None:
            continue
        total += 1
        evaluated.append(m)

    # 漏斗: 依次叠加
    kept = evaluated[:]
    funnel = []
    prev_n = len(kept)
    for idx, rname in enumerate(order):
        new_kept = []
        for m in kept:
            r = _check_rules(m, params)
            if r[rname]:
                new_kept.append(m)
        dropped = prev_n - len(new_kept)
        funnel.append((rname, len(new_kept), dropped))
        kept = new_kept
        prev_n = len(kept)

    hits = [_build_record(m) for m in kept]
    return hits, funnel, total


def scan_elite_replay(target_date, params=None, progress=None):
    """历史回放 - 返回 (DataFrame, funnel)。"""
    if params is None:
        params = ELITE_DEFAULT_PARAMS.copy()
    codes = _load_codes()
    float_map, name_map = _load_float_map()
    target_date = pd.Timestamp(target_date)

    metrics = []
    for i, code in enumerate(codes):
        try:
            df = _load_hist(code)
            m = _compute_metrics(code, df, target_date, float_map, name_map)
            if m is not None:
                metrics.append(m)
        except Exception:
            continue
        if progress and (i + 1) % 120 == 0:
            progress.progress((i + 1) / len(codes),
                              f"加载 {i+1}/{len(codes)}")

    hits, funnel, total = _scan_core(iter(metrics), params)
    df_hits = (pd.DataFrame(hits).sort_values(["成交额(亿)", "换手%"],
                                              ascending=[False, False])
               .reset_index(drop=True)) if hits else pd.DataFrame()
    return df_hits, funnel, total


def scan_elite_live(params=None, progress=None):
    """实盘扫描 - 返回 (DataFrame, funnel, total)。"""
    if params is None:
        params = ELITE_DEFAULT_PARAMS.copy()
    codes = _load_codes()
    float_map, name_map = _load_float_map()

    # 优先用 fast_spot 裸接口(~9s), 失败回退 akshare(~2min)
    if progress:
        progress.progress(0.05, "拉 A 股全市场快照(fast_spot, ~10s)...")
    try:
        from fast_spot import fast_a_spot
        snap = fast_a_spot()
    except Exception:
        import akshare as ak
        snap = ak.stock_zh_a_spot_em()
    snap["代码"] = snap["代码"].astype(str).str.zfill(6)
    snap = snap[snap["代码"].isin(codes)].reset_index(drop=True)

    today = pd.Timestamp.now().normalize()
    metrics = []
    total_snap = max(len(snap), 1)
    for i, row in snap.iterrows():
        code = row["代码"]
        try:
            hist = _load_hist(code)
            if hist is None or len(hist) < 80:
                continue
            today_row = pd.DataFrame([{
                "date": today,
                "open": float(row["今开"]), "high": float(row["最高"]),
                "low": float(row["最低"]), "close": float(row["最新价"]),
                "volume": float(row["成交量"]), "amount": float(row["成交额"]),
            }])
            full = pd.concat([hist[hist["date"] < today], today_row], ignore_index=True)
            m = _compute_metrics(code, full, today, float_map, name_map)
            if m is not None:
                metrics.append(m)
        except Exception:
            continue
        if progress and (i + 1) % 120 == 0:
            progress.progress(0.05 + 0.95 * (i + 1) / total_snap,
                              f"加载 {i+1}/{total_snap}")

    hits, funnel, total = _scan_core(iter(metrics), params)
    df_hits = (pd.DataFrame(hits).sort_values(["成交额(亿)", "换手%"],
                                              ascending=[False, False])
               .reset_index(drop=True)) if hits else pd.DataFrame()
    return df_hits, funnel, total


# ---------- 说明文档 ----------
ELITE_RULES_DOC = """
### 🏆 R6 Pro Elite-A —— 急涨回踩日精选

**基础 R6 Pro (8 条)**

1. T 日阴线 (close < open)
2. HC% (盘中最高→收盘回落) ≥ 6%
3. 近 5 日内有 ≥7% 大涨
4. T 日成交额 ≥ 5 亿
5. T 日量比 (vs MA20) ≥ 1.5×
6. 60 日涨幅 ∈ [25%, 60%]
7. 收盘 ≥ MA5
8. 10 日涨幅 < 30%

**Elite-A 加强 (3 条)**

- E1: 成交额 ≥ **10 亿** (规模门槛)
- E2: 换手率 ≥ **15%** (流动性门槛)
- E3: 60 日涨幅 ∈ **[30%, 50%]** (温和上涨甜区)

---

### 2025 全年回测表现 (71 笔)

| 窗口 | 均值 | ≥5% | ≥8% | ≥10% | **≥15%** | ≥25% |
|---|---|---|---|---|---|---|
| T+5 高 | +9.27% | 59.2% | 42.3% | 33.8% | **26.8%** | 9.9% |
| T+8 高 | +11.19% | 62.0% | 46.5% | 36.6% | 26.8% | 15.5% |

大赢率 17.8% → 26.8% (相对 +51%),巨赢率 6.3% → 9.9% (相对 +57%)。

### 风险提示

- T+1 开盘均 -2.12%,**39%** 概率低开 ≤-2%
- T+5 盘中最低均 -9.51%,**94%** 会触到 -3%
- 3-4 月低效,建议叠加大盘 MA20 过滤

### 操作建议

- 收盘前最后 5 分钟列入观察池,T+1 开盘 9:35 后看盘口
- 首选低开 1-2% 后企稳的标的
- T+1 盘中 +3~5% 先减半仓 (盘中 5% 概率 38%)
"""
