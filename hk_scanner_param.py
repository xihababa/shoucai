"""
港股扫描器 (参数化版)
======================
公开:
  - scan_hk_live(params, target_min_rules, progress=None) -> (DataFrame, funnel, total)
  - scan_hk_replay(date, params, target_min_rules, progress=None) -> (DataFrame, funnel, total)
  - HK_DEFAULT_PARAMS / HK_PARAM_SPEC
  - HK_RULES_DOC

funnel: list[(rule_label, remaining_count, dropped_count)]
"""
import json
import warnings
from pathlib import Path

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
CACHE = BASE / "stock_scanner" / "cache_hk"
HK_HIST_START = "20260101"
HK_HIST_END = "20260505"


# ---------- 参数规格 ----------
HK_PARAM_SPEC = [
    ("r1_max_rise",         "R1 500 日底部涨幅 ≤ (%)", "slider", 200.0,  50.0, 400.0, 10.0, "筛掉已经翻倍多起飞的票"),
    ("r2_60d_min",          "R2 60 日涨幅下限 (%)",     "slider",  40.0,   0.0, 100.0,  5.0, "中期温和上涨下限"),
    ("r2_60d_max",          "R2 60 日涨幅上限 (%)",     "slider", 150.0,  50.0, 300.0,  5.0, "中期上涨上限"),
    ("r2_20d_min",          "R2 20 日涨幅 ≥ (%)",       "slider",  10.0,   0.0,  50.0,  1.0, "近 20 日上涨幅度"),
    ("r3_vol_ratio",        "R3 5/30 量能比 ≥ (×)",     "slider",   1.5,   1.0,   5.0,  0.1, "近 5 日均量 vs 30 日前 5 日均量"),
    ("r3_amt_burst",        "R3 爆量倍数 ≥ (×)",        "slider",   2.5,   1.5,   8.0,  0.1, "近 3 日单日成交额 vs 30 日均值"),
    ("r4_bigrise_pct",      "R4 急涨阈值 ≥ (%)",        "slider",   8.0,   3.0,  15.0,  0.5, "T-3/T-2/T-1 单日涨幅"),
    ("r4_bigrise_cnt",      "R4 急涨次数 ≥",            "slider",   2,      1,     3,    1, "T-3/T-2/T-1 中至少 N 次"),
    ("r4_body_min",         "R4 实体/均价 ≥ (%)",       "slider",   2.0,   0.5,   8.0,  0.5, "T 日 K 线实体强度"),
    ("r4_upper_body_min",   "R4 上影/实体 ≥",           "slider",   0.6,   0.2,   2.0,  0.1, "上影线相对实体长度"),
    ("r4_upper_range_min",  "R4 上影/振幅 ≥",           "slider",   0.30,  0.1,   0.8,  0.05, "上影线占当日总振幅比例"),
    ("r4_high_pct_min",     "R4 当日冲高 ≥ (%)",        "slider",   5.0,   2.0,  15.0,  0.5, "高点/昨收 - 1"),
    ("r5_amt_wan_hkd",      "R5 成交额 ≥ (万 HKD)",     "slider", 5000,    500, 30000, 500, "T 日成交额"),
]
HK_DEFAULT_PARAMS = {spec[0]: spec[3] for spec in HK_PARAM_SPEC}


# ---------- 数据加载 ----------
def _load_codes():
    p = BASE / "hk_codes.json"
    return json.load(open(p)) if p.exists() else []


def _load_name_map():
    p = BASE / "hk_name_map.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, index_col=0)
    df.index = df.index.astype(str).str.zfill(5)
    return df.iloc[:, 0].to_dict()


def _load_hist(code: str):
    qfq = CACHE / f"daily_{code}_{HK_HIST_START}_{HK_HIST_END}.parquet"
    raw = CACHE / f"daily_raw_{code}_{HK_HIST_START}_{HK_HIST_END}.parquet"
    if not qfq.exists() or not raw.exists():
        return None, None
    q = pd.read_parquet(qfq); q["date"] = pd.to_datetime(q["date"])
    r = pd.read_parquet(raw); r["date"] = pd.to_datetime(r["date"])
    return q.sort_values("date").reset_index(drop=True), r.sort_values("date").reset_index(drop=True)


# ---------- 规则判定 ----------
def _check_rules(qfq_full: pd.DataFrame, raw_full: pd.DataFrame, params: dict) -> dict:
    """
    返回 dict of {rule_label -> bool}, 顺序与 _rule_order 对齐
    qfq_full / raw_full 都已包含 T 日(末行)
    """
    out = {
        "R1 底部涨幅":     False,
        "R2 60日∈区间":    False,
        "R2 20日涨":       False,
        "R3 量能扩张":     False,
        "R4 急涨次数":     False,
        "R4 K线形态":      False,
        "R5 成交额":       False,
    }

    if len(qfq_full) < 70 or len(raw_full) < 5:
        return out

    df = qfq_full
    raw = raw_full

    # R1
    lookback = min(500, len(df))
    window = df.tail(lookback)
    lowest = window["low"].min()
    if lowest > 0:
        out["R1 底部涨幅"] = (df["close"].iloc[-1] / lowest - 1) * 100 <= params["r1_max_rise"]

    # R2
    if len(df) >= 70:
        close_now = df["close"].iloc[-1]
        low_60 = df["low"].iloc[-60:].min()
        if low_60 > 0:
            mid_rise = (close_now / low_60 - 1) * 100
            out["R2 60日∈区间"] = params["r2_60d_min"] <= mid_rise <= params["r2_60d_max"]
        if len(df) >= 21:
            close_20d = df["close"].iloc[-21]
            if close_20d > 0:
                rise20 = (close_now / close_20d - 1) * 100
                out["R2 20日涨"] = rise20 >= params["r2_20d_min"]

    # R3
    if len(df) >= 35:
        vol = df["volume"].values
        amount = df["amount"].values if "amount" in df.columns else None
        recent5 = vol[-5:].mean()
        past5 = vol[-35:-30].mean()
        if past5 > 0:
            cond_a = recent5 >= params["r3_vol_ratio"] * past5
            slope = np.polyfit(np.arange(30), vol[-30:], 1)[0]
            cond_b = slope > 0
            cond_c = True
            if amount is not None and len(amount) >= 33:
                past30_amt = amount[-33:-3].mean()
                if past30_amt > 0:
                    cond_c = bool(np.any(amount[-3:] >= params["r3_amt_burst"] * past30_amt))
            out["R3 量能扩张"] = cond_a and cond_b and cond_c

    # R4
    if len(raw) >= 5:
        c_t4 = float(raw["close"].iloc[-5])
        c_t3 = float(raw["close"].iloc[-4])
        c_t2 = float(raw["close"].iloc[-3])
        c_t1 = float(raw["close"].iloc[-2])
        if min(c_t4, c_t3, c_t2, c_t1) > 0:
            pcts = [
                (c_t3 / c_t4 - 1) * 100,
                (c_t2 / c_t3 - 1) * 100,
                (c_t1 / c_t2 - 1) * 100,
            ]
            big_cnt = sum(p >= params["r4_bigrise_pct"] for p in pcts)
            out["R4 急涨次数"] = big_cnt >= int(params["r4_bigrise_cnt"])

            row = raw.iloc[-1]
            o, c, h, l = float(row["open"]), float(row["close"]), float(row["high"]), float(row["low"])
            if c < o:
                body = o - c
                upper = h - o
                rng = h - l
                avg = (o + c) / 2
                if avg > 0 and body > 0 and rng > 0:
                    ok = (body / avg * 100 >= params["r4_body_min"]
                          and upper / body >= params["r4_upper_body_min"]
                          and upper / rng >= params["r4_upper_range_min"]
                          and (h / c_t1 - 1) * 100 >= params["r4_high_pct_min"])
                    out["R4 K线形态"] = ok

    # R5
    if "amount" in df.columns and len(df) > 0:
        out["R5 成交额"] = df["amount"].iloc[-1] >= params["r5_amt_wan_hkd"] * 1e4

    return out


def _rule_order():
    return [
        "R1 底部涨幅",
        "R2 60日∈区间",
        "R2 20日涨",
        "R3 量能扩张",
        "R4 急涨次数",
        "R4 K线形态",
        "R5 成交额",
    ]


def _build_record(code: str, name: str, raw_full: pd.DataFrame, rules: dict) -> dict:
    T = raw_full.iloc[-1]
    yday = float(raw_full.iloc[-2]["close"]) if len(raw_full) >= 2 else float(T["close"])
    pass_cnt = sum(rules.values())
    return {
        "代码": code,
        "名称": name,
        "现价": round(float(T["close"]), 3),
        "昨收": round(yday, 3),
        "涨跌幅%": round((float(T["close"]) / yday - 1) * 100, 2),
        "盘中最高%": round((float(T["high"]) / yday - 1) * 100, 2),
        "成交额(亿)": round(float(T["amount"]) / 1e8, 2),
        "命中规则": pass_cnt,
        "R1": rules["R1 底部涨幅"],
        "R2": rules["R2 60日∈区间"] and rules["R2 20日涨"],
        "R3": rules["R3 量能扩张"],
        "R4": rules["R4 急涨次数"] and rules["R4 K线形态"],
        "R5": rules["R5 成交额"],
        "5/5": pass_cnt == 7,  # 7 个子规则全过
    }


# ---------- 扫描核心 ----------
def _scan_core(items, params, target_min_rules: int):
    """
    items: list of (code, name, qfq_full, raw_full)  -- 都已包含 T 日
    target_min_rules: 5 = 严格 5/5(7 子规则全过), 4 = 仅 4/5(子规则数 5 或 6)
    """
    order = _rule_order()
    total = len(items)

    # 漏斗(按子规则逐步过滤,展示选股漏斗;不影响最终目标过滤)
    kept = list(items)
    funnel = []
    prev_n = total
    rule_results = {}  # code -> dict of bool

    # 先一次性算出每只票的规则字典
    per_record = []
    for code, name, qfq_full, raw_full in items:
        r = _check_rules(qfq_full, raw_full, params)
        per_record.append((code, name, qfq_full, raw_full, r))
        rule_results[code] = r

    # 按顺序逐步淘汰(每条规则严格通过的)
    surviving = per_record[:]
    for rname in order:
        new_surv = [t for t in surviving if t[4][rname]]
        funnel.append((rname, len(new_surv), prev_n - len(new_surv)))
        surviving = new_surv
        prev_n = len(surviving)

    # 构造最终命中记录(target_min_rules)
    # 5/5 严格 = 全部 7 子规则都过
    # 4/5     = 子规则通过数恰好 5 或 6 (差一两条)
    #          但这是 5 大类规则下的 4 ≈ 子规则通过 ≥5 (因为 R2/R4 各拆 2 子)
    # 这里改成: 用大类口径与原 evaluate_hk 对齐
    hits = []
    for code, name, qfq_full, raw_full, r in per_record:
        big = {
            "R1": r["R1 底部涨幅"],
            "R2": r["R2 60日∈区间"] and r["R2 20日涨"],
            "R3": r["R3 量能扩张"],
            "R4": r["R4 急涨次数"] and r["R4 K线形态"],
            "R5": r["R5 成交额"],
        }
        bcnt = sum(big.values())
        if target_min_rules == 5 and bcnt == 5:
            rec = _build_record(code, name, raw_full, r)
            rec["命中规则"] = bcnt
            rec["5/5"] = True
            hits.append(rec)
        elif target_min_rules == 4 and bcnt == 4:
            rec = _build_record(code, name, raw_full, r)
            rec["命中规则"] = bcnt
            rec["5/5"] = False
            hits.append(rec)

    return hits, funnel, total


# ---------- 公共入口 ----------
def scan_hk_live(params=None, target_min_rules=5, progress=None):
    if params is None:
        params = HK_DEFAULT_PARAMS.copy()
    codes = _load_codes()
    name_map = _load_name_map()
    if not codes:
        return pd.DataFrame(), [], 0

    if progress: progress.progress(0.05, "拉港股全市场快照(fast_spot, ~9s)...")
    # 优先 fast_spot 并发裸接口, 失败回退 akshare
    try:
        from fast_spot import fast_hk_spot
        df = fast_hk_spot()
    except Exception:
        import akshare as ak
        df = ak.stock_hk_spot()
    if progress: progress.progress(0.50, f"快照已到 {len(df)} 支, 数值化中...")
    df["代码"] = df["代码"].astype(str).str.replace("hk", "", regex=False).str.zfill(5)
    df = df[df["代码"].isin(codes)].reset_index(drop=True)
    for col in ["最新价", "成交额", "昨收", "最高", "最低", "今开", "成交量"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["最新价", "今开", "最高", "最低"])
    if progress: progress.progress(0.55, f"开始扫描 {len(df)} 支...")

    items = []
    today = pd.Timestamp.now().normalize()
    total = max(len(df), 1)
    for i, row in df.iterrows():
        code = row["代码"]
        try:
            qfq, raw = _load_hist(code)
            if qfq is None or len(qfq) < 65:
                continue
            today_row = pd.DataFrame([{
                "date": today,
                "open": float(row["今开"]), "high": float(row["最高"]),
                "low": float(row["最低"]), "close": float(row["最新价"]),
                "volume": float(row["成交量"]), "amount": float(row["成交额"]),
            }])
            qfq_full = pd.concat([qfq[qfq["date"] < today], today_row], ignore_index=True)
            raw_full = pd.concat([raw[raw["date"] < today], today_row], ignore_index=True)
            items.append((code, name_map.get(code, ""), qfq_full, raw_full))
        except Exception:
            continue
        if progress and (i + 1) % 80 == 0:
            pct = 0.55 + 0.40 * (i + 1) / total
            progress.progress(min(pct, 0.95), f"加载 {i+1}/{total}")

    if progress: progress.progress(0.96, f"评估规则中 ({len(items)} 支)...")
    hits, funnel, total_eval = _scan_core(items, params, target_min_rules)
    df_hits = (pd.DataFrame(hits).sort_values(["命中规则", "涨跌幅%"], ascending=[False, False])
               .reset_index(drop=True)) if hits else pd.DataFrame()
    return df_hits, funnel, total_eval


def scan_hk_replay(target_date, params=None, target_min_rules=5, progress=None):
    if params is None:
        params = HK_DEFAULT_PARAMS.copy()
    codes = _load_codes()
    name_map = _load_name_map()
    target_date = pd.Timestamp(target_date)
    if not codes:
        return pd.DataFrame(), [], 0

    items = []
    for i, code in enumerate(codes):
        try:
            qfq, raw = _load_hist(code)
            if qfq is None or len(qfq) < 65:
                continue
            if not (raw["date"] == target_date).any():
                continue
            idx = raw[raw["date"] == target_date].index[0]
            if idx < 65:
                continue
            r = raw.iloc[idx]
            today = {
                "date": target_date,
                "open": float(r["open"]), "high": float(r["high"]),
                "low": float(r["low"]), "close": float(r["close"]),
                "volume": float(r["volume"]), "amount": float(r["amount"]),
            }
            qidx_arr = qfq[qfq["date"] == target_date].index
            if len(qidx_arr) == 0:
                continue
            qidx = qidx_arr[0]
            qfq_full = pd.concat([qfq.iloc[:qidx], pd.DataFrame([today])], ignore_index=True)
            raw_full = pd.concat([raw.iloc[:idx], pd.DataFrame([today])], ignore_index=True)
            items.append((code, name_map.get(code, ""), qfq_full, raw_full))
        except Exception:
            continue
        if progress and (i + 1) % 200 == 0:
            progress.progress((i+1) / max(len(codes), 1), f"加载 {i+1}/{len(codes)}")

    hits, funnel, total = _scan_core(items, params, target_min_rules)
    df_hits = (pd.DataFrame(hits).sort_values(["命中规则", "涨跌幅%"], ascending=[False, False])
               .reset_index(drop=True)) if hits else pd.DataFrame()
    return df_hits, funnel, total


HK_RULES_DOC = """
### 🇭🇰 港股 R4_HK 规则

1. **R1** 500 日底部涨幅 ≤ 200% (港股放宽)
2. **R2** 60 日涨幅 ∈ [40%, 150%] AND 20 日涨幅 ≥ 10%
3. **R3** 量能扩张:
   - 近 5 日均量 ≥ 30 日前 5 日均量 × 1.5
   - 近 30 日量能斜率 > 0
   - 近 3 日至少 1 日成交额 ≥ 30 日均值 × 2.5
4. **R4** 急涨回踩阴线:
   - T-3/T-2/T-1 中至少 2 次单日涨幅 ≥ 8%
   - T 日: 阴线 + 实体≥2% + 上影/实体≥0.6 + 上影/振幅≥0.30 + 当日冲高≥5%
5. **R5** 成交额 ≥ 5000 万 HKD

5/5 严格命中信号最强;4/5 候选用作观察池。所有阈值均可在上方滑条调节。
"""
