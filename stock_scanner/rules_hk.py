"""
港股版选股规则 (R4_HK v1)
==========================
基于 A 股 V2 + R4v4 适配:
  - 港股无涨跌幅限制, R4 改用 "单日 ≥8%" 作为"急涨"信号
  - 港股波动大, R1/R2 上限放宽
  - R5 改用 HKD 阈值
  - T+1 成功判定改 ≥3% (港股波动更大)
"""
import numpy as np
import pandas as pd


def check_r1_bottom_rise_hk(df: pd.DataFrame, lookback: int = 500) -> bool:
    """500 日底部涨幅 ≤ 200% (港股放宽)"""
    if len(df) < 60: return False
    window = df.tail(lookback)
    lowest = window["low"].min()
    if lowest <= 0: return False
    return df["close"].iloc[-1] / lowest - 1 <= 2.0


def check_r2_recent_rise_hk(df: pd.DataFrame) -> bool:
    """近 60 日涨幅 ∈ [40%, 150%], 近 20 日 ≥ 10%"""
    if len(df) < 70: return False
    close_now = df["close"].iloc[-1]
    low_60 = df["low"].iloc[-60:].min()
    if low_60 <= 0: return False
    mid_rise = close_now / low_60 - 1
    if not (0.4 <= mid_rise <= 1.5): return False
    close_20d = df["close"].iloc[-21]
    return close_now / close_20d - 1 >= 0.10


def check_r3_volume_expansion_hk(df: pd.DataFrame) -> bool:
    """量能扩张 (与 A 股版相同)"""
    if len(df) < 35: return False
    vol = df["volume"].values
    amount = df["amount"].values if "amount" in df.columns else None
    recent5 = vol[-5:].mean()
    past5 = vol[-35:-30].mean()
    if past5 <= 0: return False
    cond_a = recent5 >= 1.5 * past5
    slope = np.polyfit(np.arange(30), vol[-30:], 1)[0]
    cond_b = slope > 0
    if amount is not None and len(amount) >= 33:
        past30_amt = amount[-33:-3].mean()
        cond_c = bool(np.any(amount[-3:] >= 2.5 * past30_amt))
    else:
        cond_c = True
    return cond_a and cond_b and cond_c


def _is_big_rise_hk(pct: float, threshold: float = 8.0) -> bool:
    """港股急涨: ≥8% (无涨跌停限制)"""
    return pct >= threshold


def _is_pullback_bearish_after_2bigrise(df_raw: pd.DataFrame, threshold: float = 8.0) -> bool:
    """
    R4 港股版: T-3/T-2/T-1 中至少 2 次大涨 (≥8%) + T 日冲高回落阴线
    T 日形态:
      1. close < open
      2. 实体/均价 ≥ 2%
      3. 上影/实体 ≥ 0.6
      4. 上影/振幅 ≥ 0.30
      5. 当日最高 / 昨收 - 1 ≥ 5%
    """
    if len(df_raw) < 5: return False
    c_t4 = float(df_raw["close"].iloc[-5])
    c_t3 = float(df_raw["close"].iloc[-4])
    c_t2 = float(df_raw["close"].iloc[-3])
    c_t1 = float(df_raw["close"].iloc[-2])
    if min(c_t4, c_t3, c_t2, c_t1) <= 0: return False
    pct_t3 = (c_t3 / c_t4 - 1) * 100
    pct_t2 = (c_t2 / c_t3 - 1) * 100
    pct_t1 = (c_t1 / c_t2 - 1) * 100
    big_cnt = sum(_is_big_rise_hk(p, threshold) for p in (pct_t3, pct_t2, pct_t1))
    if big_cnt < 2: return False

    row = df_raw.iloc[-1]
    o, c, h, l = float(row["open"]), float(row["close"]), float(row["high"]), float(row["low"])
    if c >= o: return False
    body = o - c
    upper = h - o
    rng = h - l
    avg = (o + c) / 2
    if avg <= 0 or body <= 0 or rng <= 0: return False
    if body / avg < 0.02: return False
    if upper / body < 0.6: return False
    if upper / rng < 0.30: return False
    if h / c_t1 - 1 < 0.05: return False
    return True


def check_r4_candle_pattern_hk(df: pd.DataFrame, threshold: float = 8.0) -> bool:
    if len(df) < 5: return False
    return _is_pullback_bearish_after_2bigrise(df, threshold)


def check_r5_amount_hk(df: pd.DataFrame, threshold: float = 5e7) -> bool:
    """成交额 ≥ 5000 万 HKD"""
    if "amount" not in df.columns or len(df) == 0: return False
    return df["amount"].iloc[-1] >= threshold


def evaluate_hk(df: pd.DataFrame, df_raw: pd.DataFrame = None,
                bigrise_threshold: float = 8.0, amount_threshold: float = 5e7) -> dict:
    """港股 5/5 综合判定"""
    r4_df = df_raw if df_raw is not None else df
    result = {
        "r1": check_r1_bottom_rise_hk(df),
        "r2": check_r2_recent_rise_hk(df),
        "r3": check_r3_volume_expansion_hk(df),
        "r4": check_r4_candle_pattern_hk(r4_df, bigrise_threshold),
        "r5": check_r5_amount_hk(df, amount_threshold),
    }
    result["all_pass"] = all(v for k, v in result.items() if k != "all_pass")
    return result
