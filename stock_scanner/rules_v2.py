"""
校准后的选股规则引擎 v2
========================
基于冠豪高新(600433) 2026-04-30 触发样本校准：

  R1 (不变): 500 日内底部涨幅 ≤ 150%
  R2 (校准): 近 3-5 个月累计涨 40-100% AND 近 1 个月涨幅 ≥ 10%
             - 取 3 个月前最低价作为累计涨幅起点（更贴合"中期温和上涨"）
             - 近 1 个月涨幅 ≥ 10% 保证"近期加速"
  R3 (校准): (a) 最近 5 日均量 ≥ 1.5 × 30 日前 5 日均量
             (b) 过去 30 日成交量线性回归斜率 > 0
             (c) 最近 3 日里至少 1 天单日成交额 ≥ 前 30 日均值 × 2.5  【爆量信号】
             a, b, c 三个条件都要满足
  R4 (校准): 近 3 日内出现 长上影阴线/十字/仙人指路 任意一种
             - 定义：上影线 ≥ 实体 1.5 倍 且 最高价触及 20 日新高附近（≥95%）
             - 大阴线仍保留（open-close)/open ≥ 3%
  R5 (校准): 分档
             - 流通市值 < 100 亿: 成交额 ≥ 流通市值 × 8% （换手率代理）
             - 流通市值 ≥ 100 亿: 成交额 ≥ 10 亿
             - 注：回测时若缺流通市值数据，降级为 成交额 ≥ 3 亿

成功判定（新策略）：T+1 最高价 / T 收盘 ≥ +2.5%
"""
import numpy as np
import pandas as pd


# ========= R1 =========
def check_r1_bottom_rise(df: pd.DataFrame, lookback: int = 500) -> bool:
    if len(df) < 60:
        return False
    window = df.tail(lookback)
    lowest = window["low"].min()
    if lowest <= 0:
        return False
    rise = df["close"].iloc[-1] / lowest - 1
    return rise <= 1.5


# ========= R2 (校准) =========
def check_r2_recent_rise_v2(df: pd.DataFrame) -> bool:
    """
    - 近 3 个月（~60 交易日）最低价到今日涨幅 ∈ [40%, 100%]
    - 近 1 个月（~20 交易日）涨幅 ≥ 10%
    """
    if len(df) < 70:
        return False
    close_now = df["close"].iloc[-1]

    low_60 = df["low"].iloc[-60:].min()
    if low_60 <= 0:
        return False
    mid_rise = close_now / low_60 - 1
    if not (0.4 <= mid_rise <= 1.0):
        return False

    close_20d_ago = df["close"].iloc[-21]
    recent_rise = close_now / close_20d_ago - 1
    return recent_rise >= 0.10


# ========= R3 (校准) =========
def check_r3_volume_expansion_v2(df: pd.DataFrame) -> bool:
    if len(df) < 35:
        return False
    vol = df["volume"].values
    amount = df["amount"].values if "amount" in df.columns else None

    # 条件 a: 近 5 日均量 vs 30 日前 5 日均量
    recent5 = vol[-5:].mean()
    past5 = vol[-35:-30].mean()
    if past5 <= 0:
        return False
    cond_a = recent5 >= 1.5 * past5

    # 条件 b: 30 日量能斜率 > 0
    window30 = vol[-30:]
    slope = np.polyfit(np.arange(30), window30, 1)[0]
    cond_b = slope > 0

    # 条件 c: 近 3 日至少 1 天成交额 ≥ 前 30 日均值 × 2.5
    if amount is not None and len(amount) >= 33:
        past30_amt_avg = amount[-33:-3].mean()
        recent3_amt = amount[-3:]
        cond_c = bool(np.any(recent3_amt >= 2.5 * past30_amt_avg))
    else:
        cond_c = True  # 无成交额数据时不卡 c

    return cond_a and cond_b and cond_c


# ========= R4 (v4 校准：连续两涨停后冲高回落阴线) =========
def _is_limit_up_pct(pct: float) -> bool:
    """主板涨停: pct ≥ 9.8% (容忍四舍五入)"""
    return pct >= 9.8


def _is_pullback_bearish_after_2lu(df_raw: pd.DataFrame) -> bool:
    """
    R4 v4: 连续两个涨停后的冲高回落阴线
    涵盖两种形态:
      A) 长上影阴线 (仙人指路) - 彩虹 9/23、久其 1/31
      B) 较长上影的大阴线 (高开冲高回落) - 华东重机 9/21

    前置条件 (必须):
      P1. T-3 / T-2 / T-1 中至少 2 次涨停 (≥9.8%, 放宽版)

    T 日形态:
      1. close < open (阴线)
      2. 实体 / 均价 ≥ 2%
      3. 上影 / 实体 ≥ 0.6   (放宽, 包含 华东 0.72)
      4. 上影 / 全振幅 ≥ 0.30 (放宽以覆盖 中船 0.31、华东 0.40)
      5. 当日最高 / 昨收 - 1 ≥ 5%  (有冲高动作)
    """
    if len(df_raw) < 4:
        return False

    # P1: T-3 / T-2 / T-1 中至少 2 次涨停 (放宽版)
    if len(df_raw) < 5:
        return False
    c_t4 = float(df_raw["close"].iloc[-5])
    c_t3 = float(df_raw["close"].iloc[-4])
    c_t2 = float(df_raw["close"].iloc[-3])
    c_t1 = float(df_raw["close"].iloc[-2])
    if min(c_t4, c_t3, c_t2, c_t1) <= 0:
        return False
    pct_t3 = (c_t3 / c_t4 - 1) * 100
    pct_t2 = (c_t2 / c_t3 - 1) * 100
    pct_t1 = (c_t1 / c_t2 - 1) * 100
    lu_cnt = sum(_is_limit_up_pct(p) for p in (pct_t3, pct_t2, pct_t1))
    if lu_cnt < 2:
        return False

    # T 日形态
    row = df_raw.iloc[-1]
    o, c, h, l = float(row["open"]), float(row["close"]), float(row["high"]), float(row["low"])
    if c >= o:
        return False  # 阴线
    body = o - c
    upper = h - o  # 阴线上影 = high - open
    rng = h - l
    avg = (o + c) / 2
    if avg <= 0 or body <= 0 or rng <= 0:
        return False
    if body / avg < 0.02:
        return False
    if upper / body < 0.6:
        return False
    if upper / rng < 0.30:
        return False
    if h / c_t1 - 1 < 0.05:
        return False
    return True


def check_r4_candle_pattern_v2(df: pd.DataFrame) -> bool:
    """
    R4 v4: 连续两涨停后的冲高回落阴线
    注: df 应为不复权数据
    """
    if len(df) < 5:
        return False
    return _is_pullback_bearish_after_2lu(df)


# ========= R5 (校准，降级版) =========
def check_r5_amount_v2(df: pd.DataFrame, threshold: float = 3e8) -> bool:
    """成交额 ≥ 3 亿（降级版，无流通市值时使用）"""
    if "amount" not in df.columns or len(df) == 0:
        return False
    return df["amount"].iloc[-1] >= threshold


# ========= 综合 =========
def evaluate_v2(df: pd.DataFrame, df_raw: pd.DataFrame = None) -> dict:
    """
    df:     前复权 (用于 R1/R2/R3/R5)
    df_raw: 不复权 (用于 R4 形态判定). 若为 None, 退化到用 df (旧行为)
    """
    r4_df = df_raw if df_raw is not None else df
    result = {
        "r1": check_r1_bottom_rise(df),
        "r2": check_r2_recent_rise_v2(df),
        "r3": check_r3_volume_expansion_v2(df),
        "r4": check_r4_candle_pattern_v2(r4_df),
        "r5": check_r5_amount_v2(df),
    }
    result["all_pass"] = all(result.values())
    return result
