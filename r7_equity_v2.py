"""
R7 净值回测 v2 (固定仓位 / 等权)
================================
- 每笔交易使用 1% 净值仓位 (避免 100% 单笔伪杠杆)
- 同日多笔信号: 等权分配
- 止损/止盈策略对比
- 输出真实可解读的净值曲线
"""
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).parent

POSITION_PER_TRADE = 0.01  # 每笔 1% 仓位 (上限)
MAX_DAILY_TRADES = 10       # 单日最多吃多少笔


def load_signals():
    df = pd.read_parquet(BASE / "r7_backtest_2024_2025.parquet")
    df["dcnt"] = df.groupby("date")["code"].transform("count")
    df["date"] = pd.to_datetime(df["date"])
    return df


def trade_pnl_pct(row, stop=None, take=None, half_take=None):
    """单笔收益% (注: 已是百分点单位)"""
    h5, l5, c5, c1 = row["T+5_high"], row["T+5_low"], row["T+5_close"], row["T+1_close"]
    if pd.isna(c5):
        return None
    if half_take is not None:
        # 半仓止盈: T+5 期间高点 ≥ half_take 出半仓 (悲观: 用 T+1 收盘做替代)
        # 假设半仓在 T+1 出, 剩半仓走止损/T+5 流程
        first_half_ret = c1 if not pd.isna(c1) else c5
        if (not pd.isna(h5)) and h5 >= half_take:
            first_half_ret = half_take
        # 后半仓
        if stop is not None and (not pd.isna(l5)) and l5 <= stop:
            second_half_ret = stop
        else:
            second_half_ret = c5
        return 0.5 * first_half_ret + 0.5 * second_half_ret
    hit_stop = stop is not None and (not pd.isna(l5)) and l5 <= stop
    hit_take = take is not None and (not pd.isna(h5)) and h5 >= take
    if hit_stop and hit_take:
        return stop  # 保守
    if hit_stop:
        return stop
    if hit_take:
        return take
    return c5


def equity_curve(df, sparse=False, stop=None, take=None, half_take=None,
                 pos=POSITION_PER_TRADE, max_per_day=MAX_DAILY_TRADES):
    sub = df if not sparse else df[df["dcnt"] <= 3]
    sub = sub.sort_values("date").reset_index(drop=True)

    # 每日聚合
    daily_rets = []
    for d, g in sub.groupby("date"):
        # 限制日内最多 max_per_day 笔
        g = g.head(max_per_day)
        n = len(g)
        # 每笔等权 pos 仓位; 实际占用资金 = n * pos (上限 80%)
        used = min(n * pos, 0.8)
        # 当日组合收益 (相对总资产)
        per_trade_pos = used / n
        port_ret = 0.0
        for _, r in g.iterrows():
            tr = trade_pnl_pct(r, stop=stop, take=take, half_take=half_take)
            if tr is None: continue
            port_ret += per_trade_pos * (tr / 100)
        daily_rets.append({"date": d, "n": n, "used": used, "port_ret": port_ret})
    eq = pd.DataFrame(daily_rets).sort_values("date").reset_index(drop=True)
    if eq.empty: return eq
    eq["cum"] = (1 + eq["port_ret"]).cumprod() * 100 - 100
    eq["dd"] = (eq["cum"] - eq["cum"].cummax())  # 相对峰值的回撤 (百分点)
    return eq


def metrics_from_eq(eq):
    if eq.empty: return None
    total_ret = eq["cum"].iloc[-1]
    max_dd = eq["dd"].min()
    days = len(eq)
    # 年化 (按 ~243 交易日/年)
    n_years = days / 243
    cagr = ((1 + total_ret/100) ** (1/n_years) - 1) * 100 if n_years > 0 else 0
    win_days = (eq["port_ret"] > 0).sum()
    win_rate = win_days / days * 100
    # Sharpe (无风险收益取0, 日频)
    sharpe = (eq["port_ret"].mean() / eq["port_ret"].std() * np.sqrt(243)) if eq["port_ret"].std() else 0
    return {
        "总信号天": days,
        "总笔数": int(eq["n"].sum()),
        "最终收益%": round(total_ret, 1),
        "年化%": round(cagr, 1),
        "最大回撤%": round(max_dd, 1),
        "Sharpe": round(sharpe, 2),
        "日胜率": f"{win_rate:.1f}%",
    }


if __name__ == "__main__":
    df = load_signals()
    print(f"载入 R7 信号 {len(df)} 笔  (其中稀疏日 ≤3 票: {(df['dcnt']<=3).sum()})\n")

    strategies = [
        ("A1 全部 · 无止损 · T+5 出",     dict()),
        ("A2 全部 · 止损-3%",            dict(stop=-3.0)),
        ("A3 全部 · 止损-3% / 止盈+8%",   dict(stop=-3.0, take=8.0)),
        ("A4 全部 · 止损-5%",            dict(stop=-5.0)),
        ("A5 全部 · T+1半仓+5% 止损-3%", dict(stop=-3.0, half_take=5.0)),

        ("B1 稀疏 · 无止损",              dict(sparse=True)),
        ("B2 稀疏 · 止损-3%",            dict(sparse=True, stop=-3.0)),
        ("B3 稀疏 · 止损-3% / 止盈+8%",   dict(sparse=True, stop=-3.0, take=8.0)),
        ("B4 稀疏 · 止损-5%",            dict(sparse=True, stop=-5.0)),
        ("B5 稀疏 · T+1半仓+5% 止损-3%", dict(sparse=True, stop=-3.0, half_take=5.0)),
        ("B6 稀疏 · 止损-3% / 止盈+5%",   dict(sparse=True, stop=-3.0, take=5.0)),
    ]

    rows = []
    curves_to_save = {}
    for nm, kw in strategies:
        eq = equity_curve(df, **kw)
        m = metrics_from_eq(eq)
        if m:
            m["策略"] = nm
            rows.append(m)
            curves_to_save[nm] = eq

    cols = ["策略","总信号天","总笔数","最终收益%","年化%","最大回撤%","Sharpe","日胜率"]
    out = pd.DataFrame(rows)[cols]
    print("="*110)
    print(f"【R7 净值回测 · 每笔 {POSITION_PER_TRADE*100:.0f}% 仓位 · 单日上限 {MAX_DAILY_TRADES} 笔】")
    print("="*110)
    print(out.to_string(index=False))

    out.to_csv("r7_equity_v2_summary.csv", index=False, encoding="utf-8-sig")

    # 输出主要曲线
    rows_all = []
    for nm, eq in curves_to_save.items():
        e = eq[["date","port_ret","cum","dd","n"]].copy()
        e["策略"] = nm
        rows_all.append(e)
    pd.concat(rows_all, ignore_index=True).to_csv(
        "r7_equity_v2_curves.csv", index=False, encoding="utf-8-sig")

    print("\n关键观察:")
    best = out.sort_values("Sharpe", ascending=False).iloc[0]
    print(f"  最佳 Sharpe: {best['策略']}  Sharpe={best['Sharpe']}  年化={best['年化%']}%  回撤={best['最大回撤%']}%")
    best_ret = out.sort_values("最终收益%", ascending=False).iloc[0]
    print(f"  最高收益:   {best_ret['策略']}  收益={best_ret['最终收益%']}%  年化={best_ret['年化%']}%")
