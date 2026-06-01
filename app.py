"""
收菜 · 尾盘 5 选 5 选股网页版
==============================
Streamlit 单文件应用, 集成:
  1. 首页实时监控 (可自动 30s 刷新 / 手动扫描)
  2. 历史信号浏览 (对接全量扫描 CSV, 支持筛选/导出)
  3. 历史回放 (任选日期, 30 秒内跑完 1284 支验证)
  4. 规则参数调节 (滑条调 R4 阈值, 实时看命中统计)
  5. 单股 K 线 (代码搜索, 看历史命中标注)

运行:
  streamlit run app.py
浏览器自动打开 http://localhost:8501
"""
import os, sys, json, time
from datetime import datetime, date, time as dtime
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "stock_scanner"))
import importlib, rules_v2, rules_hk
importlib.reload(rules_v2); importlib.reload(rules_hk)
from rules_v2 import (
    evaluate_v2, check_r1_bottom_rise, check_r2_recent_rise_v2,
    check_r3_volume_expansion_v2, check_r4_candle_pattern_v2, check_r5_amount_v2,
)
from rules_hk import evaluate_hk

import elite_scanner, hk_scanner_param, r7_scanner
importlib.reload(elite_scanner); importlib.reload(hk_scanner_param); importlib.reload(r7_scanner)
from elite_scanner import (
    scan_elite_live, scan_elite_replay, ELITE_RULES_DOC,
    ELITE_PARAM_SPEC, ELITE_DEFAULT_PARAMS,
)
from hk_scanner_param import (
    scan_hk_live, scan_hk_replay, HK_RULES_DOC,
    HK_PARAM_SPEC, HK_DEFAULT_PARAMS,
)
from r7_scanner import (
    scan_r7_live, scan_r7_replay, R7_RULES_DOC,
    R7_PARAM_SPEC, R7_DEFAULT_PARAMS,
)


# ==============================================================
# 通用 UI 组件: 参数面板 + 漏斗
# ==============================================================
def render_param_panel(spec, default_params, key_prefix, n_cols=3):
    """
    根据 spec 列表渲染参数滑条,返回用户当前选择的 params dict。
    spec 元素: (key, label, type, default, min, max, step, help)
    """
    params = {}
    cols = st.columns(n_cols)
    for i, (key, label, typ, default, vmin, vmax, step, helpmsg) in enumerate(spec):
        col = cols[i % n_cols]
        with col:
            wkey = f"{key_prefix}_{key}"
            if typ == "slider":
                is_int = isinstance(default, int) and isinstance(step, int)
                if is_int:
                    params[key] = st.slider(label, int(vmin), int(vmax),
                                            int(default), int(step),
                                            key=wkey, help=helpmsg)
                else:
                    params[key] = st.slider(label, float(vmin), float(vmax),
                                            float(default), float(step),
                                            key=wkey, help=helpmsg)
            elif typ == "checkbox":
                params[key] = st.checkbox(label, value=bool(default), key=wkey, help=helpmsg)
            else:
                params[key] = default
    return params


def render_funnel(funnel, total):
    """
    funnel: list[(rule_label, remaining, dropped)]
    画一个简洁的柱状图 + 明细表
    """
    if not funnel:
        st.caption("尚无漏斗数据")
        return
    st.markdown(f"**📉 命中漏斗**  初始候选 **{total}** 支")
    df = pd.DataFrame(funnel, columns=["规则", "剩余", "淘汰"])
    df["淘汰率%"] = (df["淘汰"] / max(total, 1) * 100).round(1)
    df["通过率%"] = (df["剩余"] / max(total, 1) * 100).round(1)
    # 柱状图
    try:
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df["规则"], y=df["剩余"], name="剩余",
                             marker_color="#2ECC71",
                             text=df["剩余"], textposition="outside"))
        fig.add_trace(go.Bar(x=df["规则"], y=df["淘汰"], name="该步淘汰",
                             marker_color="#E74C3C",
                             text=df["淘汰"], textposition="outside"))
        fig.update_layout(barmode="group", height=280,
                          margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_tickangle=-20,
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        pass
    st.dataframe(df, use_container_width=True, hide_index=True,
                 column_config={
                     "淘汰率%": st.column_config.NumberColumn(format="%.1f%%"),
                     "通过率%": st.column_config.NumberColumn(format="%.1f%%"),
                 })

# ==============================================================
# 配置
# ==============================================================
BASE = Path(__file__).parent
CACHE = BASE / "stock_scanner" / "cache"
CACHE_HK = BASE / "stock_scanner" / "cache_hk"
HIST_START = "2020-06-01"
HIST_END = "2026-05-03"
HK_HIST_START = "20260101"
HK_HIST_END = "20260505"

FEISHU_WEBHOOK = os.getenv(
    "FEISHU_WEBHOOK",
    "https://open.larkoffice.com/open-apis/bot/v2/hook/cda84a53-0002-4d14-b3d8-39c4adb0dda5"
)
FEISHU_KEYWORD = os.getenv("FEISHU_KEYWORD", "收菜")

HIST_CSV = BASE / "V2_R4v4_5of5_主板_2021至今.csv"
SIGNAL_DB = BASE / "signals.db"

st.set_page_config(
    page_title="收菜·尾盘选股",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================
# 缓存加载
# ==============================================================
@st.cache_data(show_spinner=False)
def load_codes() -> list:
    return json.load(open(BASE / "target_b_codes.json"))

@st.cache_data(show_spinner=False)
def load_name_map() -> dict:
    df = pd.read_csv(BASE / "name_map.csv", index_col=0)
    df.index = df.index.astype(str).str.zfill(6)
    return df.iloc[:, 0].to_dict()

@st.cache_data(show_spinner=False)
def load_history_csv() -> pd.DataFrame:
    if HIST_CSV.exists():
        df = pd.read_csv(HIST_CSV, dtype={"代码": str})
        df["代码"] = df["代码"].str.zfill(6)
        df["命中日期"] = pd.to_datetime(df["命中日期"])
        return df
    return pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_hist_parquet(code: str):
    qfq = CACHE / f"daily_{code}_{HIST_START}_{HIST_END}.parquet"
    raw = CACHE / f"daily_raw_{code}_{HIST_START}_{HIST_END}.parquet"
    if not qfq.exists() or not raw.exists():
        return None, None
    q = pd.read_parquet(qfq); q["date"] = pd.to_datetime(q["date"])
    r = pd.read_parquet(raw); r["date"] = pd.to_datetime(r["date"])
    return q.sort_values("date").reset_index(drop=True), r.sort_values("date").reset_index(drop=True)

CODES = load_codes()
NAME_MAP = load_name_map()

# ---- HK 加载 ----
@st.cache_data(show_spinner=False)
def load_codes_hk() -> list:
    p = BASE / "hk_codes.json"
    return json.load(open(p)) if p.exists() else []

@st.cache_data(show_spinner=False)
def load_name_map_hk() -> dict:
    p = BASE / "hk_name_map.csv"
    if not p.exists(): return {}
    df = pd.read_csv(p, index_col=0)
    df.index = df.index.astype(str).str.zfill(5)
    return df.iloc[:, 0].to_dict()

@st.cache_data(show_spinner=False)
def load_hist_parquet_hk(code: str):
    qfq = CACHE_HK / f"daily_{code}_{HK_HIST_START}_{HK_HIST_END}.parquet"
    raw = CACHE_HK / f"daily_raw_{code}_{HK_HIST_START}_{HK_HIST_END}.parquet"
    if not qfq.exists() or not raw.exists():
        return None, None
    q = pd.read_parquet(qfq); q["date"] = pd.to_datetime(q["date"])
    r = pd.read_parquet(raw); r["date"] = pd.to_datetime(r["date"])
    return q.sort_values("date").reset_index(drop=True), r.sort_values("date").reset_index(drop=True)

CODES_HK = load_codes_hk()
NAME_MAP_HK = load_name_map_hk()

# ==============================================================
# 核心扫描逻辑
# ==============================================================
def evaluate_one(code, qfq_hist, raw_hist, today_row):
    today_df = pd.DataFrame([today_row])
    qfq_full = pd.concat([qfq_hist, today_df], ignore_index=True)
    raw_full = pd.concat([raw_hist, today_df], ignore_index=True)
    res = evaluate_v2(qfq_full, raw_full)
    if res["all_pass"]:
        yday = float(raw_hist["close"].iloc[-1]) if len(raw_hist) else today_row["close"]
        return {
            "代码": code,
            "名称": NAME_MAP.get(code, ""),
            "现价": round(today_row["close"], 3),
            "昨收": round(yday, 3),
            "涨跌幅%": round((today_row["close"] / yday - 1) * 100, 2),
            "盘中最高%": round((today_row["high"] / yday - 1) * 100, 2),
            "成交额(亿)": round(today_row["amount"] / 1e8, 2),
        }
    return None

def replay_one_date(target_date: pd.Timestamp, progress=None) -> pd.DataFrame:
    hits = []
    for i, code in enumerate(CODES):
        try:
            qfq, raw = load_hist_parquet(code)
            if qfq is None or len(qfq) < 70:
                continue
            if not (raw["date"] == target_date).any():
                continue
            idx = raw[raw["date"] == target_date].index[0]
            if idx < 70: continue
            r = raw.iloc[idx]
            today = {
                "date": target_date,
                "open": float(r["open"]), "high": float(r["high"]),
                "low": float(r["low"]), "close": float(r["close"]),
                "volume": float(r["volume"]), "amount": float(r["amount"]),
            }
            qidx = qfq[qfq["date"] == target_date].index[0]
            h = evaluate_one(code, qfq.iloc[:qidx], raw.iloc[:idx], today)
            if h: hits.append(h)
        except Exception:
            continue
        if progress and (i + 1) % 50 == 0:
            progress.progress((i + 1) / len(CODES), f"扫描中 {i+1}/{len(CODES)}  已命中 {len(hits)}")
    return pd.DataFrame(hits)

def scan_live_once(progress=None) -> pd.DataFrame:
    """实盘: 拉全市场快照, 扫描。优先用 fast_spot 并发裸接口(~10s)"""
    if progress: progress.progress(0.05, "拉 A 股全市场快照(fast_spot)...")
    try:
        from fast_spot import fast_a_spot
        df = fast_a_spot()
    except Exception:
        import akshare as ak
        df = ak.stock_zh_a_spot_em()
    df["代码"] = df["代码"].astype(str).str.zfill(6)
    df = df[df["代码"].isin(CODES)].reset_index(drop=True)
    if progress: progress.progress(0.30, f"开始扫描 {len(df)} 支...")
    hits = []
    for i, row in df.iterrows():
        code = row["代码"]
        try:
            qfq, raw = load_hist_parquet(code)
            if qfq is None or len(qfq) < 70: continue
            today = {
                "date": pd.Timestamp.now().normalize(),
                "open": float(row["今开"]), "high": float(row["最高"]),
                "low": float(row["最低"]), "close": float(row["最新价"]),
                "volume": float(row["成交量"]), "amount": float(row["成交额"]),
            }
            h = evaluate_one(code, qfq, raw, today)
            if h: hits.append(h)
        except Exception:
            continue
        if progress and (i + 1) % 50 == 0:
            progress.progress((i+1) / len(df), f"扫描 {i+1}/{len(df)} 命中 {len(hits)}")
    return pd.DataFrame(hits)


# ============ 港股扫描 ============
def evaluate_one_hk(code, qfq_hist, raw_hist, today_row,
                   bigrise_threshold=8.0, amount_threshold=5e7):
    today_df = pd.DataFrame([today_row])
    qfq_full = pd.concat([qfq_hist, today_df], ignore_index=True)
    raw_full = pd.concat([raw_hist, today_df], ignore_index=True)
    res = evaluate_hk(qfq_full, raw_full, bigrise_threshold, amount_threshold)
    rules = {k: res[k] for k in ("r1", "r2", "r3", "r4", "r5")}
    pass_cnt = sum(rules.values())
    yday = float(raw_hist["close"].iloc[-1]) if len(raw_hist) else today_row["close"]
    return {
        "代码": code,
        "名称": NAME_MAP_HK.get(code, ""),
        "现价": round(today_row["close"], 3),
        "昨收": round(yday, 3),
        "涨跌幅%": round((today_row["close"] / yday - 1) * 100, 2),
        "盘中最高%": round((today_row["high"] / yday - 1) * 100, 2),
        "成交额(亿)": round(today_row["amount"] / 1e8, 2),
        "命中规则": pass_cnt,
        "R1": rules["r1"], "R2": rules["r2"], "R3": rules["r3"],
        "R4": rules["r4"], "R5": rules["r5"],
        "5/5": res["all_pass"],
    }


def scan_live_once_hk(progress=None, min_rules=5,
                     bigrise_threshold=8.0, amount_threshold=5e7) -> pd.DataFrame:
    """港股实盘(旧版, 保留兼容): 优先 fast_spot, 回退 akshare"""
    if progress: progress.progress(0.05, "拉港股全市场快照(fast_spot, ~9s)...")
    try:
        from fast_spot import fast_hk_spot
        df = fast_hk_spot()
    except Exception:
        import akshare as ak
        df = ak.stock_hk_spot()
    if progress: progress.progress(0.50, f"快照已到 {len(df)} 支, 数值化中...")
    df["代码"] = df["代码"].astype(str).str.replace("hk", "", regex=False).str.zfill(5)
    df = df[df["代码"].isin(CODES_HK)].reset_index(drop=True)
    for col in ["最新价", "成交额", "昨收", "最高", "最低", "今开", "成交量"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["最新价", "今开", "最高", "最低"])
    if progress: progress.progress(0.55, f"开始扫描 {len(df)} 支...")
    all_rows = []
    total = max(len(df), 1)
    for i, row in df.iterrows():
        code = row["代码"]
        try:
            qfq, raw = load_hist_parquet_hk(code)
            if qfq is None or len(qfq) < 65: continue
            today = {
                "date": pd.Timestamp.now().normalize(),
                "open": float(row["今开"]), "high": float(row["最高"]),
                "low": float(row["最低"]), "close": float(row["最新价"]),
                "volume": float(row["成交量"]), "amount": float(row["成交额"]),
            }
            h = evaluate_one_hk(code, qfq, raw, today, bigrise_threshold, amount_threshold)
            if h["命中规则"] >= min_rules:
                all_rows.append(h)
        except Exception:
            continue
        if progress and (i + 1) % 50 == 0:
            pct = 0.55 + 0.45 * (i + 1) / total
            progress.progress(min(pct, 0.99), f"扫描 {i+1}/{total} · 已找到 {len(all_rows)} 支候选")
    return pd.DataFrame(all_rows)


def replay_one_date_hk(target_date, progress=None, min_rules=5,
                      bigrise_threshold=8.0, amount_threshold=5e7):
    all_rows = []
    for i, code in enumerate(CODES_HK):
        try:
            qfq, raw = load_hist_parquet_hk(code)
            if qfq is None or len(qfq) < 65: continue
            if not (raw["date"] == target_date).any(): continue
            idx = raw[raw["date"] == target_date].index[0]
            if idx < 65: continue
            r = raw.iloc[idx]
            today = {
                "date": target_date,
                "open": float(r["open"]), "high": float(r["high"]),
                "low": float(r["low"]), "close": float(r["close"]),
                "volume": float(r["volume"]), "amount": float(r["amount"]),
            }
            qidx = qfq[qfq["date"] == target_date].index[0]
            h = evaluate_one_hk(code, qfq.iloc[:qidx], raw.iloc[:idx], today,
                                bigrise_threshold, amount_threshold)
            if h["命中规则"] >= min_rules:
                all_rows.append(h)
        except Exception:
            continue
        if progress and (i + 1) % 100 == 0:
            progress.progress((i+1) / len(CODES_HK), f"扫描 {i+1}/{len(CODES_HK)} 候选 {len(all_rows)}")
    return pd.DataFrame(all_rows)

def push_feishu(hits_df: pd.DataFrame, title: str = "尾盘信号", market: str = "A"):
    import requests
    if hits_df.empty: return False
    has_amount = "成交额(亿)" in hits_df.columns
    if market == "HK":
        rows = ["| 代码 | 名称 | 现价 | 涨跌幅 | 盘中最高 | 成交额(亿HKD) |",
                "|---|---|---|---|---|---|"]
        for _, h in hits_df.iterrows():
            rows.append(f"| {h['代码']} | {h['名称']} | {h['现价']} | {h['涨跌幅%']:+.2f}% | {h['盘中最高%']:+.2f}% | {h.get('成交额(亿)', 0)} |")
        tpl = "red"; flag = "🇭🇰"; market_tag = "港股"
    else:
        rows = ["| 代码 | 名称 | 现价 | 涨跌幅 | 盘中最高 |", "|---|---|---|---|---|"]
        for _, h in hits_df.iterrows():
            rows.append(f"| {h['代码']} | {h['名称']} | {h['现价']} | {h['涨跌幅%']:+.2f}% | {h['盘中最高%']:+.2f}% |")
        tpl = "blue"; flag = "📊"; market_tag = "A股"
    card = {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text",
                                 "content": f"{flag} {FEISHU_KEYWORD}·{market_tag}{title} ({len(hits_df)})"},
                       "template": tpl},
            "elements": [
                {"tag": "div", "text": {"tag": "lark_md",
                    "content": f"**时间**:{datetime.now():%Y-%m-%d %H:%M:%S}  \n"
                               f"**命中**:{len(hits_df)} 支"}},
                {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(rows)}},
                {"tag": "note", "elements": [
                    {"tag": "plain_text", "content": f"{FEISHU_KEYWORD} · by 收菜选股"}]},
            ],
        }
    }
    try:
        r = requests.post(FEISHU_WEBHOOK, json=card, timeout=10)
        return r.status_code == 200
    except Exception as e:
        st.error(f"飞书推送失败: {e}")
        return False

# ==============================================================
# 页面
# ==============================================================
st.title("📊 收菜 · 尾盘 5 选 5 选股")
st.caption(f"A股主板 {len(CODES)} 支 · 港股 {len(CODES_HK)} 支 · V2 + R4 v4 规则 · 数据源 AKShare")

tab_live, tab_replay, tab_elite, tab_r7, tab_hk5, tab_hk4, tab_hist, tab_stock, tab_rules = st.tabs([
    "🔴 A股实时", "⏪ A股回放", "🏆 A股精英", "🚀 A股蓄势启动", "🇭🇰 港股 5/5", "🇭🇰 港股 4/5", "📜 历史信号库", "📈 个股 K 线", "⚙️ 规则说明"
])

# ---------- Tab 1: 实时监控 ----------
with tab_live:
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        if st.button("🔍 立即扫描一次", type="primary", use_container_width=True):
            prog = st.progress(0, "启动...")
            t0 = time.time()
            try:
                hits = scan_live_once(prog)
                prog.empty()
                st.session_state["last_live_hits"] = hits
                st.session_state["last_live_ts"] = datetime.now()
                elapsed = time.time() - t0
                if len(hits) > 0:
                    push_feishu(hits, "实时扫描")
                    st.success(f"✅ 命中 {len(hits)} 支, 耗时 {elapsed:.1f}s, 已推送飞书")
                else:
                    st.info(f"本轮无命中, 耗时 {elapsed:.1f}s")
            except Exception as e:
                st.error(f"扫描失败: {e}")
    with c2:
        auto = st.checkbox("🔁 自动 30s 刷新", key="auto_refresh")
    with c3:
        now = datetime.now()
        in_window = dtime(14, 40) <= now.time() <= dtime(14, 55)
        if in_window:
            st.success(f"⏰ 当前在尾盘窗口内 ({now:%H:%M:%S})")
        else:
            st.info(f"当前时间 {now:%H:%M:%S} · 尾盘窗口 14:40-14:55")

    st.divider()
    last_hits = st.session_state.get("last_live_hits", pd.DataFrame())
    last_ts = st.session_state.get("last_live_ts")
    if last_ts:
        st.caption(f"最近一次扫描: {last_ts:%Y-%m-%d %H:%M:%S}  ·  命中 {len(last_hits)} 支")
    if not last_hits.empty:
        st.dataframe(last_hits, use_container_width=True, hide_index=True,
                     column_config={
                         "涨跌幅%": st.column_config.NumberColumn(format="%.2f%%"),
                         "盘中最高%": st.column_config.NumberColumn(format="%.2f%%"),
                     })
    else:
        st.caption("尚无数据 · 点击「立即扫描一次」或等待自动刷新")

    if auto:
        time.sleep(30)
        st.rerun()

# ---------- Tab 2: 历史回放 ----------
with tab_replay:
    st.subheader("⏪ 历史日期回放")
    st.write("用某一天的收盘数据模拟当天尾盘状态,验证规则在历史上的表现。")
    c1, c2 = st.columns([1, 3])
    with c1:
        replay_date = st.date_input("选择回放日期",
                                    value=date(2024, 10, 9),
                                    min_value=date(2021, 1, 4),
                                    max_value=date(2026, 5, 3))
        push = st.checkbox("推送飞书", value=False, key="replay_push")
        run_btn = st.button("▶️ 开始回放", type="primary", use_container_width=True)
    with c2:
        if run_btn:
            prog = st.progress(0, "启动...")
            t0 = time.time()
            hits = replay_one_date(pd.Timestamp(replay_date), prog)
            prog.empty()
            elapsed = time.time() - t0
            st.success(f"✅ 完成 · 命中 {len(hits)} 支 · 耗时 {elapsed:.1f}s")
            if not hits.empty:
                st.dataframe(hits, use_container_width=True, hide_index=True)
                if push:
                    push_feishu(hits, f"回放 {replay_date}")
                    st.info("已推送到飞书群")
                csv = hits.to_csv(index=False).encode("utf-8-sig")
                st.download_button("⬇️ 下载 CSV", csv, f"回放_{replay_date}.csv", "text/csv")
            else:
                st.warning("当日无信号命中")

# ---------- Tab 3: A股精英 (R6 Pro Elite-A) ----------
ELITE_COL_CFG = {
    "涨跌幅%":   st.column_config.NumberColumn(format="%.2f%%"),
    "盘中最高%": st.column_config.NumberColumn(format="%.2f%%"),
    "HC回落%":   st.column_config.NumberColumn(format="%.2f%%"),
    "换手%":     st.column_config.NumberColumn(format="%.2f%%"),
    "MA5偏离%":  st.column_config.NumberColumn(format="%.2f%%"),
    "10日涨%":   st.column_config.NumberColumn(format="%.1f%%"),
    "60日涨%":   st.column_config.NumberColumn(format="%.1f%%"),
}

with tab_elite:
    st.subheader("🏆 A 股精英 · R6 Pro Elite-A")
    st.caption("急涨回踩日精选 · 大赢率 26.8%(基线 17.8%)· 做 T/波段 优先标的")

    with st.expander("⚙️ 规则参数(可拖动滑条实时调整)", expanded=False):
        elite_params = render_param_panel(ELITE_PARAM_SPEC, ELITE_DEFAULT_PARAMS,
                                          key_prefix="elite", n_cols=3)
        cc1, cc2 = st.columns([1, 5])
        with cc1:
            if st.button("🔄 重置默认", key="elite_reset"):
                for k, *_ in ELITE_PARAM_SPEC:
                    st.session_state.pop(f"elite_{k}", None)
                st.rerun()
        with cc2:
            st.caption("✏️ 修改参数后,**重新点击下方扫描按钮**即可应用")

    elite_mode = st.radio("模式", ["🔴 实时扫描", "⏪ 历史回放"],
                          horizontal=True, key="elite_mode")

    if elite_mode == "🔴 实时扫描":
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            run_btn = st.button("🔍 立即扫描一次", type="primary",
                                use_container_width=True, key="elite_live_btn")
        with c2:
            push_elite = st.checkbox("推送飞书", value=True, key="elite_push")
        with c3:
            now = datetime.now()
            in_window = dtime(14, 40) <= now.time() <= dtime(14, 55)
            if in_window:
                st.success(f"⏰ 尾盘窗口内 ({now:%H:%M:%S})")
            else:
                st.info(f"当前 {now:%H:%M:%S} · 尾盘窗口 14:40-14:55")

        if run_btn:
            prog = st.progress(0, "启动...")
            t0 = time.time()
            try:
                hits, funnel, total = scan_elite_live(elite_params, prog)
                prog.empty()
                elapsed = time.time() - t0
                st.session_state["elite_live_hits"] = hits
                st.session_state["elite_live_funnel"] = funnel
                st.session_state["elite_live_total"] = total
                st.session_state["elite_live_ts"] = datetime.now()
                if len(hits) > 0:
                    if push_elite:
                        push_feishu(hits, "精英扫描", market="A")
                        st.success(f"✅ 精英命中 {len(hits)} 支 · 耗时 {elapsed:.1f}s · 已推送飞书")
                    else:
                        st.success(f"✅ 精英命中 {len(hits)} 支 · 耗时 {elapsed:.1f}s")
                else:
                    st.info(f"⚪ 本轮无精英信号 · 候选 {total} · 耗时 {elapsed:.1f}s · 看下方漏斗找瓶颈")
            except Exception as e:
                st.error(f"扫描失败: {e}")
                import traceback; st.code(traceback.format_exc())

        st.divider()
        last_hits = st.session_state.get("elite_live_hits", pd.DataFrame())
        last_funnel = st.session_state.get("elite_live_funnel", [])
        last_total = st.session_state.get("elite_live_total", 0)
        last_ts = st.session_state.get("elite_live_ts")
        if last_ts:
            st.caption(f"最近一次扫描: {last_ts:%Y-%m-%d %H:%M:%S} · 精英命中 {len(last_hits)} 支")
        if last_funnel:
            render_funnel(last_funnel, last_total)
            st.divider()
        if not last_hits.empty:
            st.dataframe(last_hits, use_container_width=True, hide_index=True,
                         column_config=ELITE_COL_CFG)
            csv = last_hits.to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ 下载 CSV", csv,
                               f"elite_{datetime.now():%Y%m%d_%H%M}.csv", "text/csv",
                               key="elite_live_dl")
        else:
            st.caption("尚无命中数据 · 点击「立即扫描一次」")

    else:  # 历史回放
        c1, c2 = st.columns([1, 3])
        with c1:
            elite_date = st.date_input("回放日期",
                                       value=date(2025, 12, 22),
                                       min_value=date(2024, 1, 4),
                                       max_value=date(2026, 5, 3),
                                       key="elite_rdate")
            elite_push_r = st.checkbox("推送飞书", value=False, key="elite_push_r")
            elite_run = st.button("▶️ 回放", type="primary",
                                  use_container_width=True, key="elite_run")
        with c2:
            if elite_run:
                prog = st.progress(0, "启动...")
                t0 = time.time()
                hits, funnel, total = scan_elite_replay(pd.Timestamp(elite_date),
                                                        elite_params, prog)
                prog.empty()
                elapsed = time.time() - t0
                if not hits.empty:
                    st.success(f"✅ {elite_date} 精英命中 {len(hits)} 支 · 候选 {total} · 耗时 {elapsed:.1f}s")
                else:
                    st.info(f"⚪ {elite_date} 无精英信号 · 候选 {total} · 耗时 {elapsed:.1f}s · 看下方漏斗")
                if funnel:
                    render_funnel(funnel, total)
                    st.divider()
                if not hits.empty:
                    st.dataframe(hits, use_container_width=True, hide_index=True,
                                 column_config=ELITE_COL_CFG)
                    if elite_push_r:
                        push_feishu(hits, f"精英回放 {elite_date}", market="A")
                        st.info("已推送到飞书")
                    csv = hits.to_csv(index=False).encode("utf-8-sig")
                    st.download_button("⬇️ 下载 CSV", csv,
                                       f"elite_{elite_date}.csv", "text/csv",
                                       key="elite_replay_dl")

    with st.expander("📖 规则说明 & 回测数据"):
        st.markdown(ELITE_RULES_DOC)


# ==============================================================
# Tab: R7 A 股蓄势启动
# ==============================================================
R7_COL_CFG = {
    "涨跌幅%":  st.column_config.NumberColumn(format="%.2f%%"),
    "60日%":   st.column_config.NumberColumn(format="%.1f%%"),
    "20日%":   st.column_config.NumberColumn(format="%.1f%%"),
    "5日%":    st.column_config.NumberColumn(format="%.1f%%"),
    "位置%":   st.column_config.NumberColumn(format="%.1f%%"),
    "底部宽%": st.column_config.NumberColumn(format="%.1f%%"),
    "蓄势涨%": st.column_config.NumberColumn(format="%.1f%%"),
    "实体%":   st.column_config.NumberColumn(format="%+.2f%%"),
    "20H新高": st.column_config.CheckboxColumn("20H新高"),
}

with tab_r7:
    st.subheader("🚀 A 股蓄势启动 · R7 Coiled Launch")
    st.caption("慢牛底部震荡后的突破日精选 · 灵感来源: 华宏科技/冠豪高新/永杉锂业/莲花控股 等 5 例")

    with st.expander("⚙️ 规则参数(可拖动滑条实时调整)", expanded=False):
        r7_params = render_param_panel(R7_PARAM_SPEC, R7_DEFAULT_PARAMS,
                                        key_prefix="r7", n_cols=3)
        cc1, cc2 = st.columns([1, 5])
        with cc1:
            if st.button("🔄 重置默认", key="r7_reset"):
                for k, *_ in R7_PARAM_SPEC:
                    st.session_state.pop(f"r7_{k}", None)
                st.rerun()
        with cc2:
            st.caption("✏️ 修改参数后,**重新点击下方扫描按钮**即可应用")

    r7_mode = st.radio("模式", ["🔴 实时扫描", "⏪ 历史回放"],
                       horizontal=True, key="r7_mode")

    if r7_mode == "🔴 实时扫描":
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            r7_run = st.button("🔍 立即扫描一次", type="primary",
                               use_container_width=True, key="r7_live_btn")
        with c2:
            r7_push = st.checkbox("推送飞书", value=False, key="r7_push",
                                  help="R7 主要用于盘中/尾盘捕捉启动,默认不推送")
        with c3:
            now = datetime.now()
            if dtime(14, 30) <= now.time() <= dtime(14, 58):
                st.success(f"⏰ 尾盘观察窗口 ({now:%H:%M:%S})")
            else:
                st.info(f"当前 {now:%H:%M:%S} · 建议 14:30-14:58 尾盘扫")

        if r7_run:
            prog = st.progress(0, "启动...")
            t0 = time.time()
            try:
                hits, funnel, total = scan_r7_live(r7_params, prog)
                prog.empty()
                elapsed = time.time() - t0
                st.session_state["r7_hits"] = hits
                st.session_state["r7_funnel"] = funnel
                st.session_state["r7_total"] = total
                st.session_state["r7_ts"] = datetime.now()
                if len(hits) > 0:
                    if r7_push:
                        push_feishu(hits, "R7 蓄势启动", market="A")
                        st.success(f"✅ R7 命中 {len(hits)} 支 · 耗时 {elapsed:.1f}s · 已推送飞书")
                    else:
                        st.success(f"✅ R7 命中 {len(hits)} 支 · 耗时 {elapsed:.1f}s")
                else:
                    st.info(f"⚪ 本轮无 R7 信号 · 候选 {total} · 耗时 {elapsed:.1f}s · 看下方漏斗")
            except Exception as e:
                st.error(f"扫描失败: {e}")
                import traceback; st.code(traceback.format_exc())

        st.divider()
        last_hits = st.session_state.get("r7_hits", pd.DataFrame())
        last_funnel = st.session_state.get("r7_funnel", [])
        last_total = st.session_state.get("r7_total", 0)
        last_ts = st.session_state.get("r7_ts")
        if last_ts:
            st.caption(f"最近一次扫描: {last_ts:%Y-%m-%d %H:%M:%S} · R7 命中 {len(last_hits)} 支")
        if last_funnel:
            render_funnel(last_funnel, last_total)
            st.divider()
        if not last_hits.empty:
            st.dataframe(last_hits, use_container_width=True, hide_index=True,
                         column_config=R7_COL_CFG)
            csv = last_hits.to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ 下载 CSV", csv,
                               f"r7_{datetime.now():%Y%m%d_%H%M}.csv", "text/csv",
                               key="r7_live_dl")
        else:
            st.caption("尚无命中数据 · 点击「立即扫描一次」")

    else:  # 历史回放
        c1, c2 = st.columns([1, 3])
        with c1:
            r7_date = st.date_input("回放日期", value=date(2026, 4, 30),
                                    min_value=date(2024, 1, 4),
                                    max_value=date(2026, 5, 3),
                                    key="r7_rdate")
            r7_run_r = st.button("▶️ 回放", type="primary",
                                 use_container_width=True, key="r7_run_r")
        with c2:
            if r7_run_r:
                prog = st.progress(0, "启动...")
                t0 = time.time()
                hits, funnel, total = scan_r7_replay(pd.Timestamp(r7_date),
                                                      r7_params, prog)
                prog.empty()
                elapsed = time.time() - t0
                if not hits.empty:
                    st.success(f"✅ {r7_date} R7 命中 {len(hits)} 支 · 候选 {total} · 耗时 {elapsed:.1f}s")
                else:
                    st.info(f"⚪ {r7_date} 无 R7 信号 · 候选 {total} · 耗时 {elapsed:.1f}s · 看下方漏斗")
                if funnel:
                    render_funnel(funnel, total)
                    st.divider()
                if not hits.empty:
                    st.dataframe(hits, use_container_width=True, hide_index=True,
                                 column_config=R7_COL_CFG)
                    csv = hits.to_csv(index=False).encode("utf-8-sig")
                    st.download_button("⬇️ 下载 CSV", csv,
                                       f"r7_{r7_date}.csv", "text/csv",
                                       key="r7_replay_dl")

    with st.expander("📖 R7 规则说明 & 设计思路"):
        st.markdown(R7_RULES_DOC)

    # ---- 净值回测可视化 ----
    eq_summary_p = Path(__file__).parent / "r7_equity_v2_summary.csv"
    eq_curves_p  = Path(__file__).parent / "r7_equity_v2_curves.csv"
    if eq_summary_p.exists() and eq_curves_p.exists():
        with st.expander("📈 2024-2025 净值回测 (每笔 1% 仓位 · 含止损止盈对比)", expanded=False):
            st.caption("基于 2728 笔 R7 历史信号, 每笔固定 1% 仓位, 单日最多 10 笔, 止损止盈策略全对比")
            summary = pd.read_csv(eq_summary_p)
            st.dataframe(summary, use_container_width=True, hide_index=True,
                         column_config={
                             "最终收益%": st.column_config.NumberColumn(format="%.1f%%"),
                             "年化%":     st.column_config.NumberColumn(format="%.1f%%"),
                             "最大回撤%": st.column_config.NumberColumn(format="%.1f%%"),
                             "Sharpe":   st.column_config.NumberColumn(format="%.2f"),
                         })
            curves = pd.read_csv(eq_curves_p)
            curves["date"] = pd.to_datetime(curves["date"])
            default_pick = ["A5 全部 · T+1半仓+5% 止损-3%",
                            "A2 全部 · 止损-3%",
                            "B2 稀疏 · 止损-3%",
                            "A1 全部 · 无止损 · T+5 出"]
            avail = curves["策略"].unique().tolist()
            default_pick = [x for x in default_pick if x in avail]
            picked = st.multiselect("对比策略", options=avail,
                                    default=default_pick, key="r7_eq_picked")
            if picked:
                import plotly.graph_objects as go
                fig = go.Figure()
                for p in picked:
                    sub = curves[curves["策略"] == p].sort_values("date")
                    fig.add_trace(go.Scatter(x=sub["date"], y=sub["cum"],
                                             mode="lines", name=p))
                fig.update_layout(height=420,
                                  xaxis_title="日期",
                                  yaxis_title="累计收益 (%)",
                                  hovermode="x unified",
                                  margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig, use_container_width=True)
                st.caption("💡 同日多笔信号等权分摊仓位; 所有策略都用同样的 R7 原始信号池, "
                           "差异仅来自 止损/止盈/稀疏过滤 的组合方式")


# ---------- HK 共享渲染逻辑 (参数化版) ----------
def render_hk_tab(target_min_rules: int, key_prefix: str, title_suffix: str):
    """
    target_min_rules: 5 = 严格 5/5; 4 = 仅显示 4/5 (差 1 条)
    """
    if len(CODES_HK) == 0:
        st.warning("未找到 hk_codes.json, 请先跑 build_hk_universe.py + fetch_hk_history.py")
        return
    st.caption(f"目标池: {len(CODES_HK)} 支港股 (成交额 ≥ 100 万 HKD) · "
               f"数据范围 {HK_HIST_START} ~ {HK_HIST_END} · {title_suffix}")

    with st.expander("⚙️ 规则参数(可拖动滑条实时调整)", expanded=False):
        params = render_param_panel(HK_PARAM_SPEC, HK_DEFAULT_PARAMS,
                                    key_prefix=f"{key_prefix}_param", n_cols=3)
        cc1, cc2 = st.columns([1, 5])
        with cc1:
            if st.button("🔄 重置默认", key=f"{key_prefix}_reset"):
                for k, *_ in HK_PARAM_SPEC:
                    st.session_state.pop(f"{key_prefix}_param_{k}", None)
                st.rerun()
        with cc2:
            st.caption("✏️ 修改参数后,**重新点击下方扫描按钮**即可应用")

    push_default = (target_min_rules == 5)
    push_chk = st.checkbox("命中后推送飞书", value=push_default,
                           key=f"{key_prefix}_push_chk",
                           help="5/5 默认推送; 4/5 默认关闭, 避免噪音")

    st.divider()
    mode = st.radio("模式", ["🔴 实时扫描", "⏪ 历史回放"], horizontal=True, key=f"{key_prefix}_mode")

    if mode == "🔴 实时扫描":
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            if st.button("🔍 立即扫描一次", type="primary", use_container_width=True,
                         key=f"{key_prefix}_btn"):
                prog = st.progress(0, "启动...")
                t0 = time.time()
                try:
                    hits, funnel, total = scan_hk_live(params, target_min_rules, prog)
                    prog.empty()
                    elapsed = time.time() - t0
                    st.session_state[f"{key_prefix}_hits"] = hits
                    st.session_state[f"{key_prefix}_funnel"] = funnel
                    st.session_state[f"{key_prefix}_total"] = total
                    st.session_state[f"{key_prefix}_ts"] = datetime.now()
                    st.session_state[f"{key_prefix}_elapsed"] = elapsed
                    if len(hits) > 0:
                        if push_chk:
                            push_feishu(hits, f"港股{title_suffix}", market="HK")
                            st.success(f"✅ {title_suffix} 命中 {len(hits)} 支 · 耗时 {elapsed:.1f}s · 已推送飞书")
                        else:
                            st.success(f"✅ {title_suffix} 命中 {len(hits)} 支 · 耗时 {elapsed:.1f}s")
                    else:
                        st.info(f"⚪ {title_suffix} 命中: 0 支 · 候选 {total} · 耗时 {elapsed:.1f}s · 看下方漏斗找瓶颈")
                except Exception as e:
                    st.error(f"扫描失败: {e}")
                    import traceback; st.code(traceback.format_exc())
        with c2:
            auto = st.checkbox("🔁 自动 5min 刷新", key=f"{key_prefix}_auto")
        with c3:
            now = datetime.now()
            hk_open = (dtime(9, 30) <= now.time() <= dtime(12, 0)) or \
                      (dtime(13, 0) <= now.time() <= dtime(16, 0))
            if hk_open:
                st.success(f"⏰ 港股交易中 ({now:%H:%M:%S} HKT)")
            else:
                st.info(f"港股休市中 · 交易时段 09:30-12:00 / 13:00-16:00")

        last_hits = st.session_state.get(f"{key_prefix}_hits", pd.DataFrame())
        last_funnel = st.session_state.get(f"{key_prefix}_funnel", [])
        last_total = st.session_state.get(f"{key_prefix}_total", 0)
        last_ts = st.session_state.get(f"{key_prefix}_ts")
        if last_ts:
            st.caption(f"最近一次扫描: {last_ts:%Y-%m-%d %H:%M:%S} · {title_suffix} 命中 {len(last_hits)} 支")
        if last_funnel:
            render_funnel(last_funnel, last_total)
            st.divider()
        if not last_hits.empty:
            sort_cols = ["涨跌幅%"] if target_min_rules == 5 else ["命中规则", "涨跌幅%"]
            st.dataframe(last_hits.sort_values(sort_cols, ascending=False),
                         use_container_width=True, hide_index=True,
                         column_config={
                             "涨跌幅%": st.column_config.NumberColumn(format="%.2f%%"),
                             "盘中最高%": st.column_config.NumberColumn(format="%.2f%%"),
                             "5/5": st.column_config.CheckboxColumn("5/5"),
                         })
            csv = last_hits.to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ 下载 CSV", csv,
                               f"HK_{title_suffix}_{datetime.now():%Y%m%d_%H%M}.csv",
                               "text/csv", key=f"{key_prefix}_live_dl")
        else:
            st.caption("尚无命中数据 · 点击「立即扫描一次」")

        if auto:
            time.sleep(300)
            st.rerun()

    else:  # 历史回放
        c1, c2 = st.columns([1, 3])
        with c1:
            rdate = st.date_input("回放日期", value=date(2026, 5, 4),
                                  min_value=date(2026, 1, 5),
                                  max_value=date(2026, 5, 5), key=f"{key_prefix}_rdate")
            run = st.button("▶️ 回放", type="primary", use_container_width=True, key=f"{key_prefix}_run")
        with c2:
            if run:
                prog = st.progress(0, "启动...")
                t0 = time.time()
                hits, funnel, total = scan_hk_replay(pd.Timestamp(rdate), params,
                                                     target_min_rules, prog)
                prog.empty()
                elapsed = time.time() - t0
                if not hits.empty:
                    st.success(f"✅ {rdate} {title_suffix} 命中 {len(hits)} 支 · 候选 {total} · 耗时 {elapsed:.1f}s")
                else:
                    st.info(f"⚪ {rdate} {title_suffix} 命中 0 支 · 候选 {total} · 耗时 {elapsed:.1f}s · 看下方漏斗")
                if funnel:
                    render_funnel(funnel, total)
                    st.divider()
                if not hits.empty:
                    sort_cols = ["涨跌幅%"] if target_min_rules == 5 else ["命中规则", "涨跌幅%"]
                    st.dataframe(hits.sort_values(sort_cols, ascending=False),
                                 use_container_width=True, hide_index=True)
                    if push_chk:
                        push_feishu(hits, f"港股{title_suffix} 回放 {rdate}", market="HK")
                        st.info("已推送到飞书")
                    csv = hits.to_csv(index=False).encode("utf-8-sig")
                    st.download_button("⬇️ 下载 CSV", csv,
                                       f"HK_{title_suffix}_{rdate}.csv", "text/csv",
                                       key=f"{key_prefix}_dl")

    with st.expander("📖 港股规则说明"):
        st.markdown(HK_RULES_DOC)


# ---------- Tab 3: 港股 5/5 严格 ----------
with tab_hk5:
    st.subheader("🇭🇰 港股 5/5 严格命中")
    st.caption("五条规则全部满足, 信号最强 · 默认推送飞书")
    render_hk_tab(target_min_rules=5, key_prefix="hk5", title_suffix="5/5")


# ---------- Tab 4: 港股 4/5 候选 ----------
with tab_hk4:
    st.subheader("🇭🇰 港股 4/5 候选观察")
    st.caption("仅差 1 条规则, 用于盯盘候选 · 默认不推送 (噪音多)")
    render_hk_tab(target_min_rules=4, key_prefix="hk4", title_suffix="4/5")


# ---------- Tab 5: 历史信号库 ----------
with tab_hist:
    st.subheader("📜 历史信号库")
    hist_df = load_history_csv()
    if hist_df.empty:
        st.warning("未找到 V2_R4v4_5of5_主板_2021至今.csv, 请先跑全量扫描")
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            year_filter = st.multiselect("年份",
                                         sorted(hist_df["命中日期"].dt.year.unique().tolist()),
                                         default=sorted(hist_df["命中日期"].dt.year.unique().tolist()))
        with c2:
            code_filter = st.text_input("代码(模糊)", "")
        with c3:
            name_filter = st.text_input("名称(模糊)", "")
        with c4:
            hit_only = st.selectbox("T+1 最高 ≥ 2.5%", ["全部", "命中", "未命中"])

        filtered = hist_df[hist_df["命中日期"].dt.year.isin(year_filter)]
        if code_filter:
            filtered = filtered[filtered["代码"].str.contains(code_filter)]
        if name_filter:
            filtered = filtered[filtered["名称"].fillna("").str.contains(name_filter)]
        if hit_only == "命中":
            filtered = filtered[filtered["命中_最高≥2.5"] == True]
        elif hit_only == "未命中":
            filtered = filtered[filtered["命中_最高≥2.5"] == False]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("信号数", len(filtered))
        m2.metric("涉及股票", filtered["代码"].nunique() if len(filtered) else 0)
        rate = filtered["命中_最高≥2.5"].mean() * 100 if len(filtered) else 0
        m3.metric("命中率(≥2.5%)", f"{rate:.1f}%")
        m4.metric("T+1 平均最高", f"{filtered['T1_最高涨幅_pct'].mean():.2f}%" if len(filtered) else "--")

        st.dataframe(filtered.sort_values("命中日期", ascending=False),
                     use_container_width=True, hide_index=True, height=500)
        csv = filtered.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ 下载筛选结果 CSV", csv, "filtered_signals.csv", "text/csv")

# ---------- Tab 4: 个股 K 线 ----------
with tab_stock:
    st.subheader("📈 个股 K 线 + 历史命中标注")
    c1, c2 = st.columns([1, 3])
    with c1:
        code_in = st.text_input("股票代码 (6 位)", "003023")
    with c2:
        days = st.slider("显示最近 N 天", 60, 500, 120, 20)

    if code_in in CODES:
        qfq, raw = load_hist_parquet(code_in)
        if raw is not None:
            name = NAME_MAP.get(code_in, "")
            st.caption(f"**{code_in} {name}** · 不复权 · {raw['date'].min():%Y-%m-%d} ~ {raw['date'].max():%Y-%m-%d}")
            recent = raw.tail(days).copy()
            hist_df = load_history_csv()
            hits_of_code = hist_df[hist_df["代码"] == code_in]["命中日期"].dt.strftime("%Y-%m-%d").tolist() if not hist_df.empty else []

            # K 线图
            try:
                import plotly.graph_objects as go
                fig = go.Figure(data=[go.Candlestick(
                    x=recent["date"], open=recent["open"], high=recent["high"],
                    low=recent["low"], close=recent["close"],
                    increasing_line_color='red', decreasing_line_color='green',
                    name="K线"
                )])
                # 命中日标注
                for d in hits_of_code:
                    d_ts = pd.Timestamp(d)
                    if d_ts in recent["date"].values:
                        hit_row = recent[recent["date"] == d_ts].iloc[0]
                        fig.add_annotation(x=d_ts, y=hit_row["high"] * 1.03,
                                           text="★", showarrow=True, arrowhead=2,
                                           font=dict(size=20, color="orange"))
                fig.update_layout(height=550, xaxis_rangeslider_visible=False,
                                  margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                st.warning("plotly 未安装, 显示表格替代")
                st.dataframe(recent.tail(30), use_container_width=True, hide_index=True)

            if hits_of_code:
                st.success(f"该股历史命中 {len(hits_of_code)} 次: " + ", ".join(hits_of_code))
            else:
                st.info("该股历史无命中")
        else:
            st.error(f"代码 {code_in} 缓存未找到")
    else:
        st.warning(f"代码 {code_in} 不在目标 1284 只主板内")

# ---------- Tab 5: 规则说明 ----------
with tab_rules:
    st.subheader("⚙️ V2 + R4 v4 规则说明")
    st.markdown("""
### R1 · 500 日底部涨幅 ≤ 150%
筛掉已经翻倍起飞的票,只要底部温和上涨的。

### R2 · 中期温和上涨
- 近 60 交易日最低价到今日涨幅 ∈ [40%, 100%]
- 近 20 交易日涨幅 ≥ 10%

### R3 · 量能扩张
- 最近 5 日均量 ≥ 30 日前 5 日均量 × 1.5
- 过去 30 日成交量斜率 > 0
- 近 3 日至少 1 天成交额 ≥ 前 30 日均值 × 2.5 (爆量信号)

### R4 · 连续涨停后冲高回落阴线(本策略核心)
**前置**: T-3 / T-2 / T-1 中至少 2 次涨停(pct ≥ 9.8%)

**T 日形态**:
- 阴线 (close < open)
- 实体 / 均价 ≥ 2%
- 上影 / 实体 ≥ 0.6
- 上影 / 全振幅 ≥ 0.30
- 当日最高 / 昨收 - 1 ≥ 5%(冲高动作)

涵盖两种 K 线: 仙人指路长上影 + 长上影大阴线

### R5 · 成交额 ≥ 3 亿

### 成功判定
T+1 最高价 / T 收盘 ≥ +2.5%

### 回测命中率(V2+R4v4)
- 2021-2026 全样本: 58.3%
- 2025 年: 65.4%

---

## 🇭🇰 港股版规则差异

| 规则 | A 股 | 港股 |
|---|---|---|
| R1 底部涨幅 | ≤ 150% | ≤ 200% (放宽) |
| R2 60 日涨幅 | [40%, 100%] | [40%, 150%] (放宽) |
| R3 量能扩张 | 同 | 同 |
| R4 急涨次数 | T-3/T-2/T-1 ≥ 2 次涨停 (≥9.8%) | T-3/T-2/T-1 ≥ 2 次单日 ≥ **可调阈值** (默认 8%) |
| R5 成交额 | ≥ 3 亿 RMB | ≥ 5000 万 HKD |
| 成功判定 | T+1 高 ≥ +2.5% | T+1 高 ≥ +3% (波动更大) |

**港股说明**: 港股无涨跌停限制, 用单日大涨幅作为"急涨"信号; 阈值在监控页面可滑条调节。""")

# ==============================================================
# 侧边栏
# ==============================================================
with st.sidebar:
    st.header("📡 系统状态")
    st.metric("A 股股票池", f"{len(CODES)} 支")
    st.metric("港股股票池", f"{len(CODES_HK)} 支")
    st.metric("A 股缓存", f"{HIST_START} ~ {HIST_END}")
    st.metric("港股缓存", f"{HK_HIST_START} ~ {HK_HIST_END}")
    webhook_tail = FEISHU_WEBHOOK.split('/')[-1][:8] + "..."
    st.metric("飞书 Webhook", webhook_tail)
    st.metric("关键词", FEISHU_KEYWORD)
    st.divider()
    st.caption("钟振凯 · 收菜 · 尾盘选股 v1.0")
    st.caption(f"当前时间 {datetime.now():%H:%M:%S}")
