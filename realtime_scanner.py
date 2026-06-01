"""
尾盘 20 分钟实时信号扫描器
=============================
- 数据源: AKShare stock_zh_a_spot_em (全市场快照, 3-5s 全量)
- 判定: V2 + R4 v4 (5/5 规则)
- 提醒: 飞书 IM (im-tools, 推给指定用户)
- 窗口: 每交易日 14:40-14:55, 每 30s 轮询一次
- 去重: 当日已触发的股票不重复推送

用法:
  # 实盘 (需在交易日 14:40 后启动)
  python3 realtime_scanner.py --mode live --user_id <your_open_id>

  # 历史回放 (用某一天的日线尾盘状态模拟, 不走实时 API)
  python3 realtime_scanner.py --mode replay --date 2025-11-07
"""
import os, sys, time, json, argparse, traceback
from datetime import datetime, time as dtime
from pathlib import Path
sys.path.insert(0, '/home/mira/.session/108742591507/stock_scanner')

import pandas as pd
import numpy as np
import requests
import importlib, rules_v2
importlib.reload(rules_v2)
from rules_v2 import evaluate_v2

# ========== 飞书 Webhook ==========
FEISHU_WEBHOOK = os.getenv(
    "FEISHU_WEBHOOK",
    "https://open.larkoffice.com/open-apis/bot/v2/hook/cda84a53-0002-4d14-b3d8-39c4adb0dda5"
)
FEISHU_KEYWORD = os.getenv("FEISHU_KEYWORD", "收菜")  # 关键词必须出现在消息里

BASE = Path("/home/mira/.session/108742591507")
CACHE = BASE / "stock_scanner" / "cache"
CODES = json.load(open(BASE / "target_b_codes.json"))
NAME_MAP = pd.read_csv(BASE / "name_map.csv", index_col=0)
NAME_MAP.index = NAME_MAP.index.astype(str).str.zfill(6)
NAME_MAP = NAME_MAP.iloc[:, 0].to_dict()

# 缓存文件命名 (全量历史 2020-06-01 ~ 2026-05-03)
HIST_START = "2020-06-01"
HIST_END = "2026-05-03"


def load_hist(code: str):
    """读本地 parquet: 返回 (qfq, raw) 两份历史日线 DataFrame"""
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
    """东财 spot_em 快照 → daily 格式 (含 open/high/low/close/volume/amount)"""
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
    """用历史 daily (昨天以前) + 今日快照拼接判定"""
    qfq, raw = load_hist(code)
    if qfq is None or raw is None or len(qfq) < 70:
        return None
    today_df = pd.DataFrame([today_row])
    # 拼接: qfq/raw 共用一份 today_row (尾盘已接近收盘, 复权差异可忽略)
    qfq_full = pd.concat([qfq, today_df], ignore_index=True)
    raw_full = pd.concat([raw, today_df], ignore_index=True)
    res = evaluate_v2(qfq_full, raw_full)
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
    """全市场快照, 只保留目标 1284 只主板"""
    import akshare as ak
    df = ak.stock_zh_a_spot_em()
    df["代码"] = df["代码"].astype(str).str.zfill(6)
    return df[df["代码"].isin(CODES)].reset_index(drop=True)


# ========== 提醒通道 ==========
def push_feishu_webhook(hits: list, title_suffix: str = "") -> bool:
    """通过飞书自定义机器人 Webhook 推送卡片"""
    if not hits:
        return False
    rows = ["| 代码 | 名称 | 现价 | 涨跌幅 | 盘中最高 |", "|---|---|---|---|---|"]
    for h in hits:
        rows.append(
            f"| {h['code']} | {h['name']} | {h['close']:.2f} | "
            f"{h['pct_close']:+.2f}% | {h['pct_high']:+.2f}% |"
        )
    elements = [
        {"tag": "div", "text": {"tag": "lark_md",
            "content": f"**时间**:{datetime.now():%Y-%m-%d %H:%M:%S}  \n"
                       f"**命中数**:{len(hits)} 支\n---"}},
        {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(rows)}},
        {"tag": "hr"},
        {"tag": "note", "elements": [
            {"tag": "plain_text", "content": f"{FEISHU_KEYWORD} · 尾盘5选5信号 {title_suffix}"}]},
    ]
    card = {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text",
                                 "content": f"📊 {FEISHU_KEYWORD}·尾盘信号 ({len(hits)})"},
                       "template": "blue"},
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


def push_feishu_im(user_id: str, hits: list):
    """兼容旧接口 → 走 webhook"""
    if not hits:
        return
    lines = [
        f"【{FEISHU_KEYWORD}·尾盘5选5信号】 {datetime.now():%H:%M:%S}",
        f"命中 {len(hits)} 支:",
        "",
    ]
    for h in hits:
        lines.append(
            f"• {h['code']} {h['name']}  现价 {h['close']:.2f} "
            f"(涨 {h['pct_close']:+.2f}%, 盘中最高 {h['pct_high']:+.2f}%)"
        )
    text = "\n".join(lines)
    print("=" * 60)
    print(text)
    print("=" * 60)
    push_feishu_webhook(hits)
    return text


# ========== 模式 1: 实盘 ==========
def run_live(user_id: str, interval: int = 30):
    sent_today = set()
    print(f"[{datetime.now()}] 实时扫描启动, 目标 {len(CODES)} 支主板")
    while True:
        now = datetime.now().time()
        if now < dtime(14, 40):
            print(f"[{datetime.now():%H:%M:%S}] 未到 14:40, 等待...")
            time.sleep(interval)
            continue
        if now > dtime(14, 55):
            print(f"[{datetime.now():%H:%M:%S}] 超过 14:55, 收盘退出")
            break
        try:
            t0 = time.time()
            spot = fetch_spot_all()
            print(f"  [{datetime.now():%H:%M:%S}] 拉取快照 {len(spot)} 支, 耗时 {time.time()-t0:.1f}s")
            hits = []
            for _, row in spot.iterrows():
                code = row["代码"]
                if code in sent_today:
                    continue
                try:
                    today = build_today_row_from_spot(row)
                    r = evaluate_code_live(code, today)
                    if r:
                        hits.append(r)
                        sent_today.add(code)
                except Exception:
                    continue
            if hits:
                push_feishu_im(user_id, hits)
            print(f"  [{datetime.now():%H:%M:%S}] 本轮新增 {len(hits)}, 累计 {len(sent_today)}")
        except Exception as e:
            print(f"  [error] {e}")
            traceback.print_exc()
        time.sleep(interval)


# ========== 模式 2: 历史回放 ==========
def run_replay(date_str: str):
    """
    用历史日线模拟: 假设当天就是 date_str, 用该日 OHLC 代替 spot 快照
    结果应该跟全量扫描中的该日信号完全一致 (验证链路正确性)
    """
    target_date = pd.Timestamp(date_str)
    print(f"[回放] 模拟日期 {date_str}, 扫描 {len(CODES)} 支主板...")
    hits = []
    t0 = time.time()
    for i, code in enumerate(CODES):
        try:
            qfq, raw = load_hist(code)
            if qfq is None or len(qfq) < 70:
                continue
            # 找到 target_date 在 raw 里的索引
            mask = raw["date"] == target_date
            if not mask.any():
                continue
            idx = raw[mask].index[0]
            if idx < 70:
                continue
            # 模拟: 把 target_date 当天作为 "spot 快照"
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
            # 用 target_date 之前的历史 + 当日快照拼接
            qfq_mask = qfq["date"] == target_date
            if not qfq_mask.any():
                continue
            qfq_idx = qfq[qfq_mask].index[0]
            qfq_hist = qfq.iloc[:qfq_idx]
            raw_hist = raw.iloc[:idx]
            qfq_full = pd.concat([qfq_hist, pd.DataFrame([today])], ignore_index=True)
            raw_full = pd.concat([raw_hist, pd.DataFrame([today])], ignore_index=True)
            res = evaluate_v2(qfq_full, raw_full)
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
        if (i + 1) % 400 == 0:
            print(f"  进度 {i+1}/{len(CODES)} 命中 {len(hits)} 耗时 {time.time()-t0:.1f}s")
    print(f"\n[回放完成] {date_str}: 命中 {len(hits)}, 耗时 {time.time()-t0:.1f}s")
    if hits:
        push_feishu_im("DEMO_USER", hits)
    return hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["live", "replay"], default="replay")
    ap.add_argument("--date", default="2025-11-07", help="回放日期 YYYY-MM-DD")
    ap.add_argument("--user_id", default="", help="飞书 open_id (实盘模式)")
    ap.add_argument("--interval", type=int, default=30)
    args = ap.parse_args()

    if args.mode == "live":
        run_live(args.user_id, args.interval)
    else:
        run_replay(args.date)
