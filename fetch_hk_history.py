"""
拉港股历史日线 (Phase 1 快速版: 80 个交易日)
==========================================
数据源: ak.stock_hk_hist (东财, 不复权 / 前复权)
缓存: stock_scanner/cache_hk/daily_<code>_<start>_<end>.parquet

策略: 并发 8 线程, 每只股 ~1-2s, 635 支预计 2-3 分钟
"""
import time, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import akshare as ak

BASE = Path("/home/mira/.session/108742591507")
CACHE = BASE / "stock_scanner" / "cache_hk"
CACHE.mkdir(exist_ok=True)
CODES = json.load(open(BASE / "hk_codes.json"))

# 80 个交易日往回拉, 大约 2026-01-15 ~ 2026-05-05
START = "20260101"
END = "20260505"

def fetch_one(code: str):
    """拉一只港股: 不复权 + 前复权 各一份"""
    qfq_path = CACHE / f"daily_{code}_{START}_{END}.parquet"
    raw_path = CACHE / f"daily_raw_{code}_{START}_{END}.parquet"
    if qfq_path.exists() and raw_path.exists():
        return code, "cached"
    try:
        # 港股代码需要 5 位
        c = str(code).zfill(5)
        raw = ak.stock_hk_hist(symbol=c, period="daily", start_date=START, end_date=END, adjust="")
        qfq = ak.stock_hk_hist(symbol=c, period="daily", start_date=START, end_date=END, adjust="qfq")
        if len(raw) < 5 or len(qfq) < 5:
            return code, f"too_short({len(raw)})"
        # 标准化列名
        col_map = {"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
                   "成交量": "volume", "成交额": "amount"}
        raw = raw.rename(columns=col_map)[["date", "open", "high", "low", "close", "volume", "amount"]]
        qfq = qfq.rename(columns=col_map)[["date", "open", "high", "low", "close", "volume", "amount"]]
        raw["date"] = pd.to_datetime(raw["date"])
        qfq["date"] = pd.to_datetime(qfq["date"])
        raw.to_parquet(raw_path)
        qfq.to_parquet(qfq_path)
        return code, f"ok({len(raw)})"
    except Exception as e:
        return code, f"err:{type(e).__name__}"

print(f"[{time.strftime('%H:%M:%S')}] 拉港股历史 {len(CODES)} 支, 时段 {START} ~ {END}")
t0 = time.time()
ok = 0; err = 0; cached = 0; short = 0
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = {ex.submit(fetch_one, c): c for c in CODES}
    for i, fut in enumerate(as_completed(futs)):
        code, status = fut.result()
        if status.startswith("ok"): ok += 1
        elif status == "cached": cached += 1
        elif status.startswith("too_short"): short += 1
        else: err += 1
        if (i + 1) % 50 == 0:
            print(f"  [{time.strftime('%H:%M:%S')}] 进度 {i+1}/{len(CODES)} ok={ok} cached={cached} short={short} err={err}")

print(f"\n[完成] 耗时 {time.time()-t0:.1f}s | ok={ok} cached={cached} short={short} err={err}")
print(f"缓存目录: {CACHE} ({len(list(CACHE.glob('*.parquet')))} 文件)")
