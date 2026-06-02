"""
数据拉取模块：使用 AKShare 获取 A 股日线行情 + 本地 Parquet 缓存。
"""
import os
import time
from pathlib import Path

import akshare as ak
import pandas as pd
from tqdm import tqdm

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


def get_stock_list() -> pd.DataFrame:
    """获取 A 股股票列表（沪深主板 + 创业板 + 科创板）"""
    cache_file = CACHE_DIR / "stock_list.parquet"
    if cache_file.exists():
        return pd.read_parquet(cache_file)
    df = ak.stock_info_a_code_name()
    df.to_parquet(cache_file)
    return df


def filter_tradable(stock_df: pd.DataFrame, exclude_st: bool = True,
                    exclude_bse: bool = True) -> pd.DataFrame:
    """过滤 ST 股和北交所（8 开头）"""
    df = stock_df.copy()
    if exclude_st:
        df = df[~df["name"].str.contains("ST", na=False)]
    if exclude_bse:
        df = df[~df["code"].str.startswith(("8", "4"))]
    return df.reset_index(drop=True)


def fetch_daily(code: str, start: str, end: str,
                retry: int = 2, adjust: str = "qfq") -> pd.DataFrame:
    """
    拉单支股票日线
    adjust: "qfq"=前复权(默认,用于R1/R2/R3/R5), ""=不复权(用于R4形态判定)
    返回字段标准化：date, open, close, high, low, volume, amount
    """
    suffix = "" if adjust == "qfq" else f"_{adjust or 'raw'}"
    cache_file = CACHE_DIR / f"daily{suffix}_{code}_{start}_{end}.parquet"
    if cache_file.exists():
        return pd.read_parquet(cache_file)

    for attempt in range(retry + 1):
        try:
            df = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                adjust=adjust,
            )
            if df is None or df.empty:
                return pd.DataFrame()
            # AKShare 返回字段中文，标准化
            rename_map = {
                "日期": "date", "开盘": "open", "收盘": "close",
                "最高": "high", "最低": "low", "成交量": "volume",
                "成交额": "amount",
            }
            df = df.rename(columns=rename_map)
            keep = ["date", "open", "close", "high", "low", "volume", "amount"]
            df = df[[c for c in keep if c in df.columns]]
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
            df.to_parquet(cache_file)
            return df
        except Exception as e:
            if attempt == retry:
                print(f"  [fail] {code}: {e}")
                return pd.DataFrame()
            time.sleep(0.5)
    return pd.DataFrame()


def fetch_many(codes: list, start: str, end: str, sleep: float = 0.1) -> dict:
    """批量拉取，返回 {code: df}"""
    out = {}
    for code in tqdm(codes, desc="fetching"):
        df = fetch_daily(code, start, end)
        if not df.empty:
            out[code] = df
        time.sleep(sleep)
    return out
