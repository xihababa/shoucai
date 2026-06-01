"""
快速实时快照 (绕过 akshare 分页瓶颈)
==================================
直接打东财/新浪 push2 接口,16 线程并发拉全市场。

- A 股全市场 (~5800 支): 8~12 秒  (akshare 原版要 60~120 秒)
- 港股全市场 (~2600 支): 6~10 秒  (akshare 原版要 ~20 秒)

返回的 DataFrame 字段名兼容 akshare 原接口,可直接替换:
  ak.stock_zh_a_spot_em() -> fast_a_spot()
  ak.stock_hk_spot()      -> fast_hk_spot()
"""
import time
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

A_URL = "https://82.push2.eastmoney.com/api/qt/clist/get"
A_PARAMS_BASE = {
    "po": 1, "np": 1,
    "fltt": 2, "invt": 2,
    "fid": "f3",
    # 沪市A + 深市A + 创业板 + 科创板 + 北交所
    "fs": "m:0 t:6,m:0 t:80,m:1 t:2,m:1 t:23,m:0 t:81 s:2048",
    "fields": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f12,f13,f14,f15,f16,f17,f18,f20,f21,f22,f23",
}
# 字段映射 (东财 -> akshare 兼容名)
A_FIELD_MAP = {
    "f12": "代码", "f14": "名称", "f2": "最新价", "f3": "涨跌幅",
    "f4": "涨跌额", "f5": "成交量", "f6": "成交额", "f7": "振幅",
    "f8": "换手率", "f9": "市盈率-动态", "f10": "量比",
    "f15": "最高", "f16": "最低", "f17": "今开", "f18": "昨收",
    "f20": "总市值", "f21": "流通市值", "f22": "涨速", "f23": "市净率",
}

HK_URL = "https://push2.eastmoney.com/api/qt/clist/get"
HK_PARAMS_BASE = {
    "po": 1, "np": 1,
    "fltt": 2, "invt": 2,
    "fid": "f3",
    "fs": "m:128 t:1,m:128 t:2,m:128 t:3,m:128 t:4",  # 港股全市场
    "fields": "f1,f2,f3,f4,f5,f6,f12,f13,f14,f15,f16,f17,f18",
}
HK_FIELD_MAP = {
    "f12": "代码", "f14": "名称", "f2": "最新价", "f3": "涨跌幅",
    "f4": "涨跌额", "f5": "成交量", "f6": "成交额",
    "f15": "最高", "f16": "最低", "f17": "今开", "f18": "昨收",
}


def _fetch_page(url: str, params: dict, pn: int, page_size: int = 100) -> list:
    p = {**params, "pn": pn, "pz": page_size, "_": int(time.time() * 1000)}
    try:
        r = requests.get(url, params=p, timeout=10)
        j = r.json()
        return j.get("data", {}).get("diff", []) or []
    except Exception:
        return []


def _fetch_all(url: str, params: dict, field_map: dict, workers: int = 16,
               progress=None, progress_label: str = "") -> pd.DataFrame:
    # 先拉首页拿 total
    first = requests.get(url, params={**params, "pn": 1, "pz": 100,
                                      "_": int(time.time() * 1000)}, timeout=10).json()
    total = first.get("data", {}).get("total", 0)
    if not total:
        return pd.DataFrame()
    pages = (total + 99) // 100

    if progress:
        progress.progress(0.05, f"{progress_label}并发拉取 {total} 支...")

    rows = list(first.get("data", {}).get("diff", []) or [])
    if pages > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda pn: _fetch_page(url, params, pn), range(2, pages + 1)))
        for r in results:
            rows.extend(r)

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # 重命名为 akshare 兼容字段
    keep = [k for k in field_map if k in df.columns]
    df = df[keep].rename(columns={k: field_map[k] for k in keep})
    # 把 '-' 这种字符串置 NaN
    for col in df.columns:
        if col not in ("代码", "名称"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def fast_a_spot(progress=None) -> pd.DataFrame:
    """A 股全市场实时快照 (兼容 ak.stock_zh_a_spot_em 字段)"""
    return _fetch_all(A_URL, A_PARAMS_BASE, A_FIELD_MAP,
                      progress=progress, progress_label="A股 ")


def fast_hk_spot(progress=None) -> pd.DataFrame:
    """港股全市场实时快照 (兼容 ak.stock_hk_spot 字段)"""
    return _fetch_all(HK_URL, HK_PARAMS_BASE, HK_FIELD_MAP,
                      progress=progress, progress_label="港股 ")


if __name__ == "__main__":
    # 自检
    print("[A 股全市场]")
    t0 = time.time()
    df = fast_a_spot()
    print(f"  {time.time()-t0:.2f}s | {len(df)} 支")
    print(df.head(3).to_string())

    print("\n[港股全市场]")
    t0 = time.time()
    df = fast_hk_spot()
    print(f"  {time.time()-t0:.2f}s | {len(df)} 支")
    print(df.head(3).to_string())
