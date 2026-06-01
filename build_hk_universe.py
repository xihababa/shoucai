"""
构建港股目标池: 有流动性 (成交额 > 100 万 HKD)
=====================================
数据源: ak.stock_hk_spot() (新浪)
列: 日期时间, 代码, 中文名称, 英文名称, 交易类型, 最新价, 涨跌额, 涨跌幅, 昨收, 今开, 最高, 最低, 成交量, 成交额, 买一, 卖一
"""
import time, json
from pathlib import Path
import pandas as pd
import akshare as ak

BASE = Path("/home/mira/.session/108742591507")
OUT = BASE / "hk_codes.json"
OUT_META = BASE / "hk_name_map.csv"

print(f"[{time.strftime('%H:%M:%S')}] 拉港股全量快照 (sina)...")
t0 = time.time()
df = ak.stock_hk_spot()
print(f"  {len(df)} 支, 耗时 {time.time()-t0:.1f}s")

# 代码列是 "代码" (字符串, sina 格式 "hk00700" 或纯数字)
df["code"] = df["代码"].astype(str).str.replace("hk", "", regex=False).str.zfill(5)

# 数值转换
for col in ["最新价", "成交额", "昨收", "最高", "最低", "今开", "成交量", "涨跌幅"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 过滤: 有价格 + 成交额 ≥ 100 万
df = df.dropna(subset=["最新价", "成交额"])
df = df[(df["最新价"] > 0) & (df["成交额"] >= 1_000_000)]

# 去除非正股 (代码必须 ≤ 9999)
df["code_int"] = pd.to_numeric(df["code"], errors="coerce")
df = df[(df["code_int"] >= 1) & (df["code_int"] <= 9999)].drop(columns=["code_int"])

df = df.drop_duplicates(subset=["code"]).reset_index(drop=True)

print(f"  过滤后: {len(df)} 支 (正股且成交额 ≥ 100 万 HKD)")

codes = df["code"].tolist()
name_map = dict(zip(df["code"], df["中文名称"]))

json.dump(codes, open(OUT, "w"), ensure_ascii=False)
pd.Series(name_map).to_csv(OUT_META, header=["name"])

print(f"\n[保存] {OUT}  ({len(codes)} 支)")
print(f"[保存] {OUT_META}")
print(f"\n成交额 Top 10:")
top10 = df.nlargest(10, "成交额")[["code", "中文名称", "最新价", "涨跌幅", "成交额"]]
print(top10.to_string(index=False))
print(f"\n成交额分布: p25={df['成交额'].quantile(0.25)/1e6:.1f}M, p50={df['成交额'].median()/1e6:.1f}M, p75={df['成交额'].quantile(0.75)/1e6:.1f}M")
