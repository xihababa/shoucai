# 收菜 · 尾盘 5 选 5 网页版

## 一、环境准备 (5 分钟)

### 1.1 安装 Python 3.9+
命令行跑 `python3 --version`,如果 < 3.9 去 [python.org](https://www.python.org/downloads/) 下载新版。

### 1.2 解压 4 个 zip 到同一目录
```bash
unzip shoucai_scanner_code.zip -d shoucai_scanner
unzip shoucai_cache_part1.zip -d shoucai_scanner
unzip shoucai_cache_part2.zip -d shoucai_scanner
unzip shoucai_cache_part3.zip -d shoucai_scanner
```

(Windows 右键全部解压到同一目录即可,会自动合并)

### 1.3 进入目录安装依赖
```bash
cd shoucai_scanner
pip3 install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

## 二、启动网页版

```bash
streamlit run app.py
```

浏览器自动打开 `http://localhost:8501`。

## 三、功能一览

### 🔴 实时监控
- 点「立即扫描一次」按钮,拉全市场快照 → 跑规则 → 展示命中清单 → 自动推飞书
- 勾选「自动 30s 刷新」进入循环模式,**建议尾盘 14:40 前打开**
- 页面右上角显示当前是否在尾盘窗口

### ⏪ 历史回放
- 任选一个历史日期(2021-01-04 ~ 2026-05-03),跑完 1284 支约 12-15 秒
- 勾选「推送飞书」则把回放结果也发到群里
- 结果可直接下载 CSV

### 📜 历史信号库
- 对接全量扫描的 216 条历史信号
- 支持按年份 / 代码 / 名称 / 命中状态筛选
- 展示总信号数、命中率、T+1 平均最高涨幅
- 筛选后可导出 CSV

### 📈 个股 K 线
- 输入代码,看该股近 N 天 K 线(红阳绿阴)
- 历史命中日自动标注 ⭐
- 下方列出所有历史命中日期

### ⚙️ 规则说明
- V2 + R4 v4 五条规则的完整描述
- 每条规则的阈值定义

## 四、命令行替代模式

不想开浏览器,也可以用之前的命令行:

```bash
# 实盘扫描 (每 30s 一轮, 14:40-14:55)
python3 realtime_scanner.py --mode live

# 历史回放
python3 realtime_scanner.py --mode replay --date 2024-10-09
```

## 五、飞书配置

已硬编码:
- Webhook: `https://open.larkoffice.com/open-apis/bot/v2/hook/cda84a53-...`
- 关键词: **收菜**

修改方式:环境变量覆盖
```bash
export FEISHU_WEBHOOK="你的新 URL"
export FEISHU_KEYWORD="新关键词"
streamlit run app.py
```

## 六、停止服务

终端按 `Ctrl + C`。网页自动关闭。

## 七、常见问题

### Q: streamlit 命令找不到
Mac/Linux: `pip3 install --user streamlit`,再用 `python3 -m streamlit run app.py`
Windows: 用 `python -m streamlit run app.py`

### Q: 实时扫描 AKShare 超时
- 国内网络正常 3-5 秒完成
- 备用方案:实时监控 tab 点「立即扫描」会显示进度条,网络慢时最多等 60 秒
- 如果常超时,考虑换数据源(新浪 `stock_zh_a_spot` / Tushare Pro / QMT)

### Q: 个股 K 线 Tab 报错
需要 `plotly`,`pip3 install plotly` 即可。

### Q: 回放报错找不到缓存
检查 3 个缓存 zip 都解压到了 `shoucai_scanner/` 下(而不是各自独立目录):
```
shoucai_scanner/
├── app.py
├── realtime_scanner.py
└── stock_scanner/
    └── cache/
        ├── daily_000001_*.parquet  (共 2568 个文件)
        └── ...
```

## 八、下一步

- [ ] 云端 7×24 部署(Docker + 阿里云 ECS)
- [ ] 命中信号落 SQLite + T+1 自动对账
- [ ] 规则阈值可视化调节(滑条 + 实时命中率对比)
- [ ] 多用户、账号系统

有问题飞书群 @ 钟振凯。
