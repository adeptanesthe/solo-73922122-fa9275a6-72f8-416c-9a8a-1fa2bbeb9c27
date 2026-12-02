# 均线回放对照（MA Replay）

离线网页工具：同一份行情数据上并排回放两套均线策略的逐日目标仓位，并定位首次仓位分歧。

- **16:30 决策回放**：每个交易日以该日 16:30 为时点做快照，当日收盘价与前 N 个交易日的收盘价，都取
  “截至该日 16:30 已发布的最后一版”。16:30 之后才发布的修订对当日决策不可见，次日起才可见。
- **最终修订价回放**：每个交易日取当日最后一次发布的版本，不看发布时刻。
- **持仓规则**：当日收盘价严格高于前 N 个交易日均价 → 持有，否则空仓。均价不含当日。
  起始空仓；当日缺价、回看窗口内有缺价、或前 N 个交易日不足时沿用上次仓位。
- 数据载入一次后，改均线天数 N 即可反复回放，无需重新导入。

## 数据格式

CSV，每条记录是某交易日某个发布时刻的一版整数收盘价：

```csv
date,published_at,close
2026-01-05,2026-01-05 16:05:00,100
2026-01-05,2026-01-05 19:40:00,104
```

- `date`：交易日（`YYYY-MM-DD`）。
- `published_at`：该版本的发布时刻（`YYYY-MM-DD HH:MM[:SS]`），与交易日同一时区，**不带时区偏移**。
- `close`：整数收盘价。
- 同一交易日可有多行，代表不同修订版本；发布时刻相同则后出现的行视为更晚版本。
- 表头大小写不敏感，可含额外列；分隔符支持逗号、分号、制表符；空行会跳过。
- 无任何可用版本的交易日即为缺价日（可以不写行）；缺价不补价，仓位沿用上次。

## 启动

```bash
docker compose up --build
```

打开 <http://localhost:8000>。可用 `APP_PORT=9000 docker compose up --build` 换端口。
健康检查：`GET /healthz`。

不使用容器时：

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.web:app --host 127.0.0.1 --port 8000
```

## 页面

| 路径 | 内容 |
| --- | --- |
| `/` | 导入合成 CSV 或载入内置样例 |
| `/session/{id}/replay?window=N` | 两套回放并排逐日对照：收盘价、采用版本发布时刻、均价、目标仓位；改 N 重新回放 |
| `/session/{id}/divergence?window=N` | 首次仓位分歧：两边各自采用的报价版本、回看窗口明细、各自缺价日期 |
| `/session/{id}/data.csv` | 导出已载入的记录 |

数据集只保存在进程内存中（最多 32 份，超出后淘汰最早载入的）；服务重启后需重新载入。

## 测试与试跑

```bash
pip install -r requirements-dev.txt
pytest -q
python3 scripts/run_scenarios.py
```

`scripts/run_scenarios.py` 用两个随附场景做端到端回放并断言手工核算的逐日仓位：

- `examples/late_quote.csv`（报价迟到）：D3 在 16:30 时点尚无任何版本（首个版本 17:30 才发布）。
  16:30 决策回放当日缺价、沿用空仓；最终价回放当日持有 → 该日为首个分歧。
- `examples/post_decision_revision.csv`（决策后改价）：D6 在 18:00 把收盘价由 106 下修到 96。
  16:30 决策回放仍按 106 持有；最终价回放按 96 转空仓 → 该日为首个分歧。

## 结构

```
app/core.py       解析、版本解析、回放、分歧定位（纯函数，无 Web 依赖）
app/store.py      内存数据集会话（载入一次，多次回放）
app/web.py        FastAPI 路由
app/templates/    Jinja2 页面
app/data/sample.csv  内置样例
examples/         试跑场景 CSV
scripts/          试跑脚本
tests/            单元与页面测试
```
