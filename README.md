# CommerceOps-Agent：电商全链路数仓治理、AI 自动化分析与 B 端策略平台

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/Warehouse-DuckDB%20%2B%20MySQL%208.0%20DDL-orange.svg)](https://duckdb.org/)
[![Tests](https://img.shields.io/badge/Pytest-82%20Passed-brightgreen.svg)](#测试与验收)

面向电商 B 端经营监控与增长策略场景，基于 **Olist 10 万级 9 表真实交易数据**与**合规多源外部爬虫**，打通 **外部采集 → 分层数仓与质量门禁（`ODS → DWD → ADS`）→ 业务语义知识层（`knowledge/`）与安全自纠错 Text-to-SQL → 确定性分析与商家策略 Skills（`skills/`）→ 28 题量化评测闭环（`evals/`）→ 4-Tab Streamlit 交互看板** 全链路。

---

## 核心实测亮点

| 模块 | 核心机制 | 实测结果 |
| :--- | :--- | :--- |
| **合规多源爬虫** | 三级 Failover 双口径汇率（实时 + 2016–2018 历史锚点）、双层 SHA-256 指纹增量去重、HTTP Keep-Alive 连接池复用 | 5 页采集耗时 `37.97s → 15.35s`（**-59.4%，提速 2.46×**），重跑 **0 重复** |
| **分层数仓与门禁** | 预聚合 1:1 `dwd_order_wide` 宽表、孤儿类目（`pc_gamer` 等）中文兜底、`is_fulfillment_time_valid` 脏单隔离 + MySQL 8.0 覆盖索引方案 | `3.48s` 重刷 155 万行，**8/8 门禁 PASS**，跨层 GMV 误差 **`0.000000%`**（根治原始联表 **`+28.23%`** 扇出虚增） |
| **语义层 Text-to-SQL** | 14 项指标口径字典 + 22 条黄金 SQL 检索 + 词法状态机只读守卫（`sql_guard`）+ 多轮报错自纠错 | 28 题评测业务结果准确率 `4.17% → 91.67%`（**+87.5 pp**），口径合规与红队注入拦截均 **100%**，平均延迟降 **3.4×**（`10.23ms`） |
| **异动归因与 B 端策略** | 确定性 LMDI 无残差量价拆解 + 2,970 家商家「履约 × 口碑 × 去运费价格力」五档分层与 15% 曝光重分配仿真 | 定位 `2017-12` 下滑主因（量贡献 `89.11%`，残差 `0.00 BRL`）及延迟单 **`1.94 分`**口碑剪刀差；15% 曝光重分配中性增收 **`+43.54 万 BRL`**、准时率 **`+1.18 pp`** |

---

## 交互式看板实拍预览

### 1. 经营大盘总览、双口径汇率与 Top 12 中文类目诊断
![经营大盘总览与类目诊断](docs/showcase/tab1_overview.png)

### 2. B 端商家五档健康度气泡图与 15% 曝光重分配收益仿真器
![B端商家分层气泡图与流量扶持仿真](docs/showcase/tab2_merchant_strategy.png)

### 3. 爬虫连接池性能优化（-59.6%）与 28 题 Text-to-SQL Eval 评测对比
![爬虫性能监控与Text-to-SQL评测对比](docs/showcase/tab4_crawler_eval.png)

---

## 系统架构

```mermaid
flowchart LR
    A["Olist 10万级9表真实数据"] --> C["ETL 清洗 / 双口径汇率对齐 / 质量门禁"]
    B["合规外部爬虫\n(HTTPX Keep-Alive + SHA-256去重)"] --> C
    C --> D["分层数仓 DuckDB + MySQL 8.0 DDL\nODS -> DWD -> ADS"]
    D --> E["业务语义知识层 knowledge/\n14 指标口径 + Schema + 22 黄金SQL"]
    E --> F["安全自纠错 Text-to-SQL\n+ 3 大确定性分析 Skills"]
    F --> G["4-Tab Streamlit 交互看板\n+ 经营周报 / 策略复盘 / SOP / 28题Eval"]
```

---

## 快速开始

```bash
# 1. 安装依赖（推荐使用 uv）
uv sync

# 2. 一键拉取 Olist 9 表真实数据并跑通全链路（含数仓、质量门禁、3 大 Skills 与 28 题评测）
uv run python scripts/run_all_pipeline.py

# （可选）连同实时合规汇率与公开商品行情爬虫一起执行
uv run python scripts/run_all_pipeline.py --with-crawler

# 3. 启动 4-Tab 交互式经营、策略与评测看板
uv run streamlit run src/app/dashboard.py
```

如需启用在线 LLM 模式（火山方舟 DeepSeek/豆包 或 阿里百炼 Qwen），复制 `.env.example` 为 `.env` 并配置对应密钥即可，未配置密钥时默认以确定性语义离线模式流畅运行。

---

## 目录结构

- `scripts/`：Olist 9 表并发拉取（防 Git LFS 指针校验）与一键端到端编排脚本
- `src/crawler/`：弹性 HTTP 客户端、多源容灾汇率爬虫与公开商品行情增量爬虫
- `src/warehouse/`：原始数据体检、`ODS→DWD→ADS` 建仓、8 项自动化质量门禁及 [MySQL 8.0 索引调优 SQL](src/warehouse/mysql_schema_and_tuning.sql)
- `src/knowledge/`：业务口径字典、表粒度 Schema 约束、22 条黄金 SQL 与双语 TF-IDF 检索器
- `src/agent/`：词法状态机只读 SQL 守卫、统一 LLM 适配层与多轮自纠错 Text-to-SQL 引擎
- `src/skills/`：LMDI 异动下钻、B 端商家五档分层扶持仿真、自动化经营周报与统一 Skill 注册表
- `src/app/dashboard.py`：Streamlit 4-Tab 交互看板（经营总览 / 商家策略仿真 / 安全问数台 / 质量与 Eval 监控）
- `evals/`：28 题（含 4 题安全红队对抗）Text-to-SQL A/B 评测基准与报告生成器
- `docs/`：数据体检、爬虫监控、数仓质量门禁、Text-to-SQL 评测、商家策略复盘、经营诊断周报与业务 SOP

## 测试与验收

```bash
uv run pytest -v
```
全工程覆盖 **82 项自动化单元测试与 Streamlit `AppTest` 端到端测试**（全部通过）。
