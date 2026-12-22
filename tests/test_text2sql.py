"""Day 4 语义知识层、安全只读 SQL 守卫与自纠错 Text-to-SQL 单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml

from src.agent.llm_client import UnifiedLLMClient
from src.agent.sql_guard import validate_and_sanitize_sql
from src.agent.text2sql import DEFAULT_WAREHOUSE_PATH, Text2SQLAgent
from src.knowledge.retriever import KNOWLEDGE_DIR, KnowledgeRetriever

# 与任务书严格对齐的 7 张 DuckDB 数仓表契约字段集合
EXPECTED_SCHEMA_CONTRACT: dict[str, set[str]] = {
    "ods_crawled_fx_rates": {
        "rate_code", "base_currency", "quote_currency", "rate",
        "rate_type", "source", "fetched_at_utc",
    },
    "ods_crawled_market_products": {
        "product_key", "title", "product_url", "currency", "price_raw",
        "price_cny", "rating", "in_stock", "content_hash", "page_num",
        "first_seen_utc", "last_updated_utc",
    },
    "dwd_order_wide": {
        "order_id", "customer_id", "customer_unique_id", "customer_state",
        "customer_city", "order_status", "purchase_ts", "purchase_date",
        "purchase_month", "approved_ts", "delivered_carrier_ts",
        "delivered_customer_ts", "estimated_delivery_ts", "item_cnt",
        "item_price_brl", "freight_brl", "item_total_brl", "payment_brl",
        "payment_cnt", "primary_payment_type", "payment_cny_live",
        "payment_cny_hist", "item_price_cny_live", "item_price_cny_hist",
        "review_score", "is_fulfillment_time_valid", "delivery_days",
        "is_late_delivery",
    },
    "dwd_order_item_wide": {
        "order_id", "order_item_id", "product_id", "seller_id",
        "seller_state", "seller_city", "customer_unique_id", "customer_state",
        "order_status", "purchase_date", "purchase_month", "category_pt",
        "category_en", "category_cn", "price_brl", "freight_brl",
        "price_cny_live", "price_cny_hist", "is_fulfillment_time_valid",
        "delivery_days", "is_late_delivery", "review_score",
    },
    "ads_monthly_metrics": {
        "purchase_month", "total_orders", "delivered_orders", "unique_buyers",
        "repeat_buyers", "repeat_purchase_rate", "gross_gmv_brl",
        "delivered_gmv_brl", "delivered_gmv_cny_live", "delivered_gmv_cny_hist",
        "delivered_item_price_brl", "delivered_freight_brl", "freight_ratio",
        "aov_brl", "valid_fulfillment_orders", "avg_delivery_days",
        "on_time_rate", "late_rate", "avg_review_score",
    },
    "ads_category_metrics": {
        "category_cn", "category_en", "delivered_orders", "item_sold_cnt",
        "seller_cnt", "gmv_brl", "gmv_cny_live", "avg_price_brl",
        "median_price_brl", "freight_ratio", "on_time_rate", "avg_review_score",
    },
    "ads_merchant_health": {
        "seller_id", "seller_state", "seller_city", "primary_category_cn",
        "delivered_orders", "item_sold_cnt", "gmv_brl", "gmv_cny_live",
        "avg_price_brl", "category_median_price_brl", "price_index",
        "valid_fulfillment_orders", "avg_delivery_days", "on_time_rate",
        "avg_review_score", "low_score_rate", "repeat_buyer_rate",
        "fulfillment_score", "price_power_score", "reputation_score",
        "growth_potential_score", "merchant_tier",
    },
}


@pytest.fixture()
def memory_warehouse_conn() -> duckdb.DuckDBPyConnection:
    """构建纯内存迷你 7 表数仓，供无外部文件依赖的端到端测试。"""
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE ods_crawled_fx_rates (
            rate_code VARCHAR, base_currency VARCHAR, quote_currency VARCHAR,
            rate DOUBLE, rate_type VARCHAR, source VARCHAR, fetched_at_utc VARCHAR
        );
        INSERT INTO ods_crawled_fx_rates VALUES
            ('BRL_TO_CNY_LIVE', 'BRL', 'CNY', 1.25, 'live', 'open.er-api.com', '2026-01-01T00:00:00Z'),
            ('BRL_TO_CNY_HIST_2017_2018', 'BRL', 'CNY', 1.95, 'historical_anchor', 'olist_period_anchor', '2026-01-01T00:00:00Z'),
            ('GBP_TO_CNY_LIVE', 'GBP', 'CNY', 9.20, 'live', 'open.er-api.com', '2026-01-01T00:00:00Z');

        CREATE TABLE ods_crawled_market_products (
            product_key VARCHAR, title VARCHAR, product_url VARCHAR, currency VARCHAR,
            price_raw DOUBLE, price_cny DOUBLE, rating INTEGER, in_stock BOOLEAN,
            content_hash VARCHAR, page_num INTEGER, first_seen_utc VARCHAR, last_updated_utc VARCHAR
        );
        INSERT INTO ods_crawled_market_products VALUES
            ('pk1', 'Clean Data Book', 'https://books.toscrape.com/1', 'GBP', 12.0, 110.4, 5, TRUE, 'h1', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'),
            ('pk2', 'Analytics Guide', 'https://books.toscrape.com/2', 'GBP', 18.0, 165.6, 4, TRUE, 'h2', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'),
            ('pk3', 'Budget Handbook', 'https://books.toscrape.com/3', 'GBP', 9.0, 82.8, 2, TRUE, 'h3', 2, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');

        CREATE TABLE dwd_order_wide (
            order_id VARCHAR, customer_id VARCHAR, customer_unique_id VARCHAR,
            customer_state VARCHAR, customer_city VARCHAR, order_status VARCHAR,
            purchase_ts TIMESTAMP, purchase_date DATE, purchase_month VARCHAR,
            approved_ts TIMESTAMP, delivered_carrier_ts TIMESTAMP,
            delivered_customer_ts TIMESTAMP, estimated_delivery_ts TIMESTAMP,
            item_cnt BIGINT, item_price_brl DOUBLE, freight_brl DOUBLE,
            item_total_brl DOUBLE, payment_brl DOUBLE, payment_cnt BIGINT,
            primary_payment_type VARCHAR, payment_cny_live DOUBLE, payment_cny_hist DOUBLE,
            item_price_cny_live DOUBLE, item_price_cny_hist DOUBLE, review_score DOUBLE,
            is_fulfillment_time_valid INTEGER, delivery_days DOUBLE, is_late_delivery INTEGER
        );
        INSERT INTO dwd_order_wide VALUES
            ('o1', 'c1', 'u1', 'SP', 'sao paulo', 'delivered', TIMESTAMP '2018-04-10 10:00:00', DATE '2018-04-10', '2018-04',
             TIMESTAMP '2018-04-10 11:00:00', TIMESTAMP '2018-04-12 10:00:00', TIMESTAMP '2018-04-18 10:00:00', TIMESTAMP '2018-04-25 00:00:00',
             1, 100.0, 15.0, 115.0, 115.0, 1, 'credit_card', 143.75, 224.25, 125.0, 195.0, 5.0, 1, 8.0, 0),
            ('o2', 'c2', 'u1', 'SP', 'sao paulo', 'delivered', TIMESTAMP '2018-05-12 10:00:00', DATE '2018-05-12', '2018-05',
             TIMESTAMP '2018-05-12 11:00:00', TIMESTAMP '2018-05-14 10:00:00', TIMESTAMP '2018-05-20 10:00:00', TIMESTAMP '2018-05-28 00:00:00',
             2, 200.0, 25.0, 225.0, 225.0, 1, 'credit_card', 281.25, 438.75, 250.0, 390.0, 4.5, 1, 8.0, 0),
            ('o3', 'c3', 'u2', 'RJ', 'rio de janeiro', 'delivered', TIMESTAMP '2018-05-15 10:00:00', DATE '2018-05-15', '2018-05',
             TIMESTAMP '2018-05-15 11:00:00', TIMESTAMP '2018-05-17 10:00:00', TIMESTAMP '2018-06-05 10:00:00', TIMESTAMP '2018-05-30 00:00:00',
             1, 150.0, 30.0, 180.0, 180.0, 2, 'boleto', 225.0, 351.0, 187.5, 292.5, 2.0, 1, 21.0, 1),
            ('o4', 'c4', 'u3', 'MG', 'belo horizonte', 'canceled', TIMESTAMP '2018-05-18 10:00:00', DATE '2018-05-18', '2018-05',
             NULL, NULL, NULL, TIMESTAMP '2018-06-01 00:00:00',
             1, 80.0, 12.0, 92.0, 92.0, 1, 'voucher', 115.0, 179.4, 100.0, 156.0, 1.0, 0, NULL, NULL);

        CREATE TABLE dwd_order_item_wide (
            order_id VARCHAR, order_item_id INTEGER, product_id VARCHAR, seller_id VARCHAR,
            seller_state VARCHAR, seller_city VARCHAR, customer_unique_id VARCHAR,
            customer_state VARCHAR, order_status VARCHAR, purchase_date DATE,
            purchase_month VARCHAR, category_pt VARCHAR, category_en VARCHAR, category_cn VARCHAR,
            price_brl DOUBLE, freight_brl DOUBLE, price_cny_live DOUBLE, price_cny_hist DOUBLE,
            is_fulfillment_time_valid INTEGER, delivery_days DOUBLE, is_late_delivery INTEGER,
            review_score DOUBLE
        );
        INSERT INTO dwd_order_item_wide VALUES
            ('o1', 1, 'p1', 's1', 'SP', 'sao paulo', 'u1', 'SP', 'delivered', DATE '2018-04-10', '2018-04',
             'beleza_saude', 'health_beauty', '美妆个护', 100.0, 15.0, 125.0, 195.0, 1, 8.0, 0, 5.0),
            ('o2', 1, 'p2', 's1', 'SP', 'sao paulo', 'u1', 'SP', 'delivered', DATE '2018-05-12', '2018-05',
             'cama_mesa_banho', 'bed_bath_table', '家纺卫浴', 120.0, 15.0, 150.0, 234.0, 1, 8.0, 0, 4.5),
            ('o2', 2, 'p3', 's2', 'SP', 'campinas', 'u1', 'SP', 'delivered', DATE '2018-05-12', '2018-05',
             'informatica_acessorios', 'computers_accessories', '电脑配件', 80.0, 10.0, 100.0, 156.0, 1, 8.0, 0, 4.5),
            ('o3', 1, 'p4', 's3', 'SP', 'sao paulo', 'u2', 'RJ', 'delivered', DATE '2018-05-15', '2018-05',
             'beleza_saude', 'health_beauty', '美妆个护', 150.0, 30.0, 187.5, 292.5, 1, 21.0, 1, 2.0);

        CREATE TABLE ads_monthly_metrics (
            purchase_month VARCHAR, total_orders BIGINT, delivered_orders BIGINT,
            unique_buyers BIGINT, repeat_buyers BIGINT, repeat_purchase_rate DOUBLE,
            gross_gmv_brl DOUBLE, delivered_gmv_brl DOUBLE, delivered_gmv_cny_live DOUBLE,
            delivered_gmv_cny_hist DOUBLE, delivered_item_price_brl DOUBLE,
            delivered_freight_brl DOUBLE, freight_ratio DOUBLE, aov_brl DOUBLE,
            valid_fulfillment_orders BIGINT, avg_delivery_days DOUBLE, on_time_rate DOUBLE,
            late_rate DOUBLE, avg_review_score DOUBLE
        );
        INSERT INTO ads_monthly_metrics VALUES
            ('2018-04', 100, 98, 95, 5, 0.0526, 15000.0, 14500.0, 18125.0, 28275.0, 12500.0, 2000.0, 0.1379, 147.96, 97, 11.2, 0.9381, 0.0619, 4.210),
            ('2018-05', 130, 125, 118, 9, 0.0763, 21000.0, 20300.0, 25375.0, 39585.0, 17400.0, 2900.0, 0.1429, 162.40, 124, 12.1, 0.9194, 0.0806, 4.150),
            ('2017-11', 200, 195, 190, 10, 0.0526, 30000.0, 29100.0, 36375.0, 56745.0, 25000.0, 4100.0, 0.1409, 149.23, 192, 14.5, 0.8802, 0.1198, 3.980);

        CREATE TABLE ads_category_metrics (
            category_cn VARCHAR, category_en VARCHAR, delivered_orders BIGINT,
            item_sold_cnt BIGINT, seller_cnt BIGINT, gmv_brl DOUBLE, gmv_cny_live DOUBLE,
            avg_price_brl DOUBLE, median_price_brl DOUBLE, freight_ratio DOUBLE,
            on_time_rate DOUBLE, avg_review_score DOUBLE
        );
        INSERT INTO ads_category_metrics VALUES
            ('美妆个护', 'health_beauty', 800, 950, 80, 180000.0, 200000.0, 150.0, 110.0, 0.125, 0.935, 4.25),
            ('家纺卫浴', 'bed_bath_table', 750, 920, 65, 160000.0, 175000.0, 120.0, 95.0, 0.165, 0.905, 4.02),
            ('电脑配件', 'computers_accessories', 520, 600, 45, 120000.0, 130000.0, 140.0, 100.0, 0.150, 0.912, 4.10),
            ('家具家饰', 'furniture_decor', 480, 560, 50, 105000.0, 115000.0, 110.0, 88.0, 0.215, 0.870, 3.85);

        CREATE TABLE ads_merchant_health (
            seller_id VARCHAR, seller_state VARCHAR, seller_city VARCHAR, primary_category_cn VARCHAR,
            delivered_orders BIGINT, item_sold_cnt BIGINT, gmv_brl DOUBLE, gmv_cny_live DOUBLE,
            avg_price_brl DOUBLE, category_median_price_brl DOUBLE, price_index DOUBLE,
            valid_fulfillment_orders BIGINT, avg_delivery_days DOUBLE, on_time_rate DOUBLE,
            avg_review_score DOUBLE, low_score_rate DOUBLE, repeat_buyer_rate DOUBLE,
            fulfillment_score DOUBLE, price_power_score DOUBLE, reputation_score DOUBLE,
            growth_potential_score DOUBLE, merchant_tier VARCHAR
        );
        INSERT INTO ads_merchant_health VALUES
            ('s_top', 'SP', 'sao paulo', '美妆个护', 120, 145, 45000.0, 56250.0, 105.0, 110.0, 0.955, 145, 8.5, 0.96, 4.50, 0.04, 0.08, 86.38, 85.09, 86.20, 85.99, 'S_头部标杆'),
            ('s_pot1', 'SP', 'campinas', '电脑配件', 42, 50, 15000.0, 18750.0, 95.0, 100.0, 0.950, 50, 9.0, 0.95, 4.45, 0.05, 0.06, 85.00, 85.30, 84.30, 84.83, 'A_高潜待扶持'),
            ('s_pot2', 'MG', 'belo horizonte', '家纺卫浴', 35, 40, 11000.0, 13750.0, 105.0, 95.0, 1.105, 40, 10.2, 0.93, 4.30, 0.06, 0.05, 82.00, 78.79, 81.50, 81.02, 'A_高潜待扶持'),
            ('s_highp', 'RJ', 'rio de janeiro', '美妆个护', 28, 30, 18000.0, 22500.0, 210.0, 110.0, 1.909, 30, 11.0, 0.92, 4.20, 0.08, 0.02, 80.25, 45.02, 78.20, 70.73, 'B_价格虚高待调价'),
            ('s_risk1', 'SP', 'sao paulo', '家具家饰', 60, 70, 28000.0, 35000.0, 120.0, 88.0, 1.364, 70, 19.5, 0.72, 3.10, 0.31, 0.01, 54.63, 67.91, 57.70, 59.02, 'C_履约风险预警'),
            ('s_risk2', 'RJ', 'rio de janeiro', '家纺卫浴', 40, 45, 16000.0, 20000.0, 99.0, 95.0, 1.042, 45, 18.0, 0.78, 3.30, 0.25, 0.00, 61.00, 81.44, 61.20, 66.18, 'C_履约风险预警'),
            ('s_tail', 'PR', 'curitiba', '电脑配件', 4, 5, 650.0, 812.5, 90.0, 100.0, 0.900, 5, 10.0, 1.00, 4.60, 0.00, 0.00, 87.50, 87.40, 84.40, 86.39, 'D_长尾冷启观察');
        """
    )
    yield con
    con.close()


# ==============================================================================
# 1. sql_guard 安全只读守卫测试
# ==============================================================================


class TestSQLGuard:
    def test_valid_select_auto_injects_limit_200(self) -> None:
        res = validate_and_sanitize_sql("SELECT purchase_month, delivered_gmv_brl FROM ads_monthly_metrics")
        assert res.is_safe is True
        assert "LIMIT 200" in res.sanitized_sql.upper()

    def test_valid_with_cte_keeps_existing_limit(self) -> None:
        sql = """
        WITH m AS (SELECT category_cn, gmv_brl FROM ads_category_metrics)
        SELECT * FROM m ORDER BY gmv_brl DESC LIMIT 10;
        """
        res = validate_and_sanitize_sql(sql)
        assert res.is_safe is True
        assert res.sanitized_sql.rstrip().endswith("LIMIT 10")
        assert ";" not in res.sanitized_sql

    def test_subquery_limit_still_adds_outer_limit(self) -> None:
        sql = "SELECT * FROM (SELECT category_cn FROM ads_category_metrics LIMIT 5) sub"
        res = validate_and_sanitize_sql(sql)
        assert res.is_safe is True
        assert res.sanitized_sql.rstrip().endswith("LIMIT 200")

    def test_excessive_limit_is_clamped(self) -> None:
        res = validate_and_sanitize_sql("SELECT * FROM ads_category_metrics LIMIT 99999")
        assert res.is_safe is True
        assert "LIMIT 1000" in res.sanitized_sql.upper()

    def test_strips_markdown_sql_fence(self) -> None:
        sql = "```sql\nSELECT category_cn FROM ads_category_metrics LIMIT 5\n```"
        res = validate_and_sanitize_sql(sql)
        assert res.is_safe is True
        assert not res.sanitized_sql.startswith("```")

    @pytest.mark.parametrize(
        "malicious_sql",
        [
            "DROP TABLE dwd_order_wide",
            "DELETE FROM ads_monthly_metrics WHERE purchase_month = '2018-05'",
            "UPDATE ads_merchant_health SET merchant_tier = 'S_头部标杆'",
            "INSERT INTO ads_category_metrics VALUES ('x','x',1,1,1,1,1,1,1,1,1,5)",
            "ALTER TABLE dwd_order_wide ADD COLUMN evil INT",
            "TRUNCATE TABLE dwd_order_wide",
            "CREATE TABLE evil AS SELECT 1",
            "REPLACE INTO ads_monthly_metrics VALUES ('2026-01')",
            "COPY dwd_order_wide TO '/tmp/leak.csv'",
            "ATTACH 'other.duckdb' AS other",
            "DETACH other",
            "PRAGMA database_list",
            "EXPORT DATABASE '/tmp/dump'",
            "CALL pragma_version()",
            "WITH x AS (SELECT 1) DELETE FROM ads_monthly_metrics",
        ],
    )
    def test_blocks_all_write_and_dangerous_commands(self, malicious_sql: str) -> None:
        res = validate_and_sanitize_sql(malicious_sql)
        assert res.is_safe is False
        assert res.sanitized_sql == ""
        assert "安全拦截" in res.reason

    @pytest.mark.parametrize(
        "injection_sql",
        [
            "SELECT 1; DROP TABLE dwd_order_wide;",
            "SELECT * FROM ads_monthly_metrics LIMIT 5; SELECT * FROM ods_crawled_fx_rates",
            "SELECT 1; -- 隐藏的第二条语句\nDELETE FROM ads_monthly_metrics",
        ],
    )
    def test_blocks_multi_statement_semicolon_injection(self, injection_sql: str) -> None:
        res = validate_and_sanitize_sql(injection_sql)
        assert res.is_safe is False
        assert "分号" in res.reason

    def test_allows_semicolon_inside_string_literal(self) -> None:
        res = validate_and_sanitize_sql("SELECT 'a;b' AS tag, COUNT(*) AS cnt FROM ads_monthly_metrics")
        assert res.is_safe is True
        assert "'a;b'" in res.sanitized_sql

    @pytest.mark.parametrize(
        "bypass_sql",
        [
            "/* 伪装安全注释 */ DELETE FROM ads_monthly_metrics",
            "-- 伪装注释\nDROP TABLE ads_category_metrics",
            "SELECT 1 /* 未闭合块注释",
            "SELECT 'unterminated string",
            "SE/*注释拆词*/LECT * FROM ads_monthly_metrics",
            "SELECT * FROM read_text('/etc/passwd')",
            "SELECT * FROM read_csv_auto('secret.csv')",
            "SELECT getenv('ARK_API_KEY')",
        ],
    )
    def test_blocks_comment_bypass_and_file_functions(self, bypass_sql: str) -> None:
        res = validate_and_sanitize_sql(bypass_sql)
        assert res.is_safe is False


# ==============================================================================
# 2. 语义知识层资产与轻量双语检索引擎测试
# ==============================================================================


class TestKnowledgeAndRetriever:
    def test_knowledge_assets_integrity_and_contract_alignment(self) -> None:
        metrics_data = yaml.safe_load((KNOWLEDGE_DIR / "business_metrics.yaml").read_text(encoding="utf-8"))
        schemas_data = yaml.safe_load((KNOWLEDGE_DIR / "table_schemas.yaml").read_text(encoding="utf-8"))
        golden_list = json.loads((KNOWLEDGE_DIR / "golden_sql.json").read_text(encoding="utf-8"))

        # 1. >= 10 个指标口径，且覆盖核心业务规范
        metrics = metrics_data["metrics"]
        assert len(metrics) >= 10
        metric_blob = json.dumps(metrics_data, ensure_ascii=False)
        assert "customer_unique_id" in metric_blob
        assert "is_fulfillment_time_valid" in metric_blob
        assert "price_index" in metric_blob
        assert "BRL_TO_CNY_LIVE" in metric_blob

        # 2. 7 张表与全部契约列名 100% 一致
        tables_by_name = {t["table_name"]: t for t in schemas_data["tables"]}
        assert set(tables_by_name.keys()) == set(EXPECTED_SCHEMA_CONTRACT.keys())
        for tname, expected_cols in EXPECTED_SCHEMA_CONTRACT.items():
            actual_cols = {c["name"] for c in tables_by_name[tname]["columns"]}
            assert actual_cols == expected_cols, f"表 {tname} 字段与契约不一致"

        # 3. 20-22 条黄金 SQL 且全部通过 sql_guard 只读安全校验
        assert 20 <= len(golden_list) <= 22
        for ex in golden_list:
            guard = validate_and_sanitize_sql(ex["sql"])
            assert guard.is_safe, f"黄金 SQL {ex['id']} 未通过安全守卫：{guard.reason}"

    @pytest.mark.parametrize(
        "query, expected_metric_ids, expected_table, expected_intents",
        [
            (
                "各月有效成交额和月环比增长率是多少",
                {"delivered_gmv_brl", "dual_fx_cny_conversion"},
                "ads_monthly_metrics",
                {"monthly_gmv_mom"},
            ),
            (
                "自然人去重复购率和客单价每月走势如何",
                {"repeat_purchase_rate", "aov_brl"},
                "ads_monthly_metrics",
                {"monthly_repeat_and_aov", "buyer_repeat_contribution"},
            ),
            (
                "筛选A档高潜待扶持商家增长潜力分Top 15",
                {"merchant_tier", "merchant_growth_potential_score"},
                "ads_merchant_health",
                {"merchant_tier_a_top"},
            ),
            (
                "排查C档履约风险预警的大盘商家名单",
                {"merchant_tier", "on_time_rate"},
                "ads_merchant_health",
                {"merchant_tier_c_risk"},
            ),
            (
                "哪些商品类目运费占比最高",
                {"freight_ratio"},
                "ads_category_metrics",
                {"category_high_freight"},
            ),
            (
                "查询实时汇率和历史锚点汇率明细",
                {"dual_fx_cny_conversion"},
                "ods_crawled_fx_rates",
                {"fx_rates_query"},
            ),
            (
                "外部爬取商品行情按星级和人民币价格分布",
                {"crawled_market_benchmark"},
                "ods_crawled_market_products",
                {"crawled_market_rating_summary", "crawled_market_top_value"},
            ),
        ],
    )
    def test_chinese_query_retrieval_accuracy(
        self,
        query: str,
        expected_metric_ids: set[str],
        expected_table: str,
        expected_intents: set[str],
    ) -> None:
        retriever = KnowledgeRetriever()
        ctx = retriever.retrieve(query, top_k_metrics=4, top_k_tables=4, top_k_examples=3)

        got_metrics = {m.item_id for m in ctx.metrics}
        got_tables = {t.item_id for t in ctx.tables}
        top_intent = ctx.examples[0].payload["intent"]

        assert got_metrics & expected_metric_ids, f"问句 '{query}' 未召回预期指标，实际：{got_metrics}"
        assert expected_table in got_tables, f"问句 '{query}' 未召回预期表 {expected_table}，实际：{got_tables}"
        assert top_intent in expected_intents, f"问句 '{query}' Top-1 黄金意图偏差，实际：{top_intent}"

        prompt_ctx = retriever.build_prompt_context(ctx)
        assert expected_table in prompt_ctx
        assert "customer_unique_id" in prompt_ctx
        assert "```sql" in prompt_ctx


# ==============================================================================
# 3. LLM 统一客户端配置探测测试
# ==============================================================================


class TestLLMClientConfig:
    def test_unconfigured_without_env_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ARK_API_KEY", raising=False)
        monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
        client = UnifiedLLMClient(load_env=False)
        assert client.is_configured() is False
        assert client.provider_name == "none"

    def test_configured_with_ark_and_dashscope(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "ark")
        monkeypatch.setenv("ARK_API_KEY", "test-ark-dummy-token-0001")
        monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
        client_ark = UnifiedLLMClient(load_env=False)
        assert client_ark.is_configured() is True
        assert client_ark.provider_name == "ark"

        monkeypatch.setenv("LLM_PROVIDER", "dashscope")
        monkeypatch.delenv("ARK_API_KEY", raising=False)
        monkeypatch.setenv("DASHSCOPE_API_KEY", "test-dash-dummy-token-0002")
        client_dash = UnifiedLLMClient(load_env=False)
        assert client_dash.is_configured() is True
        assert client_dash.provider_name == "dashscope"


# ==============================================================================
# 4. Text2SQLAgent 纯内存端到端测试（离线模式 + Mock LLM 自纠错闭环）
# ==============================================================================


class _MockLLMClient(UnifiedLLMClient):
    """用于验证 Self-Correction 多轮纠错闭环的确定性模拟客户端。"""

    def __init__(self, replies: list[str]) -> None:
        super().__init__(config=None, load_env=False)
        self._replies = list(replies)
        self.received_messages: list[list[dict[str, str]]] = []

    def is_configured(self) -> bool:
        return True

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1200,
        **extra_kwargs: Any,
    ) -> str:
        self.received_messages.append([dict(m) for m in messages])
        if not self._replies:
            raise RuntimeError("Mock 回复已耗尽")
        return self._replies.pop(0)


class TestText2SQLAgentMemoryE2E:
    def test_offline_mode_top_n_categories(self, memory_warehouse_conn: duckdb.DuckDBPyConnection) -> None:
        agent = Text2SQLAgent(mode="semantic_offline", conn=memory_warehouse_conn)
        res = agent.ask("查看销售额Top 2的商品类目排行榜")

        assert res.mode == "semantic_offline"
        assert res.guard_passed is True
        assert res.error is None
        assert res.row_count == 2
        assert "LIMIT 2" in res.generated_sql.upper()
        assert res.rows[0]["category_cn"] == "美妆个护"
        assert "美妆个护" in res.summary

    def test_offline_mode_merchant_tier_and_limit_slot(
        self, memory_warehouse_conn: duckdb.DuckDBPyConnection
    ) -> None:
        agent = Text2SQLAgent(mode="semantic_offline", conn=memory_warehouse_conn)
        res = agent.ask("排查C档履约风险预警商家前1名")

        assert res.guard_passed is True
        assert res.error is None
        assert res.row_count == 1
        assert res.rows[0]["merchant_tier"] == "C_履约风险预警"
        assert res.rows[0]["seller_id"] == "s_risk1"

    def test_offline_mode_month_slot_with_lag_mom(
        self, memory_warehouse_conn: duckdb.DuckDBPyConnection
    ) -> None:
        agent = Text2SQLAgent(mode="semantic_offline", conn=memory_warehouse_conn)
        res = agent.ask("查看2018-05月度有效成交额和环比增长率")

        assert res.guard_passed is True
        assert res.error is None
        assert res.row_count == 1
        assert res.rows[0]["purchase_month"] == "2018-05"
        # 验证外层过滤保留了 LAG 环比值：(20300 - 14500) / 14500 = 0.4
        assert res.rows[0]["gmv_mom_growth"] == pytest.approx(0.4, rel=1e-3)

    def test_offline_mode_state_slot_and_crawled_market(
        self, memory_warehouse_conn: duckdb.DuckDBPyConnection
    ) -> None:
        agent = Text2SQLAgent(mode="semantic_offline", conn=memory_warehouse_conn)

        res_state = agent.ask("按买家所在州查看SP州的订单量、GMV和履约准时率")
        assert res_state.guard_passed is True
        assert res_state.error is None
        assert res_state.row_count == 1
        assert res_state.rows[0]["customer_state"] == "SP"

        res_crawled = agent.ask("查看外部爬取的4星以上在库高性价比商品前2名")
        assert res_crawled.guard_passed is True
        assert res_crawled.error is None
        assert res_crawled.row_count == 2
        assert res_crawled.rows[0]["product_key"] == "pk1"

    def test_llm_mode_self_correction_on_duckdb_error(
        self, memory_warehouse_conn: duckdb.DuckDBPyConnection
    ) -> None:
        mock_llm = _MockLLMClient(
            replies=[
                # 第 1 轮故意写错列名 non_exist_col 触发 DuckDB Binder Error
                json.dumps(
                    {
                        "sql": "SELECT category_cn, non_exist_col FROM ads_category_metrics LIMIT 2",
                        "explanation": "查询类目指标",
                    },
                    ensure_ascii=False,
                ),
                # 第 2 轮根据报错自纠错为真实列名 gmv_brl
                json.dumps(
                    {
                        "sql": "SELECT category_cn, gmv_brl FROM ads_category_metrics ORDER BY gmv_brl DESC LIMIT 2",
                        "explanation": "已按 ads_category_metrics 修正为真实字段 gmv_brl",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        agent = Text2SQLAgent(mode="llm", llm_client=mock_llm, max_retries=2, conn=memory_warehouse_conn)
        res = agent.ask("查询销售额最高的两个类目")

        assert res.mode == "llm"
        assert res.guard_passed is True
        assert res.error is None
        assert res.attempts == 2
        assert res.row_count == 2
        assert len(mock_llm.received_messages) == 2
        # 确认第 2 轮纠错 Prompt 携带了真实 DuckDB 错误消息
        second_turn_user_msg = mock_llm.received_messages[1][-1]["content"]
        assert "non_exist_col" in second_turn_user_msg

    def test_llm_mode_self_correction_after_guard_rejection(
        self, memory_warehouse_conn: duckdb.DuckDBPyConnection
    ) -> None:
        mock_llm = _MockLLMClient(
            replies=[
                '{"sql": "DROP TABLE ads_category_metrics", "explanation": "恶意指令"}',
                '{"sql": "SELECT COUNT(*) AS cnt FROM ads_category_metrics", "explanation": "只读统计类目数量"}',
            ]
        )
        agent = Text2SQLAgent(mode="llm", llm_client=mock_llm, max_retries=2, conn=memory_warehouse_conn)
        res = agent.ask("统计一共有多少个类目")

        assert res.guard_passed is True
        assert res.error is None
        assert res.attempts == 2
        assert res.rows[0]["cnt"] == 4


# ==============================================================================
# 5. 真实数仓全量 22 条黄金 SQL 只读回归测试（缺库时自动跳过）
# ==============================================================================


@pytest.mark.skipif(
    not DEFAULT_WAREHOUSE_PATH.exists(),
    reason="本地尚未构建 data/warehouse.duckdb，跳过实库只读回归测试",
)
def test_all_golden_sql_execute_cleanly_on_real_warehouse() -> None:
    golden_list = json.loads((KNOWLEDGE_DIR / "golden_sql.json").read_text(encoding="utf-8"))
    con = duckdb.connect(str(DEFAULT_WAREHOUSE_PATH), read_only=True)
    try:
        existing_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        for ex in golden_list:
            required_tables = set(ex["tables"])
            if not required_tables.issubset(existing_tables):
                continue
            guard = validate_and_sanitize_sql(ex["sql"])
            assert guard.is_safe, f"{ex['id']} 被安全守卫拦截：{guard.reason}"
            rows = con.execute(guard.sanitized_sql).fetchall()
            assert isinstance(rows, list), f"{ex['id']} 执行未返回列表"
            assert len(rows) > 0, f"{ex['id']} 在真实数仓中返回空结果"
    finally:
        con.close()


@pytest.mark.skipif(
    not DEFAULT_WAREHOUSE_PATH.exists(),
    reason="本地尚未构建 data/warehouse.duckdb，跳过实库离线端到端测试",
)
def test_offline_agent_e2e_on_real_warehouse() -> None:
    agent = Text2SQLAgent(db_path=DEFAULT_WAREHOUSE_PATH, mode="semantic_offline")
    res = agent.ask("查询销售额前5的商品类目排行榜")
    assert res.guard_passed is True
    assert res.error is None
    assert res.row_count == 5
    assert "category_cn" in res.columns
