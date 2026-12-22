"""Day 3：分层数仓一键构建脚本（ODS -> DWD -> ADS），基于真实 Olist 9 表与 Day 2 爬虫汇率表。

运行方式：
    uv run python -m src.warehouse.build_warehouse

架构设计（严格遵循大厂数仓分层与防扇出原则）：
    1. ODS 层：原样落库 9 张 Olist 原始表 + 复用 Day 2 爬虫写入的 `ods_crawled_fx_rates` / `ods_crawled_market_products`
    2. DWD 层：
       - `dwd_order_wide`：严格 1 行 1 单（先按 order_id 预聚合 items/payments/reviews 再 LEFT JOIN，彻底根治 +28.23% 扇出 Bug），
         同时关联双口径汇率（实时 BRL->CNY 与 2016-2018 历史锚点）、保留 `customer_unique_id`、打上 `is_fulfillment_time_valid` 质量标旗
       - `dwd_order_item_wide`：订单-商品粒度宽表，补齐翻译表缺失的孤儿类目（pc_gamer / 便携厨电）并映射为中文标准类目
    3. ADS 层：
       - `ads_monthly_metrics`：月度经营汇总宽表（含自然人去重复购率、运费占比、有效履约准时率）
       - `ads_category_metrics`：类目经营汇总宽表（含同类目中位数价格供商家价格力评估）
       - `ads_merchant_health`：B 端商家健康度与增长潜力四象限分层表（履约 × 价格力 × 口碑三维打分）
"""

from __future__ import annotations

import time
from pathlib import Path

import duckdb
from rich.console import Console
from rich.table import Table

from src.warehouse.data_audit import OLIST_TABLES, RAW_OLIST_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WAREHOUSE_DB_PATH = PROJECT_ROOT / "data" / "warehouse.duckdb"

# 常见高频英文类目 -> 业务可读中文标准类目映射（含 Day 1 体检发现的 2 个翻译维表孤儿类目补丁！）
CATEGORY_EN_TO_CN: dict[str, str] = {
    "bed_bath_table": "家纺卫浴",
    "health_beauty": "美妆个护",
    "sports_leisure": "运动户外",
    "furniture_decor": "家具家饰",
    "computers_accessories": "电脑配件",
    "housewares": "居家日用",
    "watches_gifts": "钟表礼品",
    "telephony": "手机通讯",
    "garden_tools": "园艺工具",
    "auto": "汽车用品",
    "toys": "玩具潮玩",
    "cool_stuff": "创意精选",
    "perfumery": "香水香氛",
    "baby": "母婴用品",
    "electronics": "消费电子",
    "stationery": "文具办公",
    "fashion_bags_accessories": "箱包配饰",
    "pet_shop": "宠物用品",
    "office_furniture": "办公家具",
    "consoles_games": "游戏主机",
    "luggage_accessories": "旅行箱包",
    "construction_tools_construction": "建材五金",
    "home_appliances": "家用电器",
    "musical_instruments": "乐器设备",
    "small_appliances": "厨房小电",
    "home_construction": "家装建材",
    "books_general_interest": "综合图书",
    "food": "食品生鲜",
    "furniture_living_room": "客厅家具",
    "home_confort": "家居舒适",
    "audio": "影音设备",
    "drinks": "酒水饮品",
    "market_place": "综合百货",
    "air_conditioning": "空调制冷",
    "books_technical": "专业图书",
    "kitchen_dining_laundry_garden_furniture": "餐厨卫浴家具",
    "fashion_shoes": "鞋靴服饰",
    "industry_commerce_and_business": "工业商用",
    "fixed_telephony": "固话设备",
    "agro_industry_and_commerce": "农资商贸",
    "art": "艺术藏品",
    "computers": "电脑整机",
    "home_appliances_2": "大家电",
    "signaling_and_security": "安防监控",
    "costruction_tools_garden": "园艺五金",
    "fashion_male_clothing": "男装服饰",
    "fashion_underwear_beach": "内衣泳装",
    "fashion_female_clothing": "女装服饰",
    "christmas_supplies": "节日用品",
    "food_drink": "食品饮料",
    "tablets_printing_image": "平板打印",
    "cine_photo": "摄影摄像",
    "dvds_blu_ray": "音像光盘",
    "books_imported": "进口图书",
    "fashio_female_clothing": "女装服饰",
    "party_supplies": "派对用品",
    "furniture_bedroom": "卧室家具",
    "furniture_mattress_and_upholstery": "床垫软装",
    "small_appliances_home_oven_and_coffee": "咖啡烘焙小电",
    "home_comfort_2": "家居舒适",
    "music": "音乐制品",
    "flowers": "鲜花绿植",
    "diapers_and_hygiene": "母婴护理",
    "arts_and_craftmanship": "手工艺品",
    "la_cuisine": "精致厨具",
    "cds_dvds_musicals": "音乐碟片",
    "fashion_childrens_clothes": "童装服饰",
    "fashion_sport": "运动服饰",
    "security_and_services": "安防服务",
    "pc_gamer": "游戏电脑",
    "portable_kitchen_food_processors": "便携厨电",
    "uncategorized": "未分类",
}

# Day 1 实测发现的 2 个翻译维表孤儿葡语类目补丁
ORPHAN_PT_TO_EN: dict[str, str] = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "portable_kitchen_food_processors",
}


def load_ods_layer(con: duckdb.DuckDBPyConnection, raw_dir: Path = RAW_OLIST_DIR) -> dict[str, int]:
    """第 1 步：将 9 张 Olist 原始 CSV 实体化入 ODS 层，并初始化类目维表补丁。"""
    counts: dict[str, int] = {}
    for tbl in OLIST_TABLES:
        csv_path = raw_dir / tbl["file"]
        if not csv_path.exists():
            raise FileNotFoundError(f"缺少原始文件：{csv_path}，请先执行 download_olist.py")
        escaped = str(csv_path).replace("\\", "/")
        ods_name = f"ods_{tbl['name']}"
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {ods_name} AS
            SELECT * FROM read_csv_auto('{escaped}', header=true)
            """
        )
        counts[ods_name] = con.execute(f"SELECT COUNT(*) FROM {ods_name}").fetchone()[0]

    # 构建标准类目维表 dim_category_mapping（合并官方翻译表 + 孤儿类目补丁 + 中文标准映射）
    con.execute(
        """
        CREATE OR REPLACE TABLE dim_category_en_cn (
            category_en VARCHAR PRIMARY KEY,
            category_cn VARCHAR NOT NULL
        );
        """
    )
    con.executemany(
        "INSERT INTO dim_category_en_cn VALUES (?, ?)",
        list(CATEGORY_EN_TO_CN.items()),
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE dim_category_orphan_patch (
            category_pt VARCHAR PRIMARY KEY,
            category_en VARCHAR NOT NULL
        );
        """
    )
    con.executemany(
        "INSERT INTO dim_category_orphan_patch VALUES (?, ?)",
        list(ORPHAN_PT_TO_EN.items()),
    )

    # 若尚未运行 Day 2 爬虫，则注入安全兜底汇率，确保数仓可独立重跑
    tables_existing = {
        r[0] for r in con.execute("SHOW TABLES").fetchall()
    }
    if "ods_crawled_fx_rates" not in tables_existing:
        con.execute(
            """
            CREATE TABLE ods_crawled_fx_rates (
                rate_code VARCHAR PRIMARY KEY,
                base_currency VARCHAR,
                quote_currency VARCHAR,
                rate DOUBLE,
                rate_type VARCHAR,
                source VARCHAR,
                fetched_at_utc VARCHAR
            );
            INSERT INTO ods_crawled_fx_rates VALUES
                ('BRL_TO_CNY_LIVE', 'BRL', 'CNY', 1.1841, 'live', 'default_fallback', '1970-01-01T00:00:00Z'),
                ('BRL_TO_CNY_HIST_2017_2018', 'BRL', 'CNY', 1.95, 'historical_anchor', 'olist_period_anchor', '1970-01-01T00:00:00Z');
            """
        )
    return counts


def build_dwd_layer(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """第 2 步：构建 DWD 清洗宽表层（防扇出预聚合、双口径汇率换算、质量标旗隔离、类目兜底）。"""
    # 2.1 dwd_order_wide：严格 1 行 1 单，先聚合明细/支付/评价再 LEFT JOIN
    con.execute(
        """
        CREATE OR REPLACE TABLE dwd_order_wide AS
        WITH fx AS (
            SELECT
                MAX(CASE WHEN rate_code = 'BRL_TO_CNY_LIVE' THEN rate END) AS brl_to_cny_live,
                MAX(CASE WHEN rate_code = 'BRL_TO_CNY_HIST_2017_2018' THEN rate END) AS brl_to_cny_hist
            FROM ods_crawled_fx_rates
        ),
        item_agg AS (
            SELECT
                order_id,
                COUNT(*) AS item_cnt,
                ROUND(SUM(price), 2) AS item_price_brl,
                ROUND(SUM(freight_value), 2) AS freight_brl,
                ROUND(SUM(price + freight_value), 2) AS item_total_brl
            FROM ods_order_items
            GROUP BY order_id
        ),
        pay_agg AS (
            SELECT
                order_id,
                ROUND(SUM(payment_value), 2) AS payment_brl,
                COUNT(*) AS payment_cnt,
                ARG_MAX(payment_type, payment_value) AS primary_payment_type
            FROM ods_order_payments
            GROUP BY order_id
        ),
        -- 评价表存在 1 单多评及 review_id 跨单重复，按 order_id 聚合去重
        review_agg AS (
            SELECT
                order_id,
                ROUND(AVG(review_score), 2) AS review_score
            FROM ods_order_reviews
            GROUP BY order_id
        )
        SELECT
            o.order_id,
            o.customer_id,
            c.customer_unique_id,
            c.customer_state,
            c.customer_city,
            o.order_status,
            o.order_purchase_timestamp AS purchase_ts,
            CAST(o.order_purchase_timestamp AS DATE) AS purchase_date,
            STRFTIME(o.order_purchase_timestamp, '%Y-%m') AS purchase_month,
            o.order_approved_at AS approved_ts,
            o.order_delivered_carrier_date AS delivered_carrier_ts,
            o.order_delivered_customer_date AS delivered_customer_ts,
            o.order_estimated_delivery_date AS estimated_delivery_ts,
            COALESCE(i.item_cnt, 0) AS item_cnt,
            COALESCE(i.item_price_brl, 0.0) AS item_price_brl,
            COALESCE(i.freight_brl, 0.0) AS freight_brl,
            COALESCE(i.item_total_brl, 0.0) AS item_total_brl,
            COALESCE(p.payment_brl, 0.0) AS payment_brl,
            COALESCE(p.payment_cnt, 0) AS payment_cnt,
            COALESCE(p.primary_payment_type, 'unknown') AS primary_payment_type,
            ROUND(COALESCE(p.payment_brl, 0.0) * COALESCE(fx.brl_to_cny_live, 1.1841), 2) AS payment_cny_live,
            ROUND(COALESCE(p.payment_brl, 0.0) * COALESCE(fx.brl_to_cny_hist, 1.95), 2) AS payment_cny_hist,
            ROUND(COALESCE(i.item_price_brl, 0.0) * COALESCE(fx.brl_to_cny_live, 1.1841), 2) AS item_price_cny_live,
            ROUND(COALESCE(i.item_price_brl, 0.0) * COALESCE(fx.brl_to_cny_hist, 1.95), 2) AS item_price_cny_hist,
            r.review_score,
            -- 履约时间质量标旗：已送达 + 签收不空 + 无时间倒挂（保留金额但隔离时效脏数据）
            CASE
                WHEN o.order_status = 'delivered'
                 AND o.order_delivered_customer_date IS NOT NULL
                 AND o.order_delivered_carrier_date IS NOT NULL
                 AND o.order_delivered_carrier_date >= o.order_purchase_timestamp
                 AND o.order_delivered_customer_date >= o.order_delivered_carrier_date
                THEN 1 ELSE 0
            END AS is_fulfillment_time_valid,
            CASE
                WHEN o.order_status = 'delivered'
                 AND o.order_delivered_customer_date IS NOT NULL
                 AND o.order_delivered_carrier_date IS NOT NULL
                 AND o.order_delivered_carrier_date >= o.order_purchase_timestamp
                 AND o.order_delivered_customer_date >= o.order_delivered_carrier_date
                THEN ROUND(date_diff('hour', o.order_purchase_timestamp, o.order_delivered_customer_date) / 24.0, 2)
                ELSE NULL
            END AS delivery_days,
            CASE
                WHEN o.order_status = 'delivered'
                 AND o.order_delivered_customer_date IS NOT NULL
                 AND o.order_delivered_carrier_date IS NOT NULL
                 AND o.order_delivered_carrier_date >= o.order_purchase_timestamp
                 AND o.order_delivered_customer_date >= o.order_delivered_carrier_date
                THEN CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 1 ELSE 0 END
                ELSE NULL
            END AS is_late_delivery
        FROM ods_orders o
        LEFT JOIN ods_customers c ON o.customer_id = c.customer_id
        LEFT JOIN item_agg i ON o.order_id = i.order_id
        LEFT JOIN pay_agg p ON o.order_id = p.order_id
        LEFT JOIN review_agg r ON o.order_id = r.order_id
        CROSS JOIN fx;
        """
    )

    # 2.2 dwd_order_item_wide：订单-商品粒度宽表，含完整类目中文化与孤儿类目补丁
    con.execute(
        """
        CREATE OR REPLACE TABLE dwd_order_item_wide AS
        WITH fx AS (
            SELECT
                MAX(CASE WHEN rate_code = 'BRL_TO_CNY_LIVE' THEN rate END) AS brl_to_cny_live,
                MAX(CASE WHEN rate_code = 'BRL_TO_CNY_HIST_2017_2018' THEN rate END) AS brl_to_cny_hist
            FROM ods_crawled_fx_rates
        ),
        prod_clean AS (
            SELECT
                p.product_id,
                COALESCE(NULLIF(TRIM(p.product_category_name), ''), 'uncategorized') AS category_pt,
                COALESCE(
                    t.product_category_name_english,
                    op.category_en,
                    CASE WHEN NULLIF(TRIM(p.product_category_name), '') IS NULL THEN 'uncategorized' ELSE p.product_category_name END
                ) AS category_en
            FROM ods_products p
            LEFT JOIN ods_category_translation t
                ON p.product_category_name = t.product_category_name
            LEFT JOIN dim_category_orphan_patch op
                ON p.product_category_name = op.category_pt
        )
        SELECT
            oi.order_id,
            oi.order_item_id,
            oi.product_id,
            oi.seller_id,
            s.seller_state,
            s.seller_city,
            ow.customer_unique_id,
            ow.customer_state,
            ow.order_status,
            ow.purchase_date,
            ow.purchase_month,
            COALESCE(pc.category_pt, 'uncategorized') AS category_pt,
            COALESCE(pc.category_en, 'uncategorized') AS category_en,
            COALESCE(cn.category_cn, pc.category_en, '未分类') AS category_cn,
            ROUND(oi.price, 2) AS price_brl,
            ROUND(oi.freight_value, 2) AS freight_brl,
            ROUND(oi.price * COALESCE(fx.brl_to_cny_live, 1.1841), 2) AS price_cny_live,
            ROUND(oi.price * COALESCE(fx.brl_to_cny_hist, 1.95), 2) AS price_cny_hist,
            ow.is_fulfillment_time_valid,
            ow.delivery_days,
            ow.is_late_delivery,
            ow.review_score
        FROM ods_order_items oi
        INNER JOIN dwd_order_wide ow ON oi.order_id = ow.order_id
        LEFT JOIN ods_sellers s ON oi.seller_id = s.seller_id
        LEFT JOIN prod_clean pc ON oi.product_id = pc.product_id
        LEFT JOIN dim_category_en_cn cn ON pc.category_en = cn.category_en
        CROSS JOIN fx;
        """
    )

    return {
        "dwd_order_wide": con.execute("SELECT COUNT(*) FROM dwd_order_wide").fetchone()[0],
        "dwd_order_item_wide": con.execute("SELECT COUNT(*) FROM dwd_order_item_wide").fetchone()[0],
    }


def build_ads_layer(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """第 3 步：构建 ADS 业务应用层汇总表（月度经营 / 类目分析 / B 端商家健康度与四象限分层）。"""
    # 3.1 ads_monthly_metrics：月度全链路经营指标表（基于自然人 customer_unique_id 算复购）
    con.execute(
        """
        CREATE OR REPLACE TABLE ads_monthly_metrics AS
        WITH buyer_first_month AS (
            SELECT
                customer_unique_id,
                MIN(purchase_month) AS first_month
            FROM dwd_order_wide
            WHERE order_status = 'delivered'
            GROUP BY customer_unique_id
        ),
        monthly_buyer_flag AS (
            SELECT
                ow.purchase_month,
                ow.customer_unique_id,
                COUNT(*) AS orders_in_month,
                MAX(CASE WHEN ow.purchase_month > bfm.first_month THEN 1 ELSE 0 END) AS bought_before
            FROM dwd_order_wide ow
            JOIN buyer_first_month bfm ON ow.customer_unique_id = bfm.customer_unique_id
            WHERE ow.order_status = 'delivered'
            GROUP BY ow.purchase_month, ow.customer_unique_id
        ),
        monthly_repeat AS (
            SELECT
                purchase_month,
                COUNT(*) AS unique_buyers,
                SUM(CASE WHEN bought_before = 1 OR orders_in_month >= 2 THEN 1 ELSE 0 END) AS repeat_buyers
            FROM monthly_buyer_flag
            GROUP BY purchase_month
        )
        SELECT
            ow.purchase_month,
            COUNT(*) AS total_orders,
            SUM(CASE WHEN ow.order_status = 'delivered' THEN 1 ELSE 0 END) AS delivered_orders,
            COALESCE(mr.unique_buyers, 0) AS unique_buyers,
            COALESCE(mr.repeat_buyers, 0) AS repeat_buyers,
            ROUND(
                CASE WHEN COALESCE(mr.unique_buyers, 0) > 0
                     THEN mr.repeat_buyers * 1.0 / mr.unique_buyers ELSE 0.0 END,
                4
            ) AS repeat_purchase_rate,
            ROUND(SUM(ow.payment_brl), 2) AS gross_gmv_brl,
            ROUND(SUM(CASE WHEN ow.order_status = 'delivered' THEN ow.payment_brl ELSE 0 END), 2) AS delivered_gmv_brl,
            ROUND(SUM(CASE WHEN ow.order_status = 'delivered' THEN ow.payment_cny_live ELSE 0 END), 2) AS delivered_gmv_cny_live,
            ROUND(SUM(CASE WHEN ow.order_status = 'delivered' THEN ow.payment_cny_hist ELSE 0 END), 2) AS delivered_gmv_cny_hist,
            ROUND(SUM(CASE WHEN ow.order_status = 'delivered' THEN ow.item_price_brl ELSE 0 END), 2) AS delivered_item_price_brl,
            ROUND(SUM(CASE WHEN ow.order_status = 'delivered' THEN ow.freight_brl ELSE 0 END), 2) AS delivered_freight_brl,
            ROUND(
                CASE WHEN SUM(CASE WHEN ow.order_status = 'delivered' THEN ow.item_price_brl + ow.freight_brl ELSE 0 END) > 0
                     THEN SUM(CASE WHEN ow.order_status = 'delivered' THEN ow.freight_brl ELSE 0 END)
                          / SUM(CASE WHEN ow.order_status = 'delivered' THEN ow.item_price_brl + ow.freight_brl ELSE 0 END)
                     ELSE 0.0 END,
                4
            ) AS freight_ratio,
            ROUND(
                CASE WHEN SUM(CASE WHEN ow.order_status = 'delivered' THEN 1 ELSE 0 END) > 0
                     THEN SUM(CASE WHEN ow.order_status = 'delivered' THEN ow.payment_brl ELSE 0 END)
                          / SUM(CASE WHEN ow.order_status = 'delivered' THEN 1 ELSE 0 END)
                     ELSE 0.0 END,
                2
            ) AS aov_brl,
            SUM(ow.is_fulfillment_time_valid) AS valid_fulfillment_orders,
            ROUND(AVG(CASE WHEN ow.is_fulfillment_time_valid = 1 THEN ow.delivery_days END), 2) AS avg_delivery_days,
            ROUND(AVG(CASE WHEN ow.is_fulfillment_time_valid = 1 THEN 1.0 - ow.is_late_delivery END), 4) AS on_time_rate,
            ROUND(AVG(CASE WHEN ow.is_fulfillment_time_valid = 1 THEN ow.is_late_delivery * 1.0 END), 4) AS late_rate,
            ROUND(AVG(CASE WHEN ow.order_status = 'delivered' THEN ow.review_score END), 3) AS avg_review_score
        FROM dwd_order_wide ow
        LEFT JOIN monthly_repeat mr ON ow.purchase_month = mr.purchase_month
        GROUP BY ow.purchase_month, mr.unique_buyers, mr.repeat_buyers
        ORDER BY ow.purchase_month;
        """
    )

    # 3.2 ads_category_metrics：类目经营汇总宽表
    con.execute(
        """
        CREATE OR REPLACE TABLE ads_category_metrics AS
        SELECT
            category_cn,
            ANY_VALUE(category_en) AS category_en,
            COUNT(DISTINCT order_id) AS delivered_orders,
            COUNT(*) AS item_sold_cnt,
            COUNT(DISTINCT seller_id) AS seller_cnt,
            ROUND(SUM(price_brl + freight_brl), 2) AS gmv_brl,
            ROUND(SUM(price_cny_live), 2) AS gmv_cny_live,
            ROUND(AVG(price_brl), 2) AS avg_price_brl,
            ROUND(MEDIAN(price_brl), 2) AS median_price_brl,
            ROUND(SUM(freight_brl) / NULLIF(SUM(price_brl + freight_brl), 0), 4) AS freight_ratio,
            ROUND(AVG(CASE WHEN is_fulfillment_time_valid = 1 THEN 1.0 - is_late_delivery END), 4) AS on_time_rate,
            ROUND(AVG(review_score), 3) AS avg_review_score
        FROM dwd_order_item_wide
        WHERE order_status = 'delivered'
        GROUP BY category_cn
        ORDER BY gmv_brl DESC;
        """
    )

    # 3.3 ads_merchant_health：B 端商家健康度与增长潜力四象限分层（小红书策略核心宽表）
    # 口径核心：价格力用纯商品价 price_brl 与主营类目中位价比较，剔除 14.26% 地理运费干扰！
    con.execute(
        """
        CREATE OR REPLACE TABLE ads_merchant_health AS
        WITH delivered_items AS (
            SELECT * FROM dwd_order_item_wide WHERE order_status = 'delivered'
        ),
        seller_cat_rank AS (
            SELECT
                seller_id,
                category_cn,
                COUNT(*) AS cnt,
                ROW_NUMBER() OVER (PARTITION BY seller_id ORDER BY COUNT(*) DESC, SUM(price_brl) DESC) AS rn
            FROM delivered_items
            GROUP BY seller_id, category_cn
        ),
        seller_primary_cat AS (
            SELECT seller_id, category_cn AS primary_category_cn
            FROM seller_cat_rank
            WHERE rn = 1
        ),
        seller_buyer_repeat AS (
            SELECT
                seller_id,
                COUNT(DISTINCT customer_unique_id) AS total_buyers,
                SUM(CASE WHEN buyer_orders >= 2 THEN 1 ELSE 0 END) AS repeat_buyers
            FROM (
                SELECT seller_id, customer_unique_id, COUNT(DISTINCT order_id) AS buyer_orders
                FROM delivered_items
                GROUP BY seller_id, customer_unique_id
            ) t
            GROUP BY seller_id
        ),
        seller_base AS (
            SELECT
                di.seller_id,
                ANY_VALUE(di.seller_state) AS seller_state,
                ANY_VALUE(di.seller_city) AS seller_city,
                spc.primary_category_cn,
                COUNT(DISTINCT di.order_id) AS delivered_orders,
                COUNT(*) AS item_sold_cnt,
                ROUND(SUM(di.price_brl), 2) AS gmv_brl,
                ROUND(SUM(di.price_cny_live), 2) AS gmv_cny_live,
                ROUND(AVG(di.price_brl), 2) AS avg_price_brl,
                ROUND(COALESCE(cm.median_price_brl, AVG(di.price_brl)), 2) AS category_median_price_brl,
                ROUND(AVG(di.price_brl) / NULLIF(COALESCE(cm.median_price_brl, AVG(di.price_brl)), 0), 3) AS price_index,
                SUM(di.is_fulfillment_time_valid) AS valid_fulfillment_orders,
                ROUND(AVG(CASE WHEN di.is_fulfillment_time_valid = 1 THEN di.delivery_days END), 2) AS avg_delivery_days,
                ROUND(COALESCE(AVG(CASE WHEN di.is_fulfillment_time_valid = 1 THEN 1.0 - di.is_late_delivery END), 0.90), 4) AS on_time_rate,
                ROUND(COALESCE(AVG(di.review_score), 4.0), 3) AS avg_review_score,
                ROUND(COALESCE(AVG(CASE WHEN di.review_score <= 2 THEN 1.0 ELSE 0.0 END), 0.0), 4) AS low_score_rate,
                ROUND(COALESCE(sbr.repeat_buyers * 1.0 / NULLIF(sbr.total_buyers, 0), 0.0), 4) AS repeat_buyer_rate
            FROM delivered_items di
            LEFT JOIN seller_primary_cat spc ON di.seller_id = spc.seller_id
            LEFT JOIN ads_category_metrics cm ON spc.primary_category_cn = cm.category_cn
            LEFT JOIN seller_buyer_repeat sbr ON di.seller_id = sbr.seller_id
            GROUP BY di.seller_id, spc.primary_category_cn, cm.median_price_brl, sbr.repeat_buyers, sbr.total_buyers
        ),
        seller_scored AS (
            SELECT
                *,
                -- 1) 履约效率分（0-100）：准时率占 75%，履约时长优势占 25%
                ROUND(
                    LEAST(100.0, GREATEST(0.0,
                        on_time_rate * 75.0 + GREATEST(0.0, (20.0 - COALESCE(avg_delivery_days, 12.5)) / 20.0) * 25.0
                    )), 2
                ) AS fulfillment_score,
                -- 2) 价格力分（0-100）：price_index=1.0（类目中位价）得 75 分，越低越具性价比，虚高则扣分
                ROUND(
                    LEAST(100.0, GREATEST(0.0, 100.0 - GREATEST(0.0, price_index - 0.6) * 42.0)),
                    2
                ) AS price_power_score,
                -- 3) 口碑热度分（0-100）：评分占 70%，无差评率占 20%，复购加成占 10%
                ROUND(
                    LEAST(100.0, GREATEST(0.0,
                        (avg_review_score / 5.0) * 70.0
                        + (1.0 - low_score_rate) * 20.0
                        + LEAST(1.0, repeat_buyer_rate * 5.0) * 10.0
                    )), 2
                ) AS reputation_score
            FROM seller_base
        )
        SELECT
            seller_id,
            seller_state,
            seller_city,
            primary_category_cn,
            delivered_orders,
            item_sold_cnt,
            gmv_brl,
            gmv_cny_live,
            avg_price_brl,
            category_median_price_brl,
            price_index,
            valid_fulfillment_orders,
            avg_delivery_days,
            on_time_rate,
            avg_review_score,
            low_score_rate,
            repeat_buyer_rate,
            fulfillment_score,
            price_power_score,
            reputation_score,
            -- 综合增长潜力分 = 履约 40% + 口碑 35% + 价格力 25%
            ROUND(fulfillment_score * 0.40 + reputation_score * 0.35 + price_power_score * 0.25, 2) AS growth_potential_score,
            -- B 端商家五档分层机制（服务小红书风格流量分发与扶持策略）
            CASE
                WHEN delivered_orders < 10 THEN 'D_长尾冷启观察'
                WHEN on_time_rate < 0.85 OR low_score_rate > 0.20 THEN 'C_履约风险预警'
                WHEN delivered_orders >= 80 AND on_time_rate >= 0.90 AND avg_review_score >= 4.0 THEN 'S_头部标杆'
                WHEN on_time_rate >= 0.90 AND avg_review_score >= 4.1 AND price_index <= 1.35 THEN 'A_高潜待扶持'
                ELSE 'B_价格虚高待调价'
            END AS merchant_tier
        FROM seller_scored
        ORDER BY gmv_brl DESC;
        """
    )

    return {
        "ads_monthly_metrics": con.execute("SELECT COUNT(*) FROM ads_monthly_metrics").fetchone()[0],
        "ads_category_metrics": con.execute("SELECT COUNT(*) FROM ads_category_metrics").fetchone()[0],
        "ads_merchant_health": con.execute("SELECT COUNT(*) FROM ads_merchant_health").fetchone()[0],
    }


def build_all(db_path: Path = WAREHOUSE_DB_PATH, raw_dir: Path = RAW_OLIST_DIR) -> dict[str, dict[str, int]]:
    """一键构建完整 ODS -> DWD -> ADS 分层数仓。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        ods_counts = load_ods_layer(con, raw_dir=raw_dir)
        dwd_counts = build_dwd_layer(con)
        ads_counts = build_ads_layer(con)
    finally:
        con.close()
    return {"ods": ods_counts, "dwd": dwd_counts, "ads": ads_counts}


def main() -> None:
    console = Console()
    console.rule("[bold cyan]CommerceOps-Agent · Day 3 分层数仓（ODS -> DWD -> ADS）一键构建[/bold cyan]")
    t0 = time.perf_counter()
    summary = build_all()
    elapsed = time.perf_counter() - t0

    tbl = Table(title=f"数仓分层构建结果（耗时 {elapsed:.2f}s）")
    tbl.add_column("分层", style="cyan")
    tbl.add_column("表名", style="green")
    tbl.add_column("行数", justify="right")

    for layer, tables in summary.items():
        for name, cnt in tables.items():
            tbl.add_row(layer.upper(), name, f"{cnt:,}")
    console.print(tbl)
    console.print(f"\n[bold green]数仓文件已就绪：{WAREHOUSE_DB_PATH}[/bold green]")


if __name__ == "__main__":
    main()
