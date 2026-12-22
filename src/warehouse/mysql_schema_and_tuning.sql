-- ============================================================================
-- CommerceOps-Agent：MySQL 8.0 生产级分层数仓 DDL 与 SQL 慢查询索引调优方案
-- 适用岗位：大厂数据研发/数仓、太平洋爬虫（MySQL 建表与优化）、京东数分
-- ============================================================================

CREATE DATABASE IF NOT EXISTS commerce_ops
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_0900_ai_ci;

USE commerce_ops;

-- ----------------------------------------------------------------------------
-- 1. ODS 外部爬取表（与 Day 2 爬虫契约一致）
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ods_crawled_fx_rates (
    rate_code       VARCHAR(40)  NOT NULL COMMENT '汇率口径编码',
    base_currency   CHAR(3)      NOT NULL,
    quote_currency  CHAR(3)      NOT NULL,
    rate            DECIMAL(12,6) NOT NULL,
    rate_type       VARCHAR(24)  NOT NULL COMMENT 'live / historical_anchor',
    source          VARCHAR(64)  NOT NULL,
    fetched_at_utc  VARCHAR(40)  NOT NULL,
    PRIMARY KEY (rate_code)
) ENGINE=InnoDB COMMENT='外部多源容灾爬取汇率快照表';

CREATE TABLE IF NOT EXISTS ods_crawled_market_products (
    product_key      CHAR(16)      NOT NULL COMMENT 'URL SHA-256 业务主键',
    title            VARCHAR(255)  NOT NULL,
    product_url      VARCHAR(512)  NOT NULL,
    currency         CHAR(3)       NOT NULL,
    price_raw        DECIMAL(12,2) NOT NULL,
    price_cny        DECIMAL(12,2) NOT NULL,
    rating           TINYINT       DEFAULT 0,
    in_stock         TINYINT(1)    NOT NULL DEFAULT 1,
    content_hash     CHAR(16)      NOT NULL COMMENT '内容指纹，用于增量变更检测',
    page_num         INT           NOT NULL,
    first_seen_utc   VARCHAR(40)   NOT NULL,
    last_updated_utc VARCHAR(40)   NOT NULL,
    PRIMARY KEY (product_key),
    KEY idx_content_hash (content_hash),
    KEY idx_price_rating (rating, price_cny)
) ENGINE=InnoDB COMMENT='外部公开商品行情去重入库表';

-- ----------------------------------------------------------------------------
-- 2. DWD 清洗宽表（严格 1 行 1 单，防扇出膨胀）
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dwd_order_wide (
    order_id                  CHAR(32)      NOT NULL,
    customer_id               CHAR(32)      NOT NULL,
    customer_unique_id        CHAR(32)      NOT NULL COMMENT '真实自然人 ID（复购/留存唯一口径）',
    customer_state            CHAR(2)       NOT NULL,
    customer_city             VARCHAR(64)   NOT NULL,
    order_status              VARCHAR(24)   NOT NULL,
    purchase_ts               DATETIME      NOT NULL,
    purchase_date             DATE          NOT NULL,
    purchase_month            CHAR(7)       NOT NULL COMMENT 'YYYY-MM',
    item_cnt                  INT           NOT NULL DEFAULT 0,
    item_price_brl            DECIMAL(12,2) NOT NULL DEFAULT 0.00,
    freight_brl               DECIMAL(12,2) NOT NULL DEFAULT 0.00,
    payment_brl               DECIMAL(12,2) NOT NULL DEFAULT 0.00,
    payment_cny_live          DECIMAL(12,2) NOT NULL DEFAULT 0.00,
    payment_cny_hist          DECIMAL(12,2) NOT NULL DEFAULT 0.00,
    review_score              DECIMAL(3,2)  NULL,
    is_fulfillment_time_valid TINYINT(1)    NOT NULL DEFAULT 0 COMMENT '1=时效可信，0=异常隔离',
    delivery_days             DECIMAL(6,2)  NULL,
    is_late_delivery          TINYINT(1)    NULL,
    PRIMARY KEY (order_id),
    -- 覆盖索引 1：支撑高频月度/状态 GMV 聚合（避免回表扫描全表）
    KEY idx_status_month_pay (order_status, purchase_month, payment_brl, is_fulfillment_time_valid),
    -- 覆盖索引 2：支撑自然人留存与复购窗口查询
    KEY idx_unique_buyer_month (customer_unique_id, purchase_month),
    -- 复合索引 3：支撑按地域 + 时间区间下钻分析
    KEY idx_state_date (customer_state, purchase_date)
) ENGINE=InnoDB COMMENT='DWD 订单粒度清洗宽表（已做 1:1 预聚合防扇出）';

-- ----------------------------------------------------------------------------
-- 3. ADS 业务应用层：B 端商家健康度与增长潜力宽表
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ads_merchant_health (
    seller_id                 CHAR(32)      NOT NULL,
    seller_state              CHAR(2)       NOT NULL,
    primary_category_cn       VARCHAR(64)   NOT NULL,
    delivered_orders          INT           NOT NULL,
    gmv_brl                   DECIMAL(14,2) NOT NULL,
    gmv_cny_live              DECIMAL(14,2) NOT NULL,
    avg_price_brl             DECIMAL(12,2) NOT NULL,
    category_median_price_brl DECIMAL(12,2) NOT NULL,
    price_index               DECIMAL(6,3)  NOT NULL,
    on_time_rate              DECIMAL(5,4)  NOT NULL,
    avg_review_score          DECIMAL(4,3)  NOT NULL,
    low_score_rate            DECIMAL(5,4)  NOT NULL,
    repeat_buyer_rate         DECIMAL(5,4)  NOT NULL,
    growth_potential_score    DECIMAL(5,2)  NOT NULL,
    merchant_tier             VARCHAR(32)   NOT NULL,
    PRIMARY KEY (seller_id),
    -- 策略查询高频路径：按商家层级 + 潜力分倒排筛选 Top 扶持名单
    KEY idx_tier_score_gmv (merchant_tier, growth_potential_score DESC, gmv_brl DESC),
    KEY idx_category_tier (primary_category_cn, merchant_tier)
) ENGINE=InnoDB COMMENT='ADS B端商家健康度与流量扶持分层宽表';

-- ============================================================================
-- 4. 经典慢查询 SQL 调优对照（面试 EXPLAIN 必考）
-- ============================================================================

-- 【反例：慢查询】在索引列上使用函数 DATE_FORMAT() 导致索引失效（type=ALL 全表扫描）
-- EXPLAIN
-- SELECT DATE_FORMAT(purchase_ts, '%Y-%m') AS ym, SUM(payment_brl)
-- FROM dwd_order_wide
-- WHERE order_status = 'delivered' AND YEAR(purchase_ts) = 2018
-- GROUP BY ym;

-- 【正例：调优后】改用冗余分区列 purchase_month 范围过滤 + 命中覆盖索引 idx_status_month_pay
-- 预期 EXPLAIN：type=range, key=idx_status_month_pay, Extra=Using index（零回表）
-- EXPLAIN
-- SELECT purchase_month AS ym, SUM(payment_brl) AS delivered_gmv_brl
-- FROM dwd_order_wide
-- WHERE order_status = 'delivered'
--   AND purchase_month >= '2018-01' AND purchase_month <= '2018-12'
-- GROUP BY purchase_month;
