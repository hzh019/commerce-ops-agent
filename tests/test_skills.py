"""Day 5 确定性分析 Skills 与统一注册表单元测试。

验证覆盖：
    1. 使用内存 DuckDB 构造严格符合 6 张数仓表契约的小规模合规数据集；
    2. `anomaly_drilldown`：自动跳过首尾 < 1000 单噪音月、精准定位最大环比下跌月、
       LMDI 与经典加性量价拆解零残差、类目/地域拆解加和准确、履约与口碑剪刀差正确；
    3. `merchant_strategy`：五档分层汇总守恒、Top A 白名单与 Top C 降权名单排序准确、
       保守 < 中性 < 乐观三档仿真情景各项核心指标严格单调递增、敏感性矩阵单调、报告导出无占位符；
    4. `weekly_report`：大盘双口径 KPI、月度趋势、Top 类目与嵌入子 Skill 聚合完整，导出成功；
    5. `registry`：`list_skills()`、精确名调度、中文自然语言关键词路由与非法名称异常处理；
    6. 若本地真实数仓 `data/warehouse.duckdb` 已存在，额外执行只读端到端冒烟验证。
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from src.skills.anomaly_drilldown import (
    compute_volume_price_decomposition,
    run_anomaly_drilldown,
)
from src.skills.merchant_strategy import TIER_ORDER, run_merchant_strategy
from src.skills.registry import (
    DEFAULT_REGISTRY,
    SkillRegistry,
    dispatch_skill,
    list_skills,
    route_skill,
)
from src.skills.weekly_report import generate_management_report

FORBIDDEN_PLACEHOLDERS = ("[待填写]", "TODO", "TBD", "FIXME", "占位符")
REAL_WAREHOUSE_PATH = Path(__file__).resolve().parents[1] / "data" / "warehouse.duckdb"


def _create_synthetic_warehouse() -> duckdb.DuckDBPyConnection:
    """在内存中构造严格对齐 6 张数仓表契约的小规模确定性测试数据集。"""
    con = duckdb.connect(":memory:")

    # 1. ods_crawled_fx_rates
    con.execute(
        """
        CREATE TABLE ods_crawled_fx_rates (
            rate_code VARCHAR,
            base_currency VARCHAR,
            quote_currency VARCHAR,
            rate DOUBLE,
            rate_type VARCHAR,
            source VARCHAR,
            fetched_at_utc VARCHAR
        );
        INSERT INTO ods_crawled_fx_rates VALUES
            ('BRL_TO_CNY_LIVE', 'BRL', 'CNY', 1.20, 'live', 'test_fx_api', '2026-12-22T00:00:00Z'),
            ('BRL_TO_CNY_HIST_2017_2018', 'BRL', 'CNY', 2.00, 'historical_anchor', 'test_anchor', '2026-12-22T00:00:00Z');
        """
    )

    # 2. ads_monthly_metrics
    # 故意设置：
    # - 2017-01（噪音月，delivered_orders=50，环比暴涨/暴跌应被自动过滤）
    # - 2017-12（去年同月基期，用于验证同比参考）
    # - 2018-10（稳定月1：1500单，GMV=300,000，AOV=200）
    # - 2018-11（稳定月2：2000单，GMV=440,000，AOV=220，+46.67%）
    # - 2018-12（稳定月3：1400单，GMV=280,000，AOV=200，环比暴跌 -36.36%，应被自动识别！）
    # - 2019-01（截尾噪音月，delivered_orders=20，应被自动过滤）
    con.execute(
        """
        CREATE TABLE ads_monthly_metrics (
            purchase_month VARCHAR,
            total_orders BIGINT,
            delivered_orders BIGINT,
            unique_buyers BIGINT,
            repeat_buyers BIGINT,
            repeat_purchase_rate DOUBLE,
            gross_gmv_brl DOUBLE,
            delivered_gmv_brl DOUBLE,
            delivered_gmv_cny_live DOUBLE,
            delivered_gmv_cny_hist DOUBLE,
            delivered_item_price_brl DOUBLE,
            delivered_freight_brl DOUBLE,
            freight_ratio DOUBLE,
            aov_brl DOUBLE,
            valid_fulfillment_orders BIGINT,
            avg_delivery_days DOUBLE,
            on_time_rate DOUBLE,
            late_rate DOUBLE,
            avg_review_score DOUBLE
        );
        INSERT INTO ads_monthly_metrics VALUES
            ('2017-01', 60, 50, 50, 1, 0.0200, 6000.0, 5000.0, 6000.0, 10000.0, 4200.0, 800.0, 0.1600, 100.0, 50, 10.0, 0.9600, 0.0400, 4.300),
            ('2017-12', 1250, 1200, 1180, 30, 0.0254, 250000.0, 240000.0, 288000.0, 480000.0, 204000.0, 36000.0, 0.1500, 200.0, 1200, 11.5, 0.9200, 0.0800, 4.150),
            ('2018-10', 1550, 1500, 1460, 45, 0.0308, 310000.0, 300000.0, 360000.0, 600000.0, 258000.0, 42000.0, 0.1400, 200.0, 1495, 11.0, 0.9400, 0.0600, 4.250),
            ('2018-11', 2080, 2000, 1940, 65, 0.0335, 456000.0, 440000.0, 528000.0, 880000.0, 378400.0, 61600.0, 0.1400, 220.0, 1990, 12.0, 0.9300, 0.0700, 4.220),
            ('2018-12', 1460, 1400, 1360, 50, 0.0368, 292000.0, 280000.0, 336000.0, 560000.0, 240800.0, 39200.0, 0.1400, 200.0, 1390, 15.8, 0.8400, 0.1600, 3.850),
            ('2019-01', 25, 20, 20, 0, 0.0000, 2600.0, 2000.0, 2400.0, 4000.0, 1700.0, 300.0, 0.1500, 100.0, 20, 12.0, 0.9000, 0.1000, 4.000);
        """
    )

    # 3. dwd_order_wide（精确对齐 2018-11 与 2018-12 的地域、履约与评分分布）
    con.execute(
        """
        CREATE TABLE dwd_order_wide (
            order_id VARCHAR,
            customer_id VARCHAR,
            customer_unique_id VARCHAR,
            customer_state VARCHAR,
            customer_city VARCHAR,
            order_status VARCHAR,
            purchase_ts TIMESTAMP,
            purchase_date DATE,
            purchase_month VARCHAR,
            item_cnt BIGINT,
            item_price_brl DOUBLE,
            freight_brl DOUBLE,
            item_total_brl DOUBLE,
            payment_brl DOUBLE,
            payment_cnt BIGINT,
            primary_payment_type VARCHAR,
            payment_cny_live DOUBLE,
            payment_cny_hist DOUBLE,
            item_price_cny_live DOUBLE,
            item_price_cny_hist DOUBLE,
            review_score DOUBLE,
            is_fulfillment_time_valid INTEGER,
            delivery_days DOUBLE,
            is_late_delivery INTEGER
        );
        """
    )

    order_rows = []
    item_rows = []

    # 构造 2018-11（4 笔代表订单，总实付 = 440,000）与 2018-12（4 笔代表订单，总实付 = 280,000）
    # 故意让各州汇总和严格等于 ads_monthly_metrics 差额 (-160,000)
    nov_orders = [
        ("ord_nov_1", "SP", "美妆个护", "health_beauty", 180000.0, 20000.0, 4.6, 0, 9.0, "cust_u1"),
        ("ord_nov_2", "RJ", "钟表礼品", "watches_gifts", 120000.0, 15000.0, 4.4, 0, 11.0, "cust_u2"),
        ("ord_nov_3", "MG", "家纺卫浴", "bed_bath_table", 60000.0, 10000.0, 4.3, 0, 12.0, "cust_u3"),
        ("ord_nov_4", "BA", "运动户外", "sports_leisure", 30000.0, 5000.0, 2.5, 1, 20.0, "cust_u4"),
    ]
    # 2018-11 总实付：200k + 135k + 70k + 35k = 440,000
    for idx, (oid, st, cat_cn, cat_en, p, fr, sc, late, days, uid) in enumerate(nov_orders, start=1):
        tot = p + fr
        order_rows.append(
            (
                oid,
                f"cid_{oid}",
                uid,
                st,
                "city",
                "delivered",
                "2018-11-15 10:00:00",
                "2018-11-15",
                "2018-11",
                1,
                p,
                fr,
                tot,
                tot,
                1,
                "credit_card",
                round(tot * 1.2, 2),
                round(tot * 2.0, 2),
                round(p * 1.2, 2),
                round(p * 2.0, 2),
                sc,
                1,
                days,
                late,
            )
        )
        item_rows.append(
            (
                oid,
                1,
                f"prod_{idx}",
                f"seller_{idx}",
                st,
                "city",
                uid,
                st,
                "delivered",
                "2018-11-15",
                "2018-11",
                cat_en,
                cat_en,
                cat_cn,
                p,
                fr,
                round(p * 1.2, 2),
                round(p * 2.0, 2),
                1,
                days,
                late,
                sc,
            )
        )

    # 2018-12 总实付：100k + 65k + 55k + 60k = 280,000（净变动 -160,000）
    # 其中 SP/美妆 (-100k)、RJ/钟表 (-70k)、MG/家纺 (-15k) 为拖累，BA/运动户外 (+25k) 为拉动！
    # 且 BA 与 RJ 延迟，得分仅 2.0/1.8，SP 与 MG 准时，得分 4.7/4.5 -> 清晰验证准时 vs 延迟口碑剪刀差！
    dec_orders = [
        ("ord_dec_1", "SP", "美妆个护", "health_beauty", 88000.0, 12000.0, 4.7, 0, 10.0, "cust_u1"),
        ("ord_dec_2", "RJ", "钟表礼品", "watches_gifts", 55000.0, 10000.0, 1.8, 1, 22.0, "cust_u5"),
        ("ord_dec_3", "MG", "家纺卫浴", "bed_bath_table", 47000.0, 8000.0, 4.5, 0, 11.5, "cust_u6"),
        ("ord_dec_4", "BA", "运动户外", "sports_leisure", 51000.0, 9000.0, 2.0, 1, 24.0, "cust_u7"),
    ]
    for idx, (oid, st, cat_cn, cat_en, p, fr, sc, late, days, uid) in enumerate(dec_orders, start=1):
        tot = p + fr
        order_rows.append(
            (
                oid,
                f"cid_{oid}",
                uid,
                st,
                "city",
                "delivered",
                "2018-12-12 10:00:00",
                "2018-12-12",
                "2018-12",
                1,
                p,
                fr,
                tot,
                tot,
                1,
                "credit_card",
                round(tot * 1.2, 2),
                round(tot * 2.0, 2),
                round(p * 1.2, 2),
                round(p * 2.0, 2),
                sc,
                1,
                days,
                late,
            )
        )
        item_rows.append(
            (
                oid,
                1,
                f"prod_{idx}",
                f"seller_{idx}",
                st,
                "city",
                uid,
                st,
                "delivered",
                "2018-12-12",
                "2018-12",
                cat_en,
                cat_en,
                cat_cn,
                p,
                fr,
                round(p * 1.2, 2),
                round(p * 2.0, 2),
                1,
                days,
                late,
                sc,
            )
        )

    # 再加 1 笔已取消订单验证广义 GMV > 有效成交额
    order_rows.append(
        (
            "ord_cancel_1",
            "cid_cancel",
            "cust_u8",
            "SP",
            "city",
            "canceled",
            "2018-12-18 10:00:00",
            "2018-12-18",
            "2018-12",
            1,
            10000.0,
            2000.0,
            12000.0,
            12000.0,
            1,
            "boleto",
            14400.0,
            24000.0,
            12000.0,
            20000.0,
            1.0,
            0,
            None,
            None,
        )
    )

    con.executemany(
        "INSERT INTO dwd_order_wide VALUES (" + ",".join(["?"] * 24) + ")",
        order_rows,
    )

    # 4. dwd_order_item_wide
    con.execute(
        """
        CREATE TABLE dwd_order_item_wide (
            order_id VARCHAR,
            order_item_id BIGINT,
            product_id VARCHAR,
            seller_id VARCHAR,
            seller_state VARCHAR,
            seller_city VARCHAR,
            customer_unique_id VARCHAR,
            customer_state VARCHAR,
            order_status VARCHAR,
            purchase_date DATE,
            purchase_month VARCHAR,
            category_pt VARCHAR,
            category_en VARCHAR,
            category_cn VARCHAR,
            price_brl DOUBLE,
            freight_brl DOUBLE,
            price_cny_live DOUBLE,
            price_cny_hist DOUBLE,
            is_fulfillment_time_valid INTEGER,
            delivery_days DOUBLE,
            is_late_delivery INTEGER,
            review_score DOUBLE
        );
        """
    )
    con.executemany(
        "INSERT INTO dwd_order_item_wide VALUES (" + ",".join(["?"] * 22) + ")",
        item_rows,
    )

    # 5. ads_category_metrics
    con.execute(
        """
        CREATE TABLE ads_category_metrics (
            category_cn VARCHAR,
            category_en VARCHAR,
            delivered_orders BIGINT,
            item_sold_cnt BIGINT,
            seller_cnt BIGINT,
            gmv_brl DOUBLE,
            gmv_cny_live DOUBLE,
            avg_price_brl DOUBLE,
            median_price_brl DOUBLE,
            freight_ratio DOUBLE,
            on_time_rate DOUBLE,
            avg_review_score DOUBLE
        );
        INSERT INTO ads_category_metrics VALUES
            ('美妆个护', 'health_beauty', 1200, 1300, 40, 300000.0, 360000.0, 200.0, 180.0, 0.12, 0.94, 4.35),
            ('钟表礼品', 'watches_gifts', 900, 950, 25, 200000.0, 240000.0, 190.0, 175.0, 0.13, 0.89, 3.85),
            ('家纺卫浴', 'bed_bath_table', 800, 860, 30, 125000.0, 150000.0, 130.0, 120.0, 0.15, 0.92, 3.92),
            ('运动户外', 'sports_leisure', 600, 620, 22, 95000.0, 114000.0, 140.0, 130.0, 0.14, 0.93, 4.28);
        """
    )

    # 6. ads_merchant_health（覆盖全部 5 档商家，支持 Top 15 A 与 Top 10 C 及三档仿真单调性校验）
    con.execute(
        """
        CREATE TABLE ads_merchant_health (
            seller_id VARCHAR,
            seller_state VARCHAR,
            seller_city VARCHAR,
            primary_category_cn VARCHAR,
            delivered_orders BIGINT,
            item_sold_cnt BIGINT,
            gmv_brl DOUBLE,
            gmv_cny_live DOUBLE,
            avg_price_brl DOUBLE,
            category_median_price_brl DOUBLE,
            price_index DOUBLE,
            valid_fulfillment_orders BIGINT,
            avg_delivery_days DOUBLE,
            on_time_rate DOUBLE,
            avg_review_score DOUBLE,
            low_score_rate DOUBLE,
            repeat_buyer_rate DOUBLE,
            fulfillment_score DOUBLE,
            price_power_score DOUBLE,
            reputation_score DOUBLE,
            growth_potential_score DOUBLE,
            merchant_tier VARCHAR
        );
        """
    )

    merchants = []
    # S_头部标杆 (4 家)
    for i in range(1, 5):
        orders = 250 + i * 20
        gmv = orders * 150.0
        merchants.append(
            (
                f"seller_s_{i:02d}_aaaaaaaa",
                "SP",
                "sao paulo",
                "美妆个护",
                orders,
                orders + 10,
                gmv,
                gmv * 1.2,
                150.0,
                120.0,
                1.25,
                orders,
                10.5,
                0.95,
                4.35,
                0.08,
                0.04,
                83.0,
                72.7,
                81.0,
                79.7,
                "S_头部标杆",
            )
        )

    # A_高潜待扶持 (18 家，高准时 0.97~0.99、高分 4.55~4.85、低价指数 0.70~0.95)
    for i in range(1, 19):
        orders = 25 + i * 2
        gmv = orders * 110.0
        gp_score = round(84.0 + i * 0.5, 2)
        merchants.append(
            (
                f"seller_a_{i:02d}_bbbbbbbb",
                "PR",
                "curitiba",
                "运动户外",
                orders,
                orders + 2,
                gmv,
                gmv * 1.2,
                110.0,
                135.0,
                round(0.70 + (i % 5) * 0.05, 3),
                orders,
                8.5,
                round(0.965 + (i % 3) * 0.01, 4),
                round(4.55 + (i % 4) * 0.08, 3),
                0.04,
                0.06,
                88.0,
                92.0,
                89.0,
                gp_score,
                "A_高潜待扶持",
            )
        )

    # B_价格虚高待调价 (6 家)
    for i in range(1, 7):
        orders = 120 + i * 15
        gmv = orders * 220.0
        merchants.append(
            (
                f"seller_b_{i:02d}_cccccccc",
                "MG",
                "belo horizonte",
                "钟表礼品",
                orders,
                orders + 5,
                gmv,
                gmv * 1.2,
                220.0,
                100.0,
                2.20,
                orders,
                11.5,
                0.93,
                4.20,
                0.10,
                0.02,
                80.0,
                45.0,
                78.0,
                70.5,
                "B_价格虚高待调价",
            )
        )

    # C_履约风险预警 (12 家，低准时 0.72~0.83、低分 3.2~3.6、高差评 0.25~0.35)
    for i in range(1, 13):
        orders = 60 + i * 15
        gmv = orders * 160.0
        merchants.append(
            (
                f"seller_c_{i:02d}_dddddddd",
                "RJ",
                "rio de janeiro",
                "家纺卫浴",
                orders,
                orders + 4,
                gmv,
                gmv * 1.2,
                160.0,
                100.0,
                1.60,
                orders,
                19.5,
                round(0.72 + (i % 4) * 0.03, 4),
                round(3.25 + (i % 3) * 0.12, 3),
                round(0.24 + (i % 4) * 0.03, 4),
                0.01,
                58.0,
                58.0,
                60.0,
                58.7,
                "C_履约风险预警",
            )
        )

    # D_长尾冷启观察 (8 家)
    for i in range(1, 9):
        orders = 4 + (i % 5)
        gmv = orders * 140.0
        merchants.append(
            (
                f"seller_d_{i:02d}_eeeeeeee",
                "SC",
                "florianopolis",
                "美妆个护",
                orders,
                orders,
                gmv,
                gmv * 1.2,
                140.0,
                100.0,
                1.40,
                orders,
                13.0,
                0.90,
                4.10,
                0.12,
                0.00,
                76.0,
                66.0,
                75.0,
                73.1,
                "D_长尾冷启观察",
            )
        )

    con.executemany(
        "INSERT INTO ads_merchant_health VALUES (" + ",".join(["?"] * 22) + ")",
        merchants,
    )
    return con


@pytest.fixture()
def mem_con() -> duckdb.DuckDBPyConnection:
    con = _create_synthetic_warehouse()
    try:
        yield con
    finally:
        con.close()


def _assert_no_placeholders(text: str) -> None:
    for token in FORBIDDEN_PLACEHOLDERS:
        assert token not in text, f"交付文档中出现禁止占位符：{token}"


def test_lmdi_and_classic_decomposition_exact_additivity() -> None:
    """量价拆解（LMDI 与经典加性）必须严格无残差加和。"""
    vp = compute_volume_price_decomposition(
        prev_gmv=440000.0,
        cur_gmv=280000.0,
        prev_orders=2000,
        cur_orders=1400,
    )
    assert vp["method"] == "LMDI"
    assert vp["gmv_diff_brl"] == pytest.approx(-160000.0, abs=1e-2)
    assert vp["lmdi_volume_effect_brl"] + vp["lmdi_price_effect_brl"] == pytest.approx(
        vp["gmv_diff_brl"], abs=0.02
    )
    assert abs(vp["lmdi_residual_brl"]) < 1e-4
    assert (
        vp["classic_volume_effect_brl"]
        + vp["classic_price_effect_brl"]
        + vp["classic_interaction_effect_brl"]
    ) == pytest.approx(vp["gmv_diff_brl"], abs=0.02)
    assert abs(vp["classic_residual_brl"]) < 1e-4
    # 订单量下滑 30%、客单价下滑 9.09%，订单量为主导驱动因子
    assert "订单量主导" in vp["dominant_driver"]


def test_anomaly_drilldown_auto_selects_stable_drop_and_drills_dimensions(
    mem_con: duckdb.DuckDBPyConnection,
) -> None:
    """自动识别稳定经营期最大环比下跌月（忽略首尾 <1000 噪音），多维拆解加和准确。"""
    res = run_anomaly_drilldown(mem_con)

    # 必须自动跳过 2017-01 与 2019-01 噪音，精准锁定 2018-12（-36.36%）
    assert res["target_month"] == "2018-12"
    assert res["prev_month"] == "2018-11"
    assert res["yoy_month"] == "2017-12"
    assert res["stable_months_count"] == 4

    # 同比参考准确（280k vs 240k = +16.67%）
    assert res["overview"]["yoy_gmv_diff_brl"] == pytest.approx(40000.0, abs=1e-2)
    assert res["overview"]["yoy_gmv_pct"] == pytest.approx(40000.0 / 240000.0, abs=1e-4)

    # LMDI 拆解严格等于大盘环比变动
    vp = res["volume_price_decomposition"]
    assert vp["lmdi_volume_effect_brl"] + vp["lmdi_price_effect_brl"] == pytest.approx(
        res["overview"]["mom_gmv_diff_brl"], abs=0.02
    )

    # 类目拖累 Top1 应为美妆个护 (-100k)，拉动 Top1 应为运动户外 (+25k)
    cat = res["category_drilldown"]
    assert cat["top_drag"][0]["category_cn"] == "美妆个护"
    assert cat["top_drag"][0]["gmv_diff_brl"] == pytest.approx(-100000.0, abs=1e-2)
    assert cat["top_driver"][0]["category_cn"] == "运动户外"
    assert cat["top_driver"][0]["gmv_diff_brl"] == pytest.approx(25000.0, abs=1e-2)

    # 地域变化总和严格等于大盘 GMV 变动 (-160,000)
    reg = res["region_drilldown"]
    assert reg["total_region_diff_brl"] == pytest.approx(-160000.0, abs=1e-2)
    assert reg["top_drag"][0]["customer_state"] == "SP"

    # 履约与口碑剪刀差：准时单均分 4.6 vs 延迟单均分 1.9 -> 差距 2.7
    ful = res["fulfillment_and_reputation"]
    assert ful["late_rate_diff_pp"] == pytest.approx(9.0, abs=1e-2)
    assert ful["on_time_vs_late_split"]["review_score_gap"] > 2.0

    # Markdown 输出完整且无占位符
    assert "2018-12" in res["markdown_summary"]
    assert "LMDI" in res["markdown_summary"]
    _assert_no_placeholders(res["markdown_summary"])


def test_anomaly_drilldown_explicit_target_month(mem_con: duckdb.DuckDBPyConnection) -> None:
    """支持显式指定目标月份（如大促拉升月 2018-11）。"""
    res = run_anomaly_drilldown(mem_con, target_month="2018-11")
    assert res["target_month"] == "2018-11"
    assert res["prev_month"] == "2018-10"
    assert res["overview"]["mom_gmv_diff_brl"] == pytest.approx(140000.0, abs=1e-2)


def test_merchant_strategy_tiers_lists_monotonic_simulation_and_export(
    mem_con: duckdb.DuckDBPyConnection,
    tmp_path: Path,
) -> None:
    """验证 5 档汇总守恒、白名单/降权名单、三档仿真严格单调递增与报告导出。"""
    export_file = tmp_path / "merchant_strategy_test.md"
    res = run_merchant_strategy(mem_con, export_report=True, export_path=export_file)

    # 1. 五档汇总严格守恒
    tiers = [t["merchant_tier"] for t in res["tier_summary"]]
    assert tuple(tiers) == TIER_ORDER
    ov = res["platform_overview"]
    assert sum(t["merchant_count"] for t in res["tier_summary"]) == ov["total_merchants"]
    assert sum(t["delivered_orders"] for t in res["tier_summary"]) == ov["total_delivered_orders"]
    assert sum(t["gmv_brl"] for t in res["tier_summary"]) == pytest.approx(ov["total_gmv_brl"], abs=0.05)

    # 2. Top 15 A 白名单 & Top 10 C 降权名单
    assert len(res["top_a_whitelist"]) == 15
    assert len(res["top_c_risk_list"]) == 10
    # 确认按增长潜力分降序
    a_scores = [m["growth_potential_score"] for m in res["top_a_whitelist"]]
    assert a_scores == sorted(a_scores, reverse=True)
    # 确认 C 降权名单按订单量降序
    c_orders = [m["delivered_orders"] for m in res["top_c_risk_list"]]
    assert c_orders == sorted(c_orders, reverse=True)

    # 3. 保守 < 中性 < 乐观 三档情景严格单调递增！
    sc = res["traffic_simulation"]["scenarios"]
    cons, base, opt = sc["conservative"], sc["base"], sc["optimistic"]
    assert 0 < cons["incremental_gmv_brl"] < base["incremental_gmv_brl"] < opt["incremental_gmv_brl"]
    assert 0 < cons["incremental_gmv_cny_live"] < base["incremental_gmv_cny_live"] < opt["incremental_gmv_cny_live"]
    assert 0 < cons["incremental_orders"] < base["incremental_orders"] < opt["incremental_orders"]
    assert 0 < cons["on_time_rate_lift_pp"] < base["on_time_rate_lift_pp"] < opt["on_time_rate_lift_pp"]
    assert 0 < cons["review_score_lift"] < base["review_score_lift"] < opt["review_score_lift"]

    # 4. 敏感性矩阵（10% < 15% < 20%）单调递增
    sens = res["sensitivity_matrix"]
    assert [row["reallocation_share"] for row in sens] == [0.10, 0.15, 0.20]
    assert sens[0]["base_gmv_brl"] < sens[1]["base_gmv_brl"] < sens[2]["base_gmv_brl"]

    # 5. 专题策略文档成功落地且无占位符
    assert export_file.exists()
    content = export_file.read_text(encoding="utf-8")
    assert "Top 15 `A_高潜待扶持`" in content
    assert "Top 10 `C_履约风险预警`" in content
    _assert_no_placeholders(content)


def test_weekly_report_aggregation_and_export(
    mem_con: duckdb.DuckDBPyConnection,
    tmp_path: Path,
) -> None:
    """验证自动化经营诊断报告聚合 KPI、趋势、Top 类目、子 Skill 并成功导出。"""
    out_file = tmp_path / "weekly_report_test.md"
    res = generate_management_report(mem_con, export_path=out_file)

    assert res["skill_name"] == "weekly_report"
    assert res["kpis"]["gross_gmv_brl"] > res["kpis"]["delivered_gmv_brl"]
    assert res["kpis"]["delivered_gmv_cny_hist"] > res["kpis"]["delivered_gmv_cny_live"]
    assert res["kpis"]["unique_delivered_buyers"] == 7
    assert res["kpis"]["repeat_delivered_buyers"] == 1
    assert len(res["top_categories"]["top_categories"]) == 4
    assert res["anomaly_drilldown"]["target_month"] == "2018-12"
    assert res["merchant_strategy"]["exported_report_path"] is None

    assert out_file.exists()
    md = out_file.read_text(encoding="utf-8")
    assert "管理层核心结论" in md
    assert "经营异动多维下钻" in md
    assert "15% 推荐曝光重分配收益预测汇总" in md
    _assert_no_placeholders(md)


def test_skill_registry_list_routing_and_dispatch(
    mem_con: duckdb.DuckDBPyConnection,
    tmp_path: Path,
) -> None:
    """验证统一注册表列表查询、精确名调用、中文关键词路由与异常提示。"""
    skills = list_skills()
    names = {s["name"] for s in skills}
    assert names == {"anomaly_drilldown", "merchant_strategy", "weekly_report"}
    assert isinstance(DEFAULT_REGISTRY, SkillRegistry)

    # 自然语言意图路由校验
    assert route_skill("帮我分析哪个月GMV暴跌了，做个量价拆解").name == "anomaly_drilldown"
    assert route_skill("给一份B端商家分层与流量扶持仿真白名单").name == "merchant_strategy"
    assert route_skill("一键生成本周管理层经营诊断月报").name == "weekly_report"
    assert route_skill("今天天气真好") is None

    # 精确名称调度全部跑通
    r1 = dispatch_skill("anomaly_drilldown", mem_con)
    assert r1["skill_name"] == "anomaly_drilldown"

    r2 = dispatch_skill("merchant_strategy", mem_con, export_report=False)
    assert r2["skill_name"] == "merchant_strategy"

    r3 = dispatch_skill("weekly_report", mem_con, export_path=tmp_path / "routed_report.md")
    assert r3["skill_name"] == "weekly_report"
    assert (tmp_path / "routed_report.md").exists()

    # 自然语言直接调度也跑通
    r4 = dispatch_skill("请帮我做一次异动下钻归因", mem_con)
    assert r4["skill_name"] == "anomaly_drilldown"

    # 未知 Skill 抛出 KeyError
    with pytest.raises(KeyError):
        dispatch_skill("non_existent_skill_xyz", mem_con)


@pytest.mark.skipif(
    not REAL_WAREHOUSE_PATH.exists(),
    reason="尚未构建本地真实数仓 warehouse.duckdb",
)
def test_real_warehouse_smoke_all_skills(tmp_path: Path) -> None:
    """若本地真实数仓存在，只读验证 3 个 Skill 端到端确定性指标与单调性。"""
    con = duckdb.connect(str(REAL_WAREHOUSE_PATH), read_only=True)
    try:
        anom = dispatch_skill("anomaly_drilldown", con)
        vp = anom["volume_price_decomposition"]
        assert anom["target_month"] == "2017-12"
        # 2016-12 仅 1 单，低于稳定期门槛，不应生成失真同比百分比
        assert anom["yoy_month"] is None
        assert anom["overview"]["yoy_gmv_pct"] is None
        assert "不具同比可比性" in anom["markdown_summary"]
        assert abs(vp["lmdi_residual_brl"]) < 1e-3
        assert vp["lmdi_volume_effect_brl"] + vp["lmdi_price_effect_brl"] == pytest.approx(
            vp["gmv_diff_brl"], abs=0.05
        )
        assert anom["region_drilldown"]["total_region_diff_brl"] == pytest.approx(
            anom["overview"]["mom_gmv_diff_brl"], abs=0.05
        )

        strat = dispatch_skill("merchant_strategy", con, export_report=False)
        sc = strat["traffic_simulation"]["scenarios"]
        assert (
            0
            < sc["conservative"]["incremental_gmv_brl"]
            < sc["base"]["incremental_gmv_brl"]
            < sc["optimistic"]["incremental_gmv_brl"]
        )
        assert (
            0
            < sc["conservative"]["on_time_rate_lift_pp"]
            < sc["base"]["on_time_rate_lift_pp"]
            < sc["optimistic"]["on_time_rate_lift_pp"]
        )
        assert len(strat["top_a_whitelist"]) == 15
        assert len(strat["top_c_risk_list"]) == 10

        rep = dispatch_skill("weekly_report", con, export_path=tmp_path / "real_weekly.md")
        assert rep["kpis"]["delivered_orders"] == 96478
        _assert_no_placeholders(rep["markdown_report"])
    finally:
        con.close()
