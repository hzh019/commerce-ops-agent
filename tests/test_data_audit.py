"""Day 1 数据体检模块核心回归测试。"""

from __future__ import annotations

import duckdb
import pytest

from src.warehouse.data_audit import (
    RAW_OLIST_DIR,
    audit_alignment_and_fulfillment,
    audit_fanout_trap,
    audit_table_profiles,
    register_raw_views,
)

pytestmark = pytest.mark.skipif(
    not (RAW_OLIST_DIR / "olist_orders_dataset.csv").exists(),
    reason="尚未下载 Olist 原始数据",
)


@pytest.fixture(scope="module")
def olist_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    register_raw_views(con, RAW_OLIST_DIR)
    yield con
    con.close()


def test_all_nine_tables_loaded(olist_con: duckdb.DuckDBPyConnection) -> None:
    profiles = audit_table_profiles(olist_con)
    assert len(profiles) == 9
    row_map = {p["name"]: p["rows"] for p in profiles}
    assert row_map["orders"] > 90_000
    assert row_map["order_items"] > 100_000
    assert row_map["sellers"] > 3_000


def test_fanout_inflation_is_detected(olist_con: duckdb.DuckDBPyConnection) -> None:
    res = audit_fanout_trap(olist_con)
    # 实测直接 3 表 JOIN 一定会产生正向扇出虚增
    assert res["naive_payment_gmv"] > res["true_payment_gmv"]
    assert res["payment_inflation_pct"] > 0
    # customer_id 数量应大于真实自然人 customer_unique_id（存在复购）
    assert res["total_customer_ids"] > res["unique_customers"]


def test_unmapped_categories_and_late_rate(olist_con: duckdb.DuckDBPyConnection) -> None:
    res = audit_alignment_and_fulfillment(olist_con)
    assert len(res["unmapped_categories"]) >= 1
    assert 0 < res["late_rate_pct"] < 50
