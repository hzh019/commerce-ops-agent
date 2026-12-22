"""Day 3 分层数仓与数据质量门禁回归测试。"""

from __future__ import annotations

import duckdb
import pytest

from src.warehouse.build_warehouse import WAREHOUSE_DB_PATH
from src.warehouse.quality_gate import run_quality_checks

pytestmark = pytest.mark.skipif(
    not WAREHOUSE_DB_PATH.exists(),
    reason="尚未构建本地数仓 warehouse.duckdb",
)


def test_all_eight_quality_gates_pass() -> None:
    con = duckdb.connect(str(WAREHOUSE_DB_PATH), read_only=True)
    try:
        results = run_quality_checks(con)
    finally:
        con.close()
    assert len(results) == 8
    failed = [r for r in results if not r.passed]
    assert failed == [], f"存在未通过的质量门禁：{failed}"


def test_orphan_categories_mapped_to_chinese() -> None:
    con = duckdb.connect(str(WAREHOUSE_DB_PATH), read_only=True)
    try:
        rows = con.execute(
            """
            SELECT DISTINCT category_pt, category_cn
            FROM dwd_order_item_wide
            WHERE category_pt IN ('pc_gamer', 'portateis_cozinha_e_preparadores_de_alimentos')
            """
        ).fetchall()
    finally:
        con.close()
    mapping = dict(rows)
    assert mapping.get("pc_gamer") == "游戏电脑"
    assert mapping.get("portateis_cozinha_e_preparadores_de_alimentos") == "便携厨电"
