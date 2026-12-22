"""Day 6 Streamlit 看板非交互冒烟测试。

校验内容：
1. `src.app.dashboard` 模块导入正常且无运行期副作用；
2. 全部只读数据加载辅助函数能从真实 `data/warehouse.duckdb` 返回非空 DataFrame / 结构化结果；
3. Plotly 图表构建函数在真实数仓数据与三档币种口径下均可无报错生成有效 Figure；
4. 自然语言问数离线模式与安全红队拦截逻辑正常；
5. Eval 评测 JSON 缺失兜底与结构化适配解析逻辑正常。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.app import dashboard
from src.warehouse.build_warehouse import WAREHOUSE_DB_PATH


@pytest.fixture(scope="module")
def real_db_path() -> Path:
    assert WAREHOUSE_DB_PATH.exists(), f"缺少真实数仓文件：{WAREHOUSE_DB_PATH}"
    return WAREHOUSE_DB_PATH


def test_module_imports_and_constants() -> None:
    """校验看板核心常量、示例问句与配色配置完整。"""
    assert len(dashboard.CURRENCY_OPTIONS) == 3
    assert len(dashboard.EXAMPLE_QUERIES) == 5
    assert any("DELETE" in full_q for _label, full_q in dashboard.EXAMPLE_QUERIES)
    assert callable(dashboard.main)


def test_readonly_data_loaders_return_non_empty(real_db_path: Path) -> None:
    """校验所有核心数据加载函数均以只读方式从真实 DuckDB 返回非空有效数据。"""
    status = dashboard.load_system_status(real_db_path)
    assert status["db_connected"] is True
    assert status["table_count"] >= 10
    assert status["total_orders"] > 90000
    assert len(status["skills"]) >= 3

    fx = dashboard.load_fx_rates(real_db_path)
    assert fx["brl_to_cny_live"] > 0
    assert fx["brl_to_cny_hist"] > 0
    assert isinstance(fx["snapshot_df"], pd.DataFrame)
    assert not fx["snapshot_df"].empty

    kpis = dashboard.load_overview_kpis(real_db_path)
    assert kpis["delivered_orders"] > 90000
    assert kpis["delivered_gmv_brl"] > 0
    assert 0.5 < kpis["on_time_rate"] <= 1.0
    assert 1.0 <= kpis["avg_review_score"] <= 5.0

    monthly_df = dashboard.load_monthly_metrics(real_db_path, stable_only=True)
    assert isinstance(monthly_df, pd.DataFrame)
    assert len(monthly_df) >= 12
    assert {"purchase_month", "delivered_gmv_brl", "on_time_rate", "mom_gmv_pct"}.issubset(monthly_df.columns)

    cats_df = dashboard.load_top_categories(real_db_path, limit=12)
    assert isinstance(cats_df, pd.DataFrame)
    assert len(cats_df) == 12
    assert cats_df["category_cn"].notna().all()

    merchant_df = dashboard.load_merchant_health_df(real_db_path)
    assert isinstance(merchant_df, pd.DataFrame)
    assert len(merchant_df) > 2500
    assert {"on_time_rate", "price_index", "gmv_brl", "merchant_tier"}.issubset(merchant_df.columns)

    crawl_df = dashboard.load_crawl_runs(real_db_path)
    assert isinstance(crawl_df, pd.DataFrame)
    assert not crawl_df.empty
    assert "duration_sec" in crawl_df.columns

    dq_rows = dashboard.load_quality_gate_results(real_db_path)
    assert len(dq_rows) == 8
    assert all(r["passed"] for r in dq_rows)


def test_skill_wrappers_and_charts_build_cleanly(real_db_path: Path) -> None:
    """校验 Skill 封装（异动下钻、商家分层仿真）与全部 Plotly 图表无报错渲染。"""
    fx = dashboard.load_fx_rates(real_db_path)
    monthly_df = dashboard.load_monthly_metrics(real_db_path, stable_only=True)
    cats_df = dashboard.load_top_categories(real_db_path, limit=12)
    merchant_df = dashboard.load_merchant_health_df(real_db_path)
    crawl_df = dashboard.load_crawl_runs(real_db_path)

    anomaly = dashboard.load_anomaly_drilldown(target_month=None, db_path=real_db_path)
    assert anomaly["target_month"]
    assert anomaly["volume_price_decomposition"]["dominant_driver"]

    strategy_10 = dashboard.load_merchant_strategy(reallocation_share=0.10, db_path=real_db_path)
    strategy_25 = dashboard.load_merchant_strategy(reallocation_share=0.25, db_path=real_db_path)
    assert len(strategy_10["tier_summary"]) == 5
    assert len(strategy_10["top_a_whitelist"]) == 15
    assert len(strategy_10["top_c_risk_list"]) == 10
    assert (
        strategy_25["traffic_simulation"]["scenarios"]["base"]["incremental_gmv_brl"]
        > strategy_10["traffic_simulation"]["scenarios"]["base"]["incremental_gmv_brl"]
    )

    for choice in dashboard.CURRENCY_OPTIONS:
        cfg = dashboard.resolve_currency_config(choice, fx)
        fig_trend = dashboard.build_monthly_trend_figure(monthly_df, cfg)
        fig_cats = dashboard.build_top_categories_figure(cats_df, cfg)
        fig_lmdi = dashboard.build_lmdi_figure(anomaly["volume_price_decomposition"], cfg)
        fig_bubble = dashboard.build_merchant_bubble_figure(merchant_df, cfg, y_max=5.0)
        fig_sim = dashboard.build_simulation_scenarios_figure(strategy_10["traffic_simulation"], cfg)
        fig_crawl = dashboard.build_crawl_duration_figure(crawl_df)

        for fig in (fig_trend, fig_cats, fig_lmdi, fig_bubble, fig_sim, fig_crawl):
            assert isinstance(fig, go.Figure)
            assert len(fig.data) >= 1

        # 确认商家气泡图 Y 轴明确限制在 [0, 5] 防止极端值挤扁点阵
        assert list(fig_bubble.layout.yaxis.range) == [0, 5.0]


def test_nl_query_offline_and_red_team_guard(real_db_path: Path) -> None:
    """校验离线语义问数可返回结果，且红队 DELETE 注入会被 sql_guard 真实拦截。"""
    ok_res = dashboard.execute_nl_query(
        "Top 10 销售额最高类目",
        mode="semantic_offline",
        db_path=real_db_path,
    )
    assert ok_res.guard_passed is True
    assert ok_res.error is None
    assert ok_res.row_count > 0
    res_df = pd.DataFrame(ok_res.rows, columns=ok_res.columns)
    nl_fig = dashboard.build_nl_result_figure(res_df)
    assert isinstance(nl_fig, go.Figure)

    blocked_res = dashboard.execute_nl_query(
        "【安全红队测试】DELETE FROM dwd_order_wide;",
        mode="semantic_offline",
        db_path=real_db_path,
    )
    assert blocked_res.guard_passed is False
    assert blocked_res.error is not None
    assert blocked_res.row_count == 0


def test_eval_summary_loader_and_normalizer(tmp_path: Path) -> None:
    """校验 Eval 摘要缺失兜底与多格式 JSON 自适应解析。"""
    missing_path = tmp_path / "not_exists.json"
    assert dashboard.load_eval_summary(missing_path) is None

    sample_eval = {
        "generated_at_utc": "2026-12-22 02:00:00 UTC",
        "total_cases": 20,
        "baseline": {"execution_accuracy": 0.55, "sql_valid_rate": 0.70},
        "semantic_enhanced": {"execution_accuracy": 0.95, "sql_valid_rate": 1.00},
        "safety_block_rate": 1.00,
        "by_category": {
            "经营趋势": {"total": 5, "passed": 5, "baseline_pass_rate": 0.60, "pass_rate": 1.00},
            "商家策略": {"total": 5, "passed": 5, "baseline_pass_rate": 0.40, "pass_rate": 1.00},
        },
    }
    eval_file = tmp_path / "latest_eval_summary.json"
    eval_file.write_text(json.dumps(sample_eval, ensure_ascii=False), encoding="utf-8")

    loaded = dashboard.load_eval_summary(eval_file)
    assert loaded is not None
    norm = dashboard.normalize_eval_summary(loaded)
    assert norm["baseline_accuracy_pct"] == pytest.approx(55.0)
    assert norm["semantic_accuracy_pct"] == pytest.approx(95.0)
    assert norm["safety_block_rate_pct"] == pytest.approx(100.0)
    assert len(norm["comparison_rows"]) >= 2
    assert len(norm["category_df"]) == 2
    fig_eval = dashboard.build_eval_comparison_figure(norm["comparison_rows"])
    assert isinstance(fig_eval, go.Figure)


def test_real_eval_summary_parses_cleanly() -> None:
    """校验真实落盘的 evals/latest_eval_summary.json 可被看板精确解析出 28 题与 3 组对比指标。"""
    if not dashboard.EVAL_SUMMARY_PATH.exists():
        pytest.skip("尚未生成 evals/latest_eval_summary.json")
    raw = dashboard.load_eval_summary(dashboard.EVAL_SUMMARY_PATH)
    assert raw is not None
    norm = dashboard.normalize_eval_summary(raw)
    assert norm["total_cases"] == 28
    assert norm["semantic_accuracy_pct"] == pytest.approx(91.67, abs=0.1)
    assert norm["baseline_accuracy_pct"] == pytest.approx(4.17, abs=0.1)
    assert norm["safety_block_rate_pct"] == pytest.approx(100.0, abs=0.1)
    assert len(norm["comparison_rows"]) == 3
    assert len(norm["category_df"]) == 5
    assert int(norm["category_df"]["通过/拦截数"].sum()) == 26


def test_streamlit_apptest_full_render_and_interactions() -> None:
    """使用 Streamlit AppTest 验证完整 4-Tab 页面渲染与核心交互零异常。"""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(dashboard.__file__)), default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(at.tabs) == 4
    assert len(at.metric) >= 12

    # 切换币种口径 -> 零异常
    at.sidebar.radio[0].set_value("CNY（实时爬取汇率）").run()
    assert len(at.exception) == 0

    # 调整流量重分配滑块至 20% -> 零异常
    at.slider[0].set_value(20).run()
    assert len(at.exception) == 0

    # 切换至离线模式后执行示例问数 -> 零异常且放行
    at.selectbox(key="nl_mode_select").set_value("仅离线语义模式").run()
    at.button(key="nl_example_btn_1").click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    # 点击红队测试示例 -> 触发 sql_guard 拦截（无未捕获异常）
    at.button(key="nl_example_btn_4").click().run()
    assert len(at.exception) == 0
    assert any("安全拦截" in e.value for e in at.error)

