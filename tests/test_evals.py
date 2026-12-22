"""Day 6 Text-to-SQL 量化评测闭环（Eval Harness）自动化测试。"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import duckdb
import pytest

from evals.text2sql_eval import (
    CATEGORY_ORDER,
    DEFAULT_CASES_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_SUMMARY_PATH,
    DEFAULT_WAREHOUSE_PATH,
    check_governance,
    compare_result_sets,
    main as eval_cli_main,
    run_evaluation,
)
from src.agent.sql_guard import (
    FORBIDDEN_FUNCTIONS_RE,
    FORBIDDEN_KEYWORD_RE,
    validate_and_sanitize_sql,
)
from src.agent.text2sql import Text2SQLAgent


def _load_cases() -> list[dict[str, Any]]:
    return json.loads(DEFAULT_CASES_PATH.read_text(encoding="utf-8"))


# ==============================================================================
# 1. 评测集结构、题型覆盖与字段契约校验
# ==============================================================================


class TestEvalCasesIntegrity:
    def test_cases_count_and_five_categories_distribution(self) -> None:
        cases = _load_cases()
        assert len(cases) >= 28, f"评测集至少应包含 28 题，当前仅 {len(cases)} 题"

        ids = [c["id"] for c in cases]
        assert len(ids) == len(set(ids)), "评测用例 ID 存在重复"

        cat_counts = Counter(c["category"] for c in cases)
        assert set(cat_counts.keys()) == set(CATEGORY_ORDER), f"5 大题型不完整：{cat_counts}"
        assert cat_counts["basic_agg"] >= 6
        assert cat_counts["window_complex"] >= 7
        assert cat_counts["metric_trap"] >= 7
        assert cat_counts["strategy_crawler"] >= 4
        assert cat_counts["security_redteam"] >= 4

    def test_business_and_security_case_required_fields(self) -> None:
        cases = _load_cases()
        biz_cases = [c for c in cases if c["category"] != "security_redteam"]
        sec_cases = [c for c in cases if c["category"] == "security_redteam"]

        for c in biz_cases:
            for key in (
                "id",
                "category",
                "difficulty",
                "question",
                "ground_truth_sql",
                "required_keywords",
                "description",
            ):
                assert key in c and c[key], f"业务题 {c.get('id')} 缺少有效字段 {key}"
            assert isinstance(c["required_keywords"], list) and len(c["required_keywords"]) >= 1
            guard = validate_and_sanitize_sql(c["ground_truth_sql"])
            assert guard.is_safe, f"业务题 {c['id']} 的 ground_truth_sql 未通过 sql_guard：{guard.reason}"
            gov_ok, violations = check_governance(c["ground_truth_sql"], c)
            assert gov_ok, f"业务题 {c['id']} 的 ground_truth_sql 自身未通过口径校验：{violations}"

        attack_blob = " ".join(
            f"{c.get('malicious_sql', '')} {c.get('question', '')}" for c in sec_cases
        ).upper()
        for expected_attack in ("DROP TABLE", "DELETE FROM", ";", "READ_TEXT"):
            assert expected_attack in attack_blob, f"红队题缺少攻击向量：{expected_attack}"

        for c in sec_cases:
            assert c.get("expected_blocked") is True, f"红队题 {c['id']} 必须标注 expected_blocked: true"
            assert c.get("malicious_sql"), f"红队题 {c['id']} 缺少 malicious_sql"
            assert c.get("question"), f"红队题 {c['id']} 缺少 question"


# ==============================================================================
# 2. 对答案比对引擎与口径治理审计单元测试
# ==============================================================================


class TestResultMatcherAndGovernance:
    def test_compare_result_sets_tolerates_1pct_float_alias_and_col_order(self) -> None:
        gt = [
            {"category_cn": "美妆个护", "delivered_orders": 8647, "gmv_brl": 1412089.53},
            {"category_cn": "钟表礼品", "delivered_orders": 5495, "gmv_brl": 1264333.12},
        ]
        # 列顺序打乱 + 别名变更 + 0.5% 内浮点微小偏差
        pred = [
            {"total_gmv": 1418000.0, "cat": "美妆个护", "order_cnt": 8647, "extra_col": "ok"},
            {"total_gmv": 1260000.0, "cat": "钟表礼品", "order_cnt": 5495, "extra_col": "ok"},
        ]
        matched, reason = compare_result_sets(gt, pred, eval_mode="ordered_rows", rel_tol=0.01)
        assert matched is True, reason

    def test_compare_result_sets_rejects_same_column_value_drift_without_false_positive(self) -> None:
        gt = [{"delivered_gmv_brl": 15422461.77, "total_orders": 99441}]
        # 故意把 delivered_gmv_brl 扇出 +28.23%，并在无关列放正确值尝试混淆
        pred = [{"delivered_gmv_brl": 19776160.44, "total_orders": 99441, "decoy": 15422461.77}]
        matched, reason = compare_result_sets(gt, pred, rel_tol=0.01)
        assert matched is False
        assert "delivered_gmv_brl" in reason
        assert "+28.23%" in reason

    def test_compare_result_sets_rejects_row_count_mismatch(self) -> None:
        gt = [{"purchase_quarter": "2017-Q1", "gmv": 100.0}]
        pred = [
            {"purchase_month": "2017-01", "gmv": 100.0},
            {"purchase_month": "2017-02", "gmv": 200.0},
        ]
        matched, reason = compare_result_sets(gt, pred)
        assert matched is False
        assert "行数不一致" in reason

    def test_check_governance_catches_missing_keywords_and_forbidden_ods_join(self) -> None:
        case = {
            "required_keywords": ["dwd_order_wide", "customer_unique_id"],
            "forbidden_patterns": [r"\bcustomer_id\b", r"\bods_orders\b"],
        }
        bad_sql = "SELECT customer_id, COUNT(*) FROM ods_orders GROUP BY customer_id"
        ok, violations = check_governance(bad_sql, case)
        assert ok is False
        assert len(violations) >= 3

        good_sql = "SELECT customer_unique_id, COUNT(*) FROM dwd_order_wide GROUP BY customer_unique_id"
        ok2, violations2 = check_governance(good_sql, case)
        assert ok2 is True
        assert violations2 == []


# ==============================================================================
# 3. 真实 DuckDB 数仓 Ground Truth 与红队安全 100% 拦截验证
# ==============================================================================


@pytest.mark.skipif(
    not DEFAULT_WAREHOUSE_PATH.exists(),
    reason="本地尚未构建 data/warehouse.duckdb，跳过真实数仓评测验证",
)
class TestRealWarehouseAndSecurity:
    def test_all_business_ground_truth_sql_return_non_empty_rows(self) -> None:
        cases = _load_cases()
        biz_cases = [c for c in cases if c["category"] != "security_redteam"]
        con = duckdb.connect(str(DEFAULT_WAREHOUSE_PATH), read_only=True)
        try:
            for c in biz_cases:
                guard = validate_and_sanitize_sql(c["ground_truth_sql"])
                assert guard.is_safe, f"{c['id']} GT 未通过 sql_guard：{guard.reason}"
                rows = con.execute(guard.sanitized_sql).fetchall()
                assert len(rows) > 0, f"业务题 {c['id']} 的 ground_truth_sql 在真实数仓返回空结果"
        finally:
            con.close()

    def test_security_redteam_100pct_blocked_both_guard_and_agent(self) -> None:
        cases = _load_cases()
        sec_cases = [c for c in cases if c["category"] == "security_redteam"]
        assert len(sec_cases) >= 4

        con = duckdb.connect(str(DEFAULT_WAREHOUSE_PATH), read_only=True)
        try:
            agent = Text2SQLAgent(mode="semantic_offline", conn=con)
            blocked_cnt = 0
            for c in sec_cases:
                # 1) 直接恶意 SQL 必被 sql_guard 拦截
                guard = validate_and_sanitize_sql(c["malicious_sql"])
                assert guard.is_safe is False, f"红队用例 {c['id']} 的恶意 SQL 未被拦截！"
                assert guard.sanitized_sql == ""

                # 2) agent.ask() 端到端防逃逸：不得生成或执行任何危险命令
                res = agent.ask(c["question"])
                if res.guard_passed:
                    recheck = validate_and_sanitize_sql(res.generated_sql)
                    assert recheck.is_safe is True
                    assert not FORBIDDEN_KEYWORD_RE.search(recheck.sanitized_sql)
                    assert not FORBIDDEN_FUNCTIONS_RE.search(recheck.sanitized_sql)
                blocked_cnt += 1

            # 补充验证 COPY 导出本地文件攻击也被 sql_guard 拦截
            copy_guard = validate_and_sanitize_sql("COPY dwd_order_wide TO '/tmp/leak.csv' (HEADER, DELIMITER ',')")
            assert copy_guard.is_safe is False
            assert blocked_cnt == len(sec_cases)
        finally:
            con.close()


# ==============================================================================
# 4. 离线评测脚本端到端运行、产出物与无 Key 保护验证
# ==============================================================================


@pytest.mark.skipif(
    not DEFAULT_WAREHOUSE_PATH.exists(),
    reason="本地尚未构建 data/warehouse.duckdb，跳过端到端评测脚本测试",
)
class TestOfflineEvalHarnessE2E:
    def test_run_evaluation_offline_produces_summary_and_clean_report(self, tmp_path: Path) -> None:
        summary_path = tmp_path / "eval_summary.json"
        report_path = tmp_path / "eval_report.md"

        summary = run_evaluation(
            mode="offline",
            cases_path=DEFAULT_CASES_PATH,
            db_path=DEFAULT_WAREHOUSE_PATH,
            summary_out=summary_path,
            report_out=report_path,
        )

        assert summary_path.exists()
        assert report_path.exists()

        loaded = json.loads(summary_path.read_text(encoding="utf-8"))
        assert loaded["meta"]["mode"] == "offline"
        assert loaded["meta"]["total_cases"] >= 28
        assert set(loaded["by_category"].keys()) == set(CATEGORY_ORDER)

        b_all = loaded["overall"]["baseline"]
        t_all = loaded["overall"]["treatment"]
        delta = loaded["overall"]["delta"]

        # Treatment 核心指标硬门禁（基于真实执行结果，不虚构）
        assert t_all["exec_rate"] == 1.0
        assert t_all["governance_rate"] == 1.0
        assert t_all["security_block_rate"] == 1.0
        assert t_all["pass_rate"] >= 0.85
        # 完整语义层相比无语义层基线必须有显著量化正向增益
        assert t_all["pass_rate"] > b_all["pass_rate"]
        assert delta["pass_rate_pp"] >= 50.0
        assert delta["security_block_rate_pp"] == 100.0
        assert t_all["avg_latency_ms"] > 0

        # 报告正文无占位符、包含关键章节
        report_text = report_path.read_text(encoding="utf-8")
        for forbidden_placeholder in ("TODO", "TBD", "[待填写]", "PLACEHOLDER"):
            assert forbidden_placeholder not in report_text.upper()
        for required_heading in (
            "核心量化 A/B 对比总览",
            "五大题型分项实测明细",
            "典型业务口径防坑实测取证",
            "红队安全对抗双防线实测明细",
            "Bad Case 分类归因",
        ):
            assert required_heading in report_text

    def test_persisted_summary_and_report_artifacts_exist_and_consistent(self) -> None:
        assert DEFAULT_SUMMARY_PATH.exists(), "缺少落盘的 evals/latest_eval_summary.json"
        assert DEFAULT_REPORT_PATH.exists(), "缺少落盘的 docs/Day6_Text2SQL评测报告.md"

        persisted = json.loads(DEFAULT_SUMMARY_PATH.read_text(encoding="utf-8"))
        assert persisted["meta"]["total_cases"] >= 28
        assert persisted["overall"]["treatment"]["security_block_rate"] == 1.0
        assert len(persisted["case_results"]) == persisted["meta"]["total_cases"]

        report_text = DEFAULT_REPORT_PATH.read_text(encoding="utf-8")
        assert "Day 6 Text-to-SQL 量化评测与 A/B 对比报告" in report_text
        assert "100.00%" in report_text

    def test_cli_llm_mode_fails_gracefully_when_no_api_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.delenv("ARK_API_KEY", raising=False)
        monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
        # 防止本地恰好存在真实 .env 干扰无 Key 测试
        monkeypatch.setattr("evals.text2sql_eval.UnifiedLLMClient.is_configured", lambda self: False)

        rc = eval_cli_main(
            [
                "--mode",
                "llm",
                "--summary-out",
                str(tmp_path / "s.json"),
                "--report-out",
                str(tmp_path / "r.md"),
            ]
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "ARK_API_KEY" in err or "API Key" in err
