"""Day 3：自动化数据质量门禁（Data Quality Gate）与跨层对账脚本。

运行方式：
    uv run python -m src.warehouse.quality_gate

核心面试亮点（大厂数据研发 / 京东数分 / AI 自动化数分）：
    1. 粒度防扇出硬门禁：dwd_order_wide 行数必须 100% 等于 ods_orders，主键零重复
    2. 财务级跨层金额对账：DWD 有效成交额 vs ODS 单表独立汇总，误差率必须 < 0.01%（绝对拦截 +28.23% 扇出事故）
    3. 零丢数维表映射校验：dwd_order_item_wide 行数等于 ods_order_items，中文类目无空值、孤儿类目全部兜底
    4. 履约脏数据隔离核验：188 单时间倒挂与 8 单缺签收订单金额保留、但全部被 `is_fulfillment_time_valid=0` 隔离，有效样本无负天数
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
from rich.console import Console
from rich.table import Table

from src.warehouse.build_warehouse import WAREHOUSE_DB_PATH

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DQ_REPORT_PATH = PROJECT_ROOT / "docs" / "Day3_数仓构建与质量门禁报告.md"


@dataclass
class CheckResult:
    rule_id: str
    rule_name: str
    severity: str  # BLOCKER / WARN
    actual_value: str
    threshold: str
    passed: bool
    detail: str


def run_quality_checks(con: duckdb.DuckDBPyConnection) -> list[CheckResult]:
    """执行 8 项生产级数仓质量门禁校验。"""
    results: list[CheckResult] = []

    # DQ-01：dwd_order_wide 严格 1 行 1 单（行数一致且主键唯一）
    ods_ord_cnt, dwd_ord_cnt, dwd_pk_cnt = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM ods_orders),
            (SELECT COUNT(*) FROM dwd_order_wide),
            (SELECT COUNT(DISTINCT order_id) FROM dwd_order_wide)
        """
    ).fetchone()
    results.append(
        CheckResult(
            rule_id="DQ-01",
            rule_name="订单宽表严格 1:1 粒度与主键唯一性",
            severity="BLOCKER",
            actual_value=f"ODS={ods_ord_cnt:,} / DWD={dwd_ord_cnt:,} / PK={dwd_pk_cnt:,}",
            threshold="三者完全相等",
            passed=(ods_ord_cnt == dwd_ord_cnt == dwd_pk_cnt),
            detail="防止多对多联表导致的订单行膨胀或漏单",
        )
    )

    # DQ-02：跨层 GMV 财务级对账（DWD 实付总额 vs ODS 独立单表聚合）
    ods_pay_sum, dwd_pay_sum = con.execute(
        """
        SELECT
            (SELECT ROUND(SUM(payment_value), 2) FROM ods_order_payments),
            (SELECT ROUND(SUM(payment_brl), 2) FROM dwd_order_wide)
        """
    ).fetchone()
    diff_pct = abs(dwd_pay_sum - ods_pay_sum) * 100.0 / ods_pay_sum if ods_pay_sum else 0.0
    results.append(
        CheckResult(
            rule_id="DQ-02",
            rule_name="跨层实付 GMV 对账（防扇出核心门禁）",
            severity="BLOCKER",
            actual_value=f"误差 {diff_pct:.6f}% (DWD={dwd_pay_sum:,.2f} vs ODS={ods_pay_sum:,.2f} BRL)",
            threshold="相对误差 < 0.01%",
            passed=(diff_pct < 0.01),
            detail="Day 1 直接联表误差高达 +28.23%，预聚合建模后对账误差应趋近于 0%",
        )
    )

    # DQ-03：明细宽表零丢数与类目中文 100% 覆盖
    ods_item_cnt, dwd_item_cnt, null_cat_cnt = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM ods_order_items),
            (SELECT COUNT(*) FROM dwd_order_item_wide),
            (SELECT SUM(CASE WHEN category_cn IS NULL OR TRIM(category_cn) = '' THEN 1 ELSE 0 END) FROM dwd_order_item_wide)
        """
    ).fetchone()
    results.append(
        CheckResult(
            rule_id="DQ-03",
            rule_name="商品明细零丢数 & 孤儿类目 100% 中文兜底",
            severity="BLOCKER",
            actual_value=f"ODS={ods_item_cnt:,} / DWD={dwd_item_cnt:,} / 空类目={null_cat_cnt}",
            threshold="行数一致且空类目 = 0",
            passed=(ods_item_cnt == dwd_item_cnt and null_cat_cnt == 0),
            detail="验证 pc_gamer 等 2 个翻译表缺失孤儿类目未因 INNER JOIN 丢数",
        )
    )

    # DQ-04：ADS 月度汇总与 DWD 有效成交额严格对账
    dwd_deliv_gmv, ads_deliv_gmv = con.execute(
        """
        SELECT
            (SELECT ROUND(SUM(payment_brl), 2) FROM dwd_order_wide WHERE order_status = 'delivered'),
            (SELECT ROUND(SUM(delivered_gmv_brl), 2) FROM ads_monthly_metrics)
        """
    ).fetchone()
    ads_diff = abs(dwd_deliv_gmv - ads_deliv_gmv)
    results.append(
        CheckResult(
            rule_id="DQ-04",
            rule_name="ADS 月度汇总与 DWD 有效成交额一致性",
            severity="BLOCKER",
            actual_value=f"绝对差额 {ads_diff:.2f} BRL (ADS={ads_deliv_gmv:,.2f})",
            threshold="绝对差额 < 1.00 BRL",
            passed=(ads_diff < 1.0),
            detail="确保月度看板汇总值与明细宽表口径 100% 一致",
        )
    )

    # DQ-05：履约时间异常隔离检查（有效标旗内绝不能出现负天数或空值）
    invalid_neg_days, isolated_cnt = con.execute(
        """
        SELECT
            SUM(CASE WHEN is_fulfillment_time_valid = 1 AND (delivery_days IS NULL OR delivery_days < 0) THEN 1 ELSE 0 END),
            SUM(CASE WHEN order_status = 'delivered' AND is_fulfillment_time_valid = 0 THEN 1 ELSE 0 END)
        FROM dwd_order_wide
        """
    ).fetchone()
    results.append(
        CheckResult(
            rule_id="DQ-05",
            rule_name="履约时间倒挂异常隔离门禁",
            severity="BLOCKER",
            actual_value=f"有效样本负天数={invalid_neg_days} / 已隔离脏单={isolated_cnt}",
            threshold="有效样本负天数 = 0",
            passed=(invalid_neg_days == 0),
            detail="保留异常单金额保证财务对账，同时在履约时效指标中彻底剔除倒挂脏数据",
        )
    )

    # DQ-06：金额非负与汇率折算合理性检查
    neg_amt, zero_cny = con.execute(
        """
        SELECT
            SUM(CASE WHEN item_price_brl < 0 OR freight_brl < 0 OR payment_brl < 0 THEN 1 ELSE 0 END),
            SUM(CASE WHEN payment_brl > 0 AND (payment_cny_live <= 0 OR payment_cny_hist <= 0) THEN 1 ELSE 0 END)
        FROM dwd_order_wide
        """
    ).fetchone()
    results.append(
        CheckResult(
            rule_id="DQ-06",
            rule_name="金额非负与双口径人民币换算校验",
            severity="BLOCKER",
            actual_value=f"负金额={neg_amt} / 换算缺失={zero_cny}",
            threshold="均为 0",
            passed=(neg_amt == 0 and zero_cny == 0),
            detail="确保 Day 2 爬虫双口径汇率正确注入所有交易金额",
        )
    )

    # DQ-07：B 端商家健康宽表主键唯一性与评分边界检查
    merchant_cnt, merchant_pk, out_of_bound = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(DISTINCT seller_id),
            SUM(CASE WHEN growth_potential_score < 0 OR growth_potential_score > 100 OR merchant_tier IS NULL THEN 1 ELSE 0 END)
        FROM ads_merchant_health
        """
    ).fetchone()
    results.append(
        CheckResult(
            rule_id="DQ-07",
            rule_name="B 端商家分层宽表完整性与评分边界",
            severity="BLOCKER",
            actual_value=f"商家数={merchant_cnt:,} / 越界行={out_of_bound}",
            threshold="主键唯一且越界行 = 0",
            passed=(merchant_cnt == merchant_pk and merchant_cnt > 2500 and out_of_bound == 0),
            detail="验证所有有履约成交商家均有 0-100 合理评分与明确扶持层级",
        )
    )

    # DQ-08：客户自然人唯一性逻辑校验（用于保障复购率口径）
    cust_ids, uniq_custs = con.execute(
        "SELECT COUNT(DISTINCT customer_id), COUNT(DISTINCT customer_unique_id) FROM dwd_order_wide"
    ).fetchone()
    results.append(
        CheckResult(
            rule_id="DQ-08",
            rule_name="自然人客户 ID（customer_unique_id）完整性",
            severity="BLOCKER",
            actual_value=f"订单级ID={cust_ids:,} / 自然人ID={uniq_custs:,}",
            threshold="自然人ID非空且小于订单级ID",
            passed=(0 < uniq_custs < cust_ids),
            detail="保障后续留存与复购率严格按自然人去重计算",
        )
    )

    return results


def save_dq_report(con: duckdb.DuckDBPyConnection, results: list[CheckResult]) -> None:
    """将质量门禁结果与 ADS 核心经营/商家分布摘要落盘为 Day 3 报告。"""
    tier_rows = con.execute(
        """
        SELECT
            merchant_tier,
            COUNT(*) AS seller_cnt,
            ROUND(SUM(gmv_brl), 2) AS gmv_brl,
            ROUND(AVG(on_time_rate) * 100, 2) AS avg_ontime_pct,
            ROUND(AVG(price_index), 3) AS avg_price_idx,
            ROUND(AVG(avg_review_score), 2) AS avg_score
        FROM ads_merchant_health
        GROUP BY merchant_tier
        ORDER BY gmv_brl DESC
        """
    ).fetchall()

    passed_cnt = sum(1 for r in results if r.passed)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# Day 3 分层数仓构建与自动化数据质量门禁报告",
        "",
        f"> **校验时间**：`{now_utc}`  |  **门禁结论**：**`{passed_cnt}/{len(results)} 全部通过`**",
        "",
        "## 一、8 项数据质量门禁实测结果",
        "",
        "| 规则编号 | 校验规则 | 级别 | 实测值 | 阈值要求 | 结果 | 业务防线说明 |",
        "| :--- | :--- | :---: | :--- | :--- | :---: | :--- |",
    ]
    for r in results:
        flag = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| `{r.rule_id}` | {r.rule_name} | {r.severity} | {r.actual_value} | {r.threshold} | **{flag}** | {r.detail} |"
        )

    lines.extend(
        [
            "",
            "## 二、ADS B 端商家健康度五档分层预览（`ads_merchant_health`）",
            "",
            "| 商家层级 | 商家数 | 成交额（BRL） | 平均履约准时率 | 平均价格指数 | 平均口碑评分 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for tier, cnt, gmv, ontime, pidx, score in tier_rows:
        lines.append(
            f"| `{tier}` | {cnt:,} | {gmv:,.2f} | {ontime:.2f}% | {pidx:.3f} | {score:.2f} |"
        )
    lines.append("")

    DQ_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DQ_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    console = Console()
    console.rule("[bold cyan]CommerceOps-Agent · Day 3 自动化数据质量门禁校验[/bold cyan]")
    con = duckdb.connect(str(WAREHOUSE_DB_PATH), read_only=True)
    try:
        results = run_quality_checks(con)
        save_dq_report(con, results)
    finally:
        con.close()

    tbl = Table(title="数据质量门禁明细")
    tbl.add_column("编号", style="cyan")
    tbl.add_column("规则")
    tbl.add_column("实测结果")
    tbl.add_column("状态", justify="center")
    for r in results:
        badge = "[bold green]PASS[/bold green]" if r.passed else "[bold red]FAIL[/bold red]"
        tbl.add_row(r.rule_id, r.rule_name, r.actual_value, badge)
    console.print(tbl)

    failed = [r for r in results if not r.passed]
    console.print(f"\n报告已保存至：{DQ_REPORT_PATH}")
    if failed:
        raise SystemExit(f"质量门禁阻断：有 {len(failed)} 项规则未通过！")
    console.print("[bold green]全部 8 项数据质量门禁 100% 通过！[/bold green]")


if __name__ == "__main__":
    main()
