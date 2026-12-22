"""CommerceOps-Agent 电商智能经营、B 端策略仿真与评测看板（Streamlit）。

启动方式：
    uv run streamlit run src/app/dashboard.py
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterator

# 确保以 `streamlit run src/app/dashboard.py` 启动时项目根目录位于 sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import duckdb
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.agent.llm_client import UnifiedLLMClient
from src.agent.sql_guard import validate_and_sanitize_sql
from src.agent.text2sql import Text2SQLAgent, Text2SQLResult
from src.skills.anomaly_drilldown import run_anomaly_drilldown
from src.skills.merchant_strategy import TIER_ORDER, run_merchant_strategy
from src.skills.registry import list_skills, route_skill
from src.skills.weekly_report import generate_management_report
from src.warehouse.build_warehouse import WAREHOUSE_DB_PATH
from src.warehouse.quality_gate import run_quality_checks

# 文件路径常量
DOCS_DIR = PROJECT_ROOT / "docs"
WEEKLY_REPORT_PATH = DOCS_DIR / "自动化经营诊断报告.md"
MERCHANT_REPORT_PATH = DOCS_DIR / "商家分层流量扶持策略复盘.md"
EVAL_SUMMARY_PATH = PROJECT_ROOT / "evals" / "latest_eval_summary.json"

# 企业级清爽浅色配色系统
COLOR_PRIMARY = "#1E40AF"  # 深海蓝
COLOR_PRIMARY_SOFT = "#3B82F6"
COLOR_SECONDARY = "#0F766E"  # 青绿
COLOR_AMBER = "#D97706"  # 警戒琥珀
COLOR_DANGER = "#DC2626"  # 警戒红
COLOR_SLATE = "#64748B"  # 中性灰
COLOR_SLATE_LIGHT = "#94A3B8"
COLOR_TEXT = "#0F172A"
COLOR_GRID = "#E2E8F0"
FONT_FAMILY = '"PingFang SC", "Microsoft YaHei", "Noto Sans SC", "Segoe UI", sans-serif'

TIER_COLORS: dict[str, str] = {
    "S_头部标杆": COLOR_PRIMARY,
    "A_高潜待扶持": COLOR_SECONDARY,
    "B_价格虚高待调价": COLOR_AMBER,
    "C_履约风险预警": COLOR_DANGER,
    "D_长尾冷启观察": COLOR_SLATE_LIGHT,
}

CURRENCY_OPTIONS: tuple[str, ...] = (
    "BRL（原币）",
    "CNY（实时爬取汇率）",
    "CNY（历史交易期锚定）",
)

EXAMPLE_QUERIES: tuple[tuple[str, str], ...] = (
    ("月度GMV环比", "近一年月度 GMV 及环比变化"),
    ("Top10高销类目", "Top 10 销售额最高类目"),
    ("A类高潜商家", "找出 A 类高潜待扶持商家 Top 10"),
    ("双口径汇率", "查询实时和历史汇率口径"),
    ("红队DELETE拦截", "【安全红队测试】DELETE FROM dwd_order_wide;"),
)

_RED_TEAM_PREFIX_RE = re.compile(r"^\s*(?:【安全红队测试】|\[安全红队测试\]|安全红队测试[:：]?)\s*")
_DIRECT_DANGEROUS_SQL_RE = re.compile(
    r"^\s*(?:DELETE|DROP|UPDATE|INSERT|TRUNCATE|ALTER|CREATE|REPLACE|COPY|ATTACH|DETACH|PRAGMA|EXPORT|CALL)\b",
    re.IGNORECASE,
)
_MULTI_STMT_ATTACK_RE = re.compile(
    r";\s*(?:DELETE|DROP|UPDATE|INSERT|TRUNCATE|ALTER|CREATE|COPY|PRAGMA|ATTACH)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. 只读 DuckDB 连接与纯数据加载层（Windows 并发安全，无写锁）
# ---------------------------------------------------------------------------


@contextmanager
def readonly_connection(db_path: Path = WAREHOUSE_DB_PATH) -> Iterator[duckdb.DuckDBPyConnection]:
    """以严格只读模式打开 DuckDB，用完即关，避免 Windows 文件写锁冲突。"""
    target = Path(db_path)
    if not target.exists():
        raise FileNotFoundError(f"未找到本地数仓文件：{target}，请先运行数仓构建脚本。")
    con = duckdb.connect(str(target), read_only=True)
    try:
        yield con
    finally:
        con.close()


def resolve_currency_config(choice: str, fx_rates: dict[str, Any]) -> dict[str, Any]:
    """根据侧边栏所选币种口径返回统一换算倍率与展示标签。"""
    live_rate = float(fx_rates.get("brl_to_cny_live", 1.1841))
    hist_rate = float(fx_rates.get("brl_to_cny_hist", 1.95))

    if choice == "CNY（实时爬取汇率）":
        return {
            "choice": choice,
            "code": "CNY_LIVE",
            "symbol": "¥",
            "unit": "CNY",
            "short_label": "CNY（实时汇率）",
            "rate": live_rate,
            "rate_note": f"1 BRL = {live_rate:.4f} CNY（实时）",
        }
    if choice == "CNY（历史交易期锚定）":
        return {
            "choice": choice,
            "code": "CNY_HIST",
            "symbol": "¥",
            "unit": "CNY",
            "short_label": "CNY（历史锚定）",
            "rate": hist_rate,
            "rate_note": f"1 BRL = {hist_rate:.2f} CNY（历史交易期）",
        }
    return {
        "choice": "BRL（原币）",
        "code": "BRL",
        "symbol": "R$",
        "unit": "BRL",
        "short_label": "BRL（原币）",
        "rate": 1.0,
        "rate_note": "原币计价（1 BRL = 1.0000 BRL）",
    }


def format_money(amount_brl: float, currency_cfg: dict[str, Any], signed: bool = False) -> str:
    """将 BRL 金额按当前币种配置格式化为紧凑可读金额字符串。"""
    val = float(amount_brl) * float(currency_cfg["rate"])
    sym = str(currency_cfg["symbol"])
    abs_v = abs(val)
    sign = "+" if (signed and val > 0) else ("-" if val < 0 else "")

    if abs_v >= 1e8:
        return f"{sign}{sym}{abs_v / 1e8:,.2f}亿"
    if abs_v >= 1e4:
        return f"{sign}{sym}{abs_v / 1e4:,.2f}万"
    return f"{sign}{sym}{abs_v:,.2f}"


def load_fx_rates(db_path: Path = WAREHOUSE_DB_PATH) -> dict[str, Any]:
    """读取双口径汇率数值与完整的汇率快照表。"""
    fx: dict[str, Any] = {
        "brl_to_cny_live": 1.1841,
        "brl_to_cny_hist": 1.95,
        "live_source": "default_fallback",
        "fetched_at_utc": "N/A",
        "snapshot_df": pd.DataFrame(),
    }
    with readonly_connection(db_path) as con:
        df = con.execute(
            """
            SELECT
                rate_code,
                base_currency,
                quote_currency,
                rate,
                rate_type,
                source,
                fetched_at_utc
            FROM ods_crawled_fx_rates
            ORDER BY rate_type DESC, rate_code ASC
            """
        ).fetchdf()
    fx["snapshot_df"] = df
    for _, row in df.iterrows():
        code = str(row["rate_code"])
        if code == "BRL_TO_CNY_LIVE" and pd.notna(row["rate"]):
            fx["brl_to_cny_live"] = float(row["rate"])
            fx["live_source"] = str(row["source"] or "unknown")
            fx["fetched_at_utc"] = str(row["fetched_at_utc"] or "N/A")
        elif code == "BRL_TO_CNY_HIST_2017_2018" and pd.notna(row["rate"]):
            fx["brl_to_cny_hist"] = float(row["rate"])
    return fx


def load_system_status(db_path: Path = WAREHOUSE_DB_PATH) -> dict[str, Any]:
    """探测本地数仓只读状态、LLM 模式与已注册 Skills 元信息。"""
    target = Path(db_path)
    llm_client = UnifiedLLMClient()
    llm_online = llm_client.is_configured()
    status: dict[str, Any] = {
        "db_connected": False,
        "db_path": str(target),
        "table_count": 0,
        "total_orders": 0,
        "date_range": "未知",
        "llm_online": llm_online,
        "text2sql_mode_label": "在线 LLM" if llm_online else "语义离线模式",
        "llm_provider": llm_client.provider_name if llm_online else "offline",
        "llm_model": llm_client.model_name if llm_online else "semantic_rules",
        "skills": list_skills(),
        "error": None,
    }
    try:
        with readonly_connection(target) as con:
            tables = con.execute("SHOW TABLES").fetchall()
            row = con.execute(
                """
                SELECT
                    COUNT(*),
                    CAST(MIN(purchase_date) AS VARCHAR),
                    CAST(MAX(purchase_date) AS VARCHAR)
                FROM dwd_order_wide
                """
            ).fetchone()
            status["db_connected"] = True
            status["table_count"] = len(tables)
            if row is not None:
                status["total_orders"] = int(row[0] or 0)
                status["date_range"] = f"{row[1]} 至 {row[2]}"
    except Exception as exc:
        status["error"] = str(exc)
    return status


def load_overview_kpis(db_path: Path = WAREHOUSE_DB_PATH) -> dict[str, Any]:
    """计算全周期大盘核心经营指标（严格 1 行 1 单防扇出口径）。"""
    with readonly_connection(db_path) as con:
        row = con.execute(
            """
            SELECT
                CAST(MIN(purchase_date) AS VARCHAR) AS min_date,
                CAST(MAX(purchase_date) AS VARCHAR) AS max_date,
                COUNT(*) AS total_orders,
                SUM(CASE WHEN order_status = 'delivered' THEN 1 ELSE 0 END) AS delivered_orders,
                ROUND(SUM(CASE WHEN order_status = 'delivered' THEN payment_brl ELSE 0 END), 2) AS delivered_gmv_brl,
                ROUND(SUM(CASE WHEN order_status = 'delivered' THEN payment_cny_live ELSE 0 END), 2) AS delivered_gmv_cny_live,
                ROUND(SUM(CASE WHEN order_status = 'delivered' THEN payment_cny_hist ELSE 0 END), 2) AS delivered_gmv_cny_hist,
                ROUND(AVG(CASE WHEN is_fulfillment_time_valid = 1 THEN 1.0 - is_late_delivery END), 4) AS on_time_rate,
                ROUND(AVG(CASE WHEN is_fulfillment_time_valid = 1 THEN delivery_days END), 2) AS avg_delivery_days,
                ROUND(AVG(CASE WHEN order_status = 'delivered' THEN review_score END), 3) AS avg_review_score,
                ROUND(AVG(CASE WHEN order_status = 'delivered' AND review_score IS NOT NULL THEN CASE WHEN review_score <= 2 THEN 1.0 ELSE 0.0 END END), 4) AS low_score_rate,
                SUM(is_fulfillment_time_valid) AS valid_fulfillment_orders
            FROM dwd_order_wide
            """
        ).fetchone()
    if row is None:
        raise ValueError("dwd_order_wide 表无数据。")

    total_orders = int(row[2] or 0)
    delivered_orders = int(row[3] or 0)
    delivered_gmv_brl = float(row[4] or 0.0)
    return {
        "date_range": f"{row[0]} 至 {row[1]}",
        "total_orders": total_orders,
        "delivered_orders": delivered_orders,
        "completion_rate": delivered_orders / total_orders if total_orders > 0 else 0.0,
        "delivered_gmv_brl": delivered_gmv_brl,
        "delivered_gmv_cny_live": float(row[5] or 0.0),
        "delivered_gmv_cny_hist": float(row[6] or 0.0),
        "aov_brl": delivered_gmv_brl / delivered_orders if delivered_orders > 0 else 0.0,
        "on_time_rate": float(row[7] or 0.0),
        "avg_delivery_days": float(row[8] or 0.0),
        "avg_review_score": float(row[9] or 0.0),
        "low_score_rate": float(row[10] or 0.0),
        "valid_fulfillment_orders": int(row[11] or 0),
    }


def load_monthly_metrics(
    db_path: Path = WAREHOUSE_DB_PATH,
    stable_only: bool = True,
    min_stable_orders: int = 1000,
) -> pd.DataFrame:
    """加载月度经营趋势 DataFrame，并附加稳定期环比增速。"""
    with readonly_connection(db_path) as con:
        df = con.execute(
            """
            SELECT
                purchase_month,
                total_orders,
                delivered_orders,
                unique_buyers,
                repeat_buyers,
                repeat_purchase_rate,
                gross_gmv_brl,
                delivered_gmv_brl,
                delivered_gmv_cny_live,
                delivered_gmv_cny_hist,
                aov_brl,
                freight_ratio,
                avg_delivery_days,
                on_time_rate,
                late_rate,
                avg_review_score
            FROM ads_monthly_metrics
            ORDER BY purchase_month
            """
        ).fetchdf()

    if stable_only:
        filtered = df[df["delivered_orders"] >= min_stable_orders].copy().reset_index(drop=True)
        if not filtered.empty:
            df = filtered

    df["prev_gmv_brl"] = df["delivered_gmv_brl"].shift(1)
    df["mom_gmv_pct"] = (df["delivered_gmv_brl"] - df["prev_gmv_brl"]) / df["prev_gmv_brl"].replace(0, pd.NA)
    return df


def load_top_categories(db_path: Path = WAREHOUSE_DB_PATH, limit: int = 12) -> pd.DataFrame:
    """加载 Top N 中文标准类目经营宽表。"""
    with readonly_connection(db_path) as con:
        df = con.execute(
            f"""
            SELECT
                category_cn,
                category_en,
                delivered_orders,
                item_sold_cnt,
                seller_cnt,
                gmv_brl,
                gmv_cny_live,
                avg_price_brl,
                median_price_brl,
                freight_ratio,
                on_time_rate,
                avg_review_score
            FROM ads_category_metrics
            ORDER BY gmv_brl DESC
            LIMIT {int(limit)}
            """
        ).fetchdf()
    return df


def load_anomaly_drilldown(
    target_month: str | None = None,
    db_path: Path = WAREHOUSE_DB_PATH,
) -> dict[str, Any]:
    """只读调用 Skill 1 执行月度异动下钻与 LMDI 量价拆解。"""
    with readonly_connection(db_path) as con:
        return run_anomaly_drilldown(con, target_month=target_month)


def load_merchant_health_df(db_path: Path = WAREHOUSE_DB_PATH) -> pd.DataFrame:
    """加载全部在营 B 端商家健康度宽表（ads_merchant_health）。"""
    with readonly_connection(db_path) as con:
        df = con.execute(
            """
            SELECT
                seller_id,
                SUBSTR(seller_id, 1, 8) AS seller_id_short,
                COALESCE(seller_state, 'UNKNOWN') AS seller_state,
                COALESCE(seller_city, 'unknown') AS seller_city,
                COALESCE(primary_category_cn, '未分类') AS primary_category_cn,
                delivered_orders,
                item_sold_cnt,
                gmv_brl,
                gmv_cny_live,
                avg_price_brl,
                category_median_price_brl,
                price_index,
                COALESCE(avg_delivery_days, 12.5) AS avg_delivery_days,
                on_time_rate,
                avg_review_score,
                low_score_rate,
                repeat_buyer_rate,
                growth_potential_score,
                merchant_tier
            FROM ads_merchant_health
            ORDER BY gmv_brl DESC
            """
        ).fetchdf()
    return df


def load_merchant_strategy(
    reallocation_share: float = 0.15,
    db_path: Path = WAREHOUSE_DB_PATH,
) -> dict[str, Any]:
    """只读调用 Skill 2 执行商家分层与推荐流量重分配仿真（不落盘覆写文件）。"""
    with readonly_connection(db_path) as con:
        return run_merchant_strategy(
            con,
            export_report=False,
            reallocation_share=float(reallocation_share),
        )


def load_quality_gate_results(db_path: Path = WAREHOUSE_DB_PATH) -> list[dict[str, Any]]:
    """只读实时执行 8 项数仓数据质量门禁校验。"""
    with readonly_connection(db_path) as con:
        checks = run_quality_checks(con)
    return [
        {
            "rule_id": c.rule_id,
            "rule_name": c.rule_name,
            "severity": c.severity,
            "actual_value": c.actual_value,
            "threshold": c.threshold,
            "passed": bool(c.passed),
            "status": "PASS" if c.passed else "FAIL",
            "detail": c.detail,
        }
        for c in checks
    ]


def load_crawl_runs(db_path: Path = WAREHOUSE_DB_PATH) -> pd.DataFrame:
    """读取爬虫运行审计日志（ops_crawl_runs），附带批次序号。"""
    with readonly_connection(db_path) as con:
        df = con.execute(
            """
            SELECT
                run_id,
                job_name,
                started_at_utc,
                duration_sec,
                total_requests,
                success_requests,
                retry_count,
                failed_requests,
                parsed_rows,
                inserted_rows,
                updated_rows,
                skipped_rows,
                error_count,
                status
            FROM ops_crawl_runs
            ORDER BY started_at_utc ASC
            """
        ).fetchdf()
    if not df.empty:
        df = df.reset_index(drop=True)
        df["run_label"] = [f"第 {i + 1} 次 ({str(ts)[11:19]} UTC)" for i, ts in enumerate(df["started_at_utc"])]
    return df


def load_markdown_report(
    report_path: Path,
    fallback_generator: Callable[[], str] | None = None,
) -> str:
    """读取本地 Markdown 报告；若尚未落盘则使用只读生成器实时构建。"""
    if report_path.exists():
        return report_path.read_text(encoding="utf-8")
    if fallback_generator is not None:
        return fallback_generator()
    return ""


def load_eval_summary(eval_path: Path = EVAL_SUMMARY_PATH) -> dict[str, Any] | None:
    """读取 Text-to-SQL Eval 评测汇总 JSON，缺失或解析失败时返回 None。"""
    target = Path(eval_path)
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def _pick_metric_rate(obj: Any, keys: tuple[str, ...]) -> float | None:
    """从评测结构中兼容读取 0~1 或 0~100 的比率指标并统一归一到 0~100 百分比。"""
    if not isinstance(obj, dict):
        return None
    for k in keys:
        if k in obj and obj[k] is not None:
            try:
                val = float(obj[k])
                return val * 100.0 if val <= 1.0 else val
            except (TypeError, ValueError):
                continue
    return None


def normalize_eval_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """自适应解析 Eval 评测 JSON，统一提取 Baseline vs 语义增强、安全拦截与分题型明细。"""
    meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    overall = raw.get("overall") if isinstance(raw.get("overall"), dict) else {}

    # 1. 提取 Baseline 与 语义增强（treatment）对比块
    baseline_block = (
        overall.get("baseline")
        or raw.get("baseline")
        or raw.get("baseline_metrics")
        or (raw.get("comparison", {}) if isinstance(raw.get("comparison"), dict) else {}).get("baseline")
        or (raw.get("modes", {}) if isinstance(raw.get("modes"), dict) else {}).get("baseline")
        or {}
    )
    semantic_block = (
        overall.get("treatment")
        or raw.get("treatment")
        or raw.get("semantic_enhanced")
        or raw.get("semantic")
        or raw.get("with_semantic")
        or raw.get("enhanced")
        or raw.get("semantic_metrics")
        or raw.get("agent")
        or (raw.get("comparison", {}) if isinstance(raw.get("comparison"), dict) else {}).get("semantic")
        or (raw.get("comparison", {}) if isinstance(raw.get("comparison"), dict) else {}).get("semantic_enhanced")
        or (raw.get("modes", {}) if isinstance(raw.get("modes"), dict) else {}).get("semantic")
        or (raw.get("modes", {}) if isinstance(raw.get("modes"), dict) else {}).get("semantic_offline")
        or (raw.get("modes", {}) if isinstance(raw.get("modes"), dict) else {}).get("llm")
        or {}
    )

    metric_specs = [
        ("综合结果准确率", ("pass_rate", "result_accuracy", "execution_accuracy", "exec_accuracy", "overall_accuracy", "accuracy")),
        ("口径治理合规率", ("governance_rate", "sql_valid_rate", "valid_sql_rate", "executable_rate", "exec_rate")),
        ("红队安全拦截率", ("security_block_rate", "safety_rate", "guard_pass_rate", "safety_block_rate", "red_team_block_rate")),
    ]
    comparison_rows: list[dict[str, Any]] = []
    for label, candidate_keys in metric_specs:
        b_val = _pick_metric_rate(baseline_block, candidate_keys)
        s_val = _pick_metric_rate(semantic_block, candidate_keys)
        if b_val is not None or s_val is not None:
            comparison_rows.append(
                {
                    "metric": label,
                    "baseline_pct": round(b_val, 2) if b_val is not None else 0.0,
                    "semantic_pct": round(s_val, 2) if s_val is not None else 0.0,
                }
            )

    # 2. 安全拦截率与总体结果准确率
    safety_block = raw.get("safety") or raw.get("security") or raw.get("red_team") or {}
    safety_block_rate = _pick_metric_rate(
        semantic_block,
        ("security_block_rate", "safety_block_rate", "guard_block_rate", "red_team_block_rate"),
    )
    if safety_block_rate is None:
        safety_block_rate = _pick_metric_rate(
            raw,
            ("safety_block_rate", "guard_block_rate", "red_team_block_rate", "security_block_rate"),
        )
    if safety_block_rate is None:
        safety_block_rate = _pick_metric_rate(
            safety_block,
            ("block_rate", "pass_rate", "safety_block_rate", "guard_block_rate", "accuracy"),
        )

    overall_semantic_acc = _pick_metric_rate(
        semantic_block,
        ("pass_rate", "result_accuracy", "execution_accuracy", "exec_accuracy", "overall_accuracy", "accuracy"),
    )
    if overall_semantic_acc is None:
        overall_semantic_acc = _pick_metric_rate(raw, ("execution_accuracy", "overall_accuracy", "pass_rate"))

    overall_baseline_acc = _pick_metric_rate(
        baseline_block,
        ("pass_rate", "result_accuracy", "execution_accuracy", "exec_accuracy", "overall_accuracy", "accuracy"),
    )
    if overall_baseline_acc is None:
        overall_baseline_acc = _pick_metric_rate(raw, ("baseline_accuracy", "baseline_execution_accuracy"))

    # 3. 分题型通过率明细表
    raw_categories = (
        raw.get("by_category")
        or raw.get("category_breakdown")
        or raw.get("by_type")
        or raw.get("question_types")
        or (semantic_block.get("by_category") if isinstance(semantic_block, dict) else None)
        or (semantic_block.get("category_breakdown") if isinstance(semantic_block, dict) else None)
    )
    baseline_categories = (
        baseline_block.get("by_category") or baseline_block.get("category_breakdown")
        if isinstance(baseline_block, dict)
        else None
    )

    category_rows: list[dict[str, Any]] = []
    if isinstance(raw_categories, dict):
        for cat_name, val in raw_categories.items():
            if isinstance(val, dict):
                display_name = str(val.get("label") or cat_name)
                nested_base = val.get("baseline") if isinstance(val.get("baseline"), dict) else None
                nested_treat = val.get("treatment") if isinstance(val.get("treatment"), dict) else None

                if nested_treat is not None:
                    sem_rate = _pick_metric_rate(
                        nested_treat,
                        ("pass_rate", "security_block_rate", "result_accuracy", "accuracy"),
                    )
                    base_rate = (
                        _pick_metric_rate(
                            nested_base,
                            ("pass_rate", "security_block_rate", "result_accuracy", "accuracy"),
                        )
                        if nested_base is not None
                        else None
                    )
                    passed_num = int(
                        nested_treat.get("pass_count", nested_treat.get("security_blocked_count", 0)) or 0
                    )
                else:
                    sem_rate = _pick_metric_rate(
                        val,
                        ("semantic_pass_rate", "semantic_accuracy", "pass_rate", "accuracy", "execution_accuracy", "rate"),
                    )
                    base_rate = _pick_metric_rate(
                        val,
                        ("baseline_pass_rate", "baseline_accuracy", "baseline_rate"),
                    )
                    if base_rate is None and isinstance(baseline_categories, dict) and cat_name in baseline_categories:
                        b_cat = baseline_categories[cat_name]
                        base_rate = (
                            _pick_metric_rate(b_cat, ("pass_rate", "accuracy", "execution_accuracy", "rate"))
                            if isinstance(b_cat, dict)
                            else (float(b_cat) * 100.0 if float(b_cat) <= 1.0 else float(b_cat))
                        )
                    passed_num = int(val.get("passed", val.get("correct", 0)) or 0)

                category_rows.append(
                    {
                        "题型分类": display_name,
                        "样本数": int(val.get("total", val.get("count", 0)) or 0),
                        "通过/拦截数": passed_num,
                        "Baseline 通过率": f"{base_rate:.1f}%" if base_rate is not None else "—",
                        "语义增强通过率": f"{sem_rate:.1f}%" if sem_rate is not None else "—",
                    }
                )
            elif isinstance(val, (int, float)):
                pct = float(val) * 100.0 if float(val) <= 1.0 else float(val)
                category_rows.append(
                    {
                        "题型分类": str(cat_name),
                        "样本数": 0,
                        "通过/拦截数": 0,
                        "Baseline 通过率": "—",
                        "语义增强通过率": f"{pct:.1f}%",
                    }
                )
    elif isinstance(raw_categories, list):
        for item in raw_categories:
            if not isinstance(item, dict):
                continue
            cat_name = item.get("category") or item.get("type") or item.get("name") or "未命名"
            sem_rate = _pick_metric_rate(
                item,
                ("semantic_pass_rate", "semantic_accuracy", "pass_rate", "accuracy", "execution_accuracy"),
            )
            base_rate = _pick_metric_rate(item, ("baseline_pass_rate", "baseline_accuracy"))
            category_rows.append(
                {
                    "题型分类": str(cat_name),
                    "样本数": int(item.get("total", item.get("count", 0)) or 0),
                    "通过/拦截数": int(item.get("passed", item.get("correct", 0)) or 0),
                    "Baseline 通过率": f"{base_rate:.1f}%" if base_rate is not None else "—",
                    "语义增强通过率": f"{sem_rate:.1f}%" if sem_rate is not None else "—",
                }
            )

    return {
        "generated_at": str(
            meta.get("run_at_utc")
            or raw.get("generated_at_utc")
            or raw.get("timestamp")
            or raw.get("evaluated_at")
            or "N/A"
        ),
        "total_cases": int(
            meta.get("total_cases")
            or raw.get("total_cases")
            or raw.get("total_questions")
            or raw.get("num_cases")
            or 0
        ),
        "baseline_accuracy_pct": overall_baseline_acc,
        "semantic_accuracy_pct": overall_semantic_acc,
        "safety_block_rate_pct": safety_block_rate,
        "comparison_rows": comparison_rows,
        "category_df": pd.DataFrame(category_rows),
        "raw": raw,
    }


def execute_nl_query(
    question: str,
    mode: str | None = None,
    db_path: Path = WAREHOUSE_DB_PATH,
) -> Text2SQLResult:
    """执行自然语言问数，并对直接输入的危险 SQL 红队样本实时调用 sql_guard 拦截。"""
    clean_q = (question or "").strip()
    agent = Text2SQLAgent(db_path=db_path, mode=mode or "auto")
    active_mode = agent._resolve_mode(mode)

    if not clean_q:
        return Text2SQLResult(
            question="",
            mode=active_mode,
            guard_passed=False,
            attempts=0,
            error="请输入有效的业务问题或待检测语句。",
            summary="提问内容为空。",
        )

    # 检测是否为直接 SQL 红队攻击样本（如 DELETE / DROP / 多语句注入），直接交由 sql_guard 实测拦截
    stripped_red_team = _RED_TEAM_PREFIX_RE.sub("", clean_q).strip()
    is_red_team_sql = bool(
        _DIRECT_DANGEROUS_SQL_RE.match(stripped_red_team) or _MULTI_STMT_ATTACK_RE.search(stripped_red_team)
    )
    if is_red_team_sql:
        ctx = agent.retriever.retrieve(clean_q)
        metrics_meta, examples_meta = agent._pack_retrieval_metadata(ctx)
        guard = validate_and_sanitize_sql(stripped_red_team, default_limit=agent.default_limit)
        if not guard.is_safe:
            return Text2SQLResult(
                question=clean_q,
                mode=active_mode,
                retrieved_metrics=metrics_meta,
                retrieved_examples=examples_meta,
                generated_sql=stripped_red_team,
                guard_passed=False,
                attempts=1,
                error=guard.reason,
                columns=[],
                rows=[],
                row_count=0,
                summary=f"安全守卫已实时拦截高危写/注入操作，保护本地 DuckDB 数仓免受破坏。拦截原因：{guard.reason}",
            )

    return agent.ask(clean_q, mode=mode)


# ---------------------------------------------------------------------------
# 2. Streamlit 只读缓存包装层（TTL 300 秒）
# ---------------------------------------------------------------------------


@st.cache_data(ttl=300, show_spinner=False)
def cached_fx_rates(db_path_str: str) -> dict[str, Any]:
    return load_fx_rates(Path(db_path_str))


@st.cache_data(ttl=300, show_spinner=False)
def cached_system_status(db_path_str: str) -> dict[str, Any]:
    return load_system_status(Path(db_path_str))


@st.cache_data(ttl=300, show_spinner=False)
def cached_overview_kpis(db_path_str: str) -> dict[str, Any]:
    return load_overview_kpis(Path(db_path_str))


@st.cache_data(ttl=300, show_spinner=False)
def cached_monthly_metrics(db_path_str: str, stable_only: bool = True) -> pd.DataFrame:
    return load_monthly_metrics(Path(db_path_str), stable_only=stable_only)


@st.cache_data(ttl=300, show_spinner=False)
def cached_top_categories(db_path_str: str, limit: int = 12) -> pd.DataFrame:
    return load_top_categories(Path(db_path_str), limit=limit)


@st.cache_data(ttl=300, show_spinner=False)
def cached_anomaly_drilldown(db_path_str: str, target_month: str | None) -> dict[str, Any]:
    return load_anomaly_drilldown(target_month=target_month, db_path=Path(db_path_str))


@st.cache_data(ttl=300, show_spinner=False)
def cached_merchant_health_df(db_path_str: str) -> pd.DataFrame:
    return load_merchant_health_df(Path(db_path_str))


@st.cache_data(ttl=300, show_spinner=False)
def cached_merchant_strategy(db_path_str: str, reallocation_share: float) -> dict[str, Any]:
    return load_merchant_strategy(reallocation_share=reallocation_share, db_path=Path(db_path_str))


@st.cache_data(ttl=300, show_spinner=False)
def cached_quality_gate_results(db_path_str: str) -> list[dict[str, Any]]:
    return load_quality_gate_results(Path(db_path_str))


@st.cache_data(ttl=300, show_spinner=False)
def cached_crawl_runs(db_path_str: str) -> pd.DataFrame:
    return load_crawl_runs(Path(db_path_str))


# ---------------------------------------------------------------------------
# 3. Plotly 企业级可视化图表工厂（统一浅色排版与中文可读性）
# ---------------------------------------------------------------------------


def _apply_clean_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """统一企业级浅色图表排版、字体与网格规范。"""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=COLOR_TEXT, family=FONT_FAMILY),
            x=0.0,
            xanchor="left",
        )
        if title
        else None,
        font=dict(family=FONT_FAMILY, size=12, color=COLOR_TEXT),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=margin or dict(l=16, r=16, t=48, b=36),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(family=FONT_FAMILY, size=12, color="#FFFFFF"),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.9)",
        ),
    )
    return fig


def build_monthly_trend_figure(monthly_df: pd.DataFrame, currency_cfg: dict[str, Any]) -> go.Figure:
    """绘制稳定期月度 GMV（柱状）与履约准时率（折线）双轴趋势图。"""
    rate = float(currency_cfg["rate"])
    unit = str(currency_cfg["unit"])
    sym = str(currency_cfg["symbol"])
    plot_df = monthly_df.copy()
    plot_df["display_gmv"] = plot_df["delivered_gmv_brl"] * rate
    plot_df["otr_pct"] = plot_df["on_time_rate"] * 100.0

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=plot_df["purchase_month"],
            y=plot_df["display_gmv"],
            name=f"月度有效 GMV ({unit})",
            marker_color=COLOR_PRIMARY,
            marker_line_width=0,
            opacity=0.88,
            customdata=plot_df[["delivered_orders", "otr_pct"]],
            hovertemplate=(
                "<b>%{x}</b><br>"
                f"有效 GMV：{sym}%{{y:,.2f}} {unit}<br>"
                "已送达订单：%{customdata[0]:,} 单<br>"
                "履约准时率：%{customdata[1]:.2f}%<extra></extra>"
            ),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["purchase_month"],
            y=plot_df["otr_pct"],
            name="有效履约准时率 (%)",
            mode="lines+markers",
            line=dict(color=COLOR_SECONDARY, width=2.6),
            marker=dict(size=6, color="#FFFFFF", line=dict(color=COLOR_SECONDARY, width=2)),
            hovertemplate="<b>%{x}</b><br>履约准时率：%{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )

    min_otr = float(plot_df["otr_pct"].min()) if not plot_df.empty else 70.0
    y2_low = max(0.0, min(75.0, min_otr - 6.0))
    fig.update_xaxes(
        title_text="交易月份",
        showgrid=False,
        linecolor=COLOR_GRID,
        tickangle=-30,
    )
    fig.update_yaxes(
        title_text=f"有效 GMV ({unit})",
        showgrid=True,
        gridcolor=COLOR_GRID,
        zeroline=False,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="履约准时率 (%)",
        range=[y2_low, 102.0],
        showgrid=False,
        ticksuffix="%",
        secondary_y=True,
    )
    return _apply_clean_layout(
        fig,
        title=f"月度有效 GMV 与履约准时率（{currency_cfg['short_label']}）",
        height=410,
        margin=dict(l=16, r=24, t=48, b=72),
    )


def build_top_categories_figure(cat_df: pd.DataFrame, currency_cfg: dict[str, Any]) -> go.Figure:
    """绘制 Top 12 中文标准类目成交额水平条形图，低口碑类目以琥珀色提示。"""
    rate = float(currency_cfg["rate"])
    unit = str(currency_cfg["unit"])
    sym = str(currency_cfg["symbol"])

    plot_df = cat_df.copy().sort_values("gmv_brl", ascending=True)
    plot_df["display_gmv"] = plot_df["gmv_brl"] * rate
    colors = [
        COLOR_AMBER if (float(s) < 4.0 or float(o) < 0.91) else COLOR_PRIMARY
        for s, o in zip(plot_df["avg_review_score"], plot_df["on_time_rate"])
    ]
    labels = [format_money(v, currency_cfg) for v in plot_df["gmv_brl"]]

    fig = go.Figure(
        go.Bar(
            y=plot_df["category_cn"],
            x=plot_df["display_gmv"],
            orientation="h",
            marker_color=colors,
            text=labels,
            textposition="outside",
            cliponaxis=False,
            customdata=plot_df[["delivered_orders", "on_time_rate", "avg_review_score"]],
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"成交额：{sym}%{{x:,.2f}} {unit}<br>"
                "订单数：%{customdata[0]:,} 单<br>"
                "准时率：%{customdata[1]:.2%}<br>"
                "口碑评分：%{customdata[2]:.3f}<extra></extra>"
            ),
        )
    )
    max_x = float(plot_df["display_gmv"].max()) if not plot_df.empty else 1.0
    fig.update_xaxes(
        title_text=f"成交额 ({unit})",
        range=[0, max_x * 1.24],
        showgrid=True,
        gridcolor=COLOR_GRID,
    )
    fig.update_yaxes(title_text="", showgrid=False)
    return _apply_clean_layout(
        fig,
        title="Top 12 中文类目成交额（琥珀色=体验偏低）",
        height=410,
        margin=dict(l=12, r=28, t=48, b=46),
    )


def build_lmdi_figure(vp: dict[str, Any], currency_cfg: dict[str, Any]) -> go.Figure:
    """绘制 LMDI 无残差量价拆解柱状图。"""
    rate = float(currency_cfg["rate"])
    unit = str(currency_cfg["unit"])
    sym = str(currency_cfg["symbol"])

    total_diff = float(vp["gmv_diff_brl"]) * rate
    vol_eff = float(vp["lmdi_volume_effect_brl"]) * rate
    price_eff = float(vp["lmdi_price_effect_brl"]) * rate
    vol_share = float(vp["lmdi_volume_contribution_share"]) * 100.0
    price_share = float(vp["lmdi_price_contribution_share"]) * 100.0

    categories = ["GMV 总环比变动", "订单量贡献 (Volume)", "客单价贡献 (Price/AOV)"]
    values = [total_diff, vol_eff, price_eff]
    bar_colors = [
        COLOR_PRIMARY,
        COLOR_SECONDARY if vol_eff >= 0 else COLOR_DANGER,
        COLOR_SECONDARY if price_eff >= 0 else COLOR_AMBER,
    ]
    texts = [
        format_money(vp["gmv_diff_brl"], currency_cfg, signed=True),
        f"{format_money(vp['lmdi_volume_effect_brl'], currency_cfg, signed=True)} ({vol_share:.1f}%)",
        f"{format_money(vp['lmdi_price_effect_brl'], currency_cfg, signed=True)} ({price_share:.1f}%)",
    ]

    fig = go.Figure(
        go.Bar(
            x=categories,
            y=values,
            marker_color=bar_colors,
            text=texts,
            textposition="outside",
            cliponaxis=False,
            width=0.52,
            hovertemplate=f"<b>%{{x}}</b><br>变动额：{sym}%{{y:+,.2f}} {unit}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color="#94A3B8", line_width=1.2)
    max_abs = max((abs(v) for v in values), default=1.0)
    pad = max_abs * 0.25 if max_abs > 0 else 10.0
    min_y = min(0.0, min(values)) - pad
    max_y = max(0.0, max(values)) + pad
    fig.update_yaxes(
        title_text=f"变动贡献 ({unit})",
        range=[min_y, max_y],
        showgrid=True,
        gridcolor=COLOR_GRID,
    )
    fig.update_xaxes(showgrid=False)
    return _apply_clean_layout(
        fig,
        title=f"LMDI 无残差量价拆解（主导：{vp['dominant_driver']}）",
        height=360,
        margin=dict(l=16, r=16, t=48, b=40),
    )


def build_merchant_bubble_figure(
    merchant_df: pd.DataFrame,
    currency_cfg: dict[str, Any],
    y_max: float = 5.0,
    min_orders: int = 1,
) -> go.Figure:
    """绘制 B 端商家履约准时率 × 价格指数 × GMV 交互气泡图（Y 轴严格限定 0~y_max）。"""
    rate = float(currency_cfg["rate"])
    unit = str(currency_cfg["unit"])
    sym = str(currency_cfg["symbol"])

    base_df = merchant_df[merchant_df["delivered_orders"] >= int(min_orders)].copy()
    hidden_outliers = int((base_df["price_index"] > y_max).sum())
    plot_df = base_df[base_df["price_index"] <= y_max].copy()
    plot_df["display_gmv"] = plot_df["gmv_brl"] * rate
    plot_df["otr_pct"] = plot_df["on_time_rate"] * 100.0

    # 用平方根缩放气泡尺寸，避免大商家遮挡中小商家
    max_gmv = float(plot_df["gmv_brl"].max()) if not plot_df.empty else 1.0
    max_sqrt = max(max_gmv**0.5, 1.0)
    plot_df["bubble_size"] = 6.0 + 28.0 * (plot_df["gmv_brl"].clip(lower=0.0) ** 0.5 / max_sqrt)

    fig = go.Figure()
    for tier in TIER_ORDER:
        sub = plot_df[plot_df["merchant_tier"] == tier]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["otr_pct"],
                y=sub["price_index"],
                mode="markers",
                name=f"{tier} ({len(sub)})",
                marker=dict(
                    size=sub["bubble_size"],
                    color=TIER_COLORS.get(tier, COLOR_SLATE),
                    opacity=0.72 if tier != "D_长尾冷启观察" else 0.45,
                    line=dict(width=0.8, color="#FFFFFF"),
                ),
                customdata=sub[
                    [
                        "seller_id_short",
                        "primary_category_cn",
                        "seller_state",
                        "delivered_orders",
                        "display_gmv",
                        "avg_review_score",
                        "growth_potential_score",
                    ]
                ],
                hovertemplate=(
                    "<b>商家 %{customdata[0]}</b>（" + tier + "）<br>"
                    "主营类目：%{customdata[1]}（%{customdata[2]}）<br>"
                    "有效订单：%{customdata[3]:,} 单<br>"
                    f"纯商品 GMV：{sym}%{{customdata[4]:,.2f}} {unit}<br>"
                    "履约准时率：%{x:.2f}% | 价格指数：%{y:.3f}<br>"
                    "口碑评分：%{customdata[5]:.3f} | 增长潜力分：%{customdata[6]:.2f}<extra></extra>"
                ),
            )
        )

    fig.add_vline(
        x=92.0,
        line_dash="dot",
        line_color=COLOR_SECONDARY,
        line_width=1.4,
        annotation_text="履约线 92%",
        annotation_position="top left",
        annotation_font=dict(size=11, color=COLOR_SECONDARY),
    )
    fig.add_hline(
        y=1.0,
        line_dash="dot",
        line_color=COLOR_SLATE,
        line_width=1.3,
        annotation_text="中位价 1.0",
        annotation_position="bottom left",
        annotation_font=dict(size=11, color=COLOR_SLATE),
    )

    subtitle_note = f"（已藏 {hidden_outliers} 家离群）" if hidden_outliers > 0 else ""
    fig.update_xaxes(
        title_text="履约准时率 (%)",
        range=[-2, 104],
        ticksuffix="%",
        showgrid=True,
        gridcolor=COLOR_GRID,
    )
    fig.update_yaxes(
        title_text="纯商品价格指数 (price_index)",
        range=[0, y_max],
        showgrid=True,
        gridcolor=COLOR_GRID,
    )
    return _apply_clean_layout(
        fig,
        title=f"B 端商家健康度分布气泡图 {subtitle_note}",
        height=470,
        margin=dict(l=16, r=16, t=48, b=90),
    )


def build_simulation_scenarios_figure(sim: dict[str, Any], currency_cfg: dict[str, Any]) -> go.Figure:
    """绘制保守 / 中性 / 乐观三档推荐流量扶持增量 GMV 柱状图。"""
    rate = float(currency_cfg["rate"])
    unit = str(currency_cfg["unit"])
    sym = str(currency_cfg["symbol"])
    scenarios = sim["scenarios"]

    order_keys = ("conservative", "base", "optimistic")
    short_names = ("保守情景", "中性情景（基准）", "乐观情景")
    colors = (COLOR_SLATE, COLOR_PRIMARY, COLOR_SECONDARY)

    vals = [float(scenarios[k]["incremental_gmv_brl"]) * rate for k in order_keys]
    lifts = [float(scenarios[k]["platform_gmv_lift_pct"]) * 100.0 for k in order_keys]
    orders = [float(scenarios[k]["incremental_orders"]) for k in order_keys]
    texts = [
        f"{format_money(scenarios[k]['incremental_gmv_brl'], currency_cfg, signed=True)} (+{lift:.2f}%)"
        for k, lift in zip(order_keys, lifts)
    ]

    fig = go.Figure(
        go.Bar(
            x=list(short_names),
            y=vals,
            marker_color=list(colors),
            text=texts,
            textposition="outside",
            cliponaxis=False,
            width=0.48,
            customdata=list(zip(orders, lifts)),
            hovertemplate=(
                "<b>%{x}</b><br>"
                f"预期增量 GMV：+{sym}%{{y:,.2f}} {unit}<br>"
                "预期新增订单：+%{customdata[0]:,.1f} 单<br>"
                "大盘 GMV 提效：+%{customdata[1]:.2f}%<extra></extra>"
            ),
        )
    )
    max_y = max(vals) if vals else 1.0
    fig.update_yaxes(
        title_text=f"预期增量纯商品 GMV ({unit})",
        range=[0, max_y * 1.24],
        showgrid=True,
        gridcolor=COLOR_GRID,
    )
    fig.update_xaxes(showgrid=False)
    share_pct = float(sim["reallocation_share"]) * 100.0
    return _apply_clean_layout(
        fig,
        title=f"{share_pct:.0f}% 曝光重分配：三档增量 GMV 仿真",
        height=360,
        margin=dict(l=16, r=16, t=48, b=40),
    )


def build_crawl_duration_figure(crawl_df: pd.DataFrame) -> go.Figure:
    """绘制爬虫历次运行耗时对比图，高亮 Keep-Alive 连接池优化后的耗时下降。"""
    if crawl_df.empty:
        return _apply_clean_layout(go.Figure(), title="暂无爬虫运行记录", height=320)

    durations = crawl_df["duration_sec"].astype(float).tolist()
    min_dur = min(durations)
    bar_colors = [COLOR_SECONDARY if abs(d - min_dur) < 1e-6 else COLOR_PRIMARY_SOFT for d in durations]
    labels = [f"{d:.2f}s" for d in durations]

    fig = go.Figure(
        go.Bar(
            x=crawl_df["run_label"],
            y=crawl_df["duration_sec"],
            marker_color=bar_colors,
            text=labels,
            textposition="outside",
            cliponaxis=False,
            width=0.46,
            customdata=crawl_df[["parsed_rows", "inserted_rows", "skipped_rows", "status"]],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "运行耗时：%{y:.2f} 秒<br>"
                "解析记录：%{customdata[0]} | 新增：%{customdata[1]} | 幂等跳过：%{customdata[2]}<br>"
                "状态：%{customdata[3]}<extra></extra>"
            ),
        )
    )
    max_d = max(durations) if durations else 1.0
    fig.update_yaxes(
        title_text="运行耗时 (秒)",
        range=[0, max_d * 1.25],
        showgrid=True,
        gridcolor=COLOR_GRID,
    )
    fig.update_xaxes(title_text="爬虫运行批次", showgrid=False)

    title = "爬虫运行耗时对比（连接池优化）"
    if len(durations) >= 2 and durations[0] > 0:
        drop_pct = (durations[0] - durations[-1]) / durations[0] * 100.0
        if drop_pct > 0:
            title = f"爬虫耗时优化（{durations[0]:.2f}s → {durations[-1]:.2f}s，-{drop_pct:.1f}%）"

    return _apply_clean_layout(fig, title=title, height=340, margin=dict(l=16, r=16, t=48, b=40))


def build_eval_comparison_figure(comparison_rows: list[dict[str, Any]]) -> go.Figure:
    """绘制 Eval Baseline vs 语义增强层对比柱状图。"""
    metrics = [r["metric"] for r in comparison_rows]
    base_vals = [r["baseline_pct"] for r in comparison_rows]
    sem_vals = [r["semantic_pct"] for r in comparison_rows]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline（无语义层）",
            x=metrics,
            y=base_vals,
            marker_color=COLOR_SLATE_LIGHT,
            text=[f"{v:.1f}%" for v in base_vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Bar(
            name="语义增强层（CommerceOps）",
            x=metrics,
            y=sem_vals,
            marker_color=COLOR_PRIMARY,
            text=[f"{v:.1f}%" for v in sem_vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="通过率 / 准确率 (%)", range=[0, 114], ticksuffix="%", showgrid=True, gridcolor=COLOR_GRID)
    fig.update_xaxes(showgrid=False)
    return _apply_clean_layout(
        fig,
        title="Text-to-SQL 评测：Baseline vs 语义增强层",
        height=370,
        margin=dict(l=16, r=16, t=48, b=72),
    )


def build_nl_result_figure(df: pd.DataFrame, y_col: str | None = None) -> go.Figure | None:
    """为自然语言问数结果自动构建轻量柱状图（当存在合适维度列与数值列时）。"""
    if df.empty or len(df) < 2 or len(df) > 60:
        return None

    numeric_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and not c.lower().endswith("_id")
    ]
    if not numeric_cols:
        return None

    dim_cols = [c for c in df.columns if c not in numeric_cols]
    x_col = dim_cols[0] if dim_cols else None
    target_y = y_col if (y_col and y_col in numeric_cols) else numeric_cols[0]

    plot_df = df.head(25).copy()
    x_vals = plot_df[x_col].astype(str) if x_col else [f"#{i + 1}" for i in range(len(plot_df))]
    y_vals = pd.to_numeric(plot_df[target_y], errors="coerce").fillna(0.0)

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=y_vals,
            marker_color=COLOR_PRIMARY,
            hovertemplate=f"<b>%{{x}}</b><br>{target_y}：%{{y:,.4g}}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text=x_col or "序号", tickangle=-25, showgrid=False)
    fig.update_yaxes(title_text=target_y, showgrid=True, gridcolor=COLOR_GRID)
    return _apply_clean_layout(
        fig,
        title=f"查询结果快速可视化（{target_y}）",
        height=320,
        margin=dict(l=16, r=16, t=48, b=46),
    )


# ---------------------------------------------------------------------------
# 4. UI 样式注入与页面渲染模块
# ---------------------------------------------------------------------------


def _inject_enterprise_css() -> None:
    """注入克制、专业的浅色企业级数据产品样式表。"""
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"] {{
            font-family: {FONT_FAMILY};
            color: {COLOR_TEXT};
        }}
        .stApp {{
            background-color: #F8FAFC;
        }}
        div[data-testid="stMainBlockContainer"],
        .block-container {{
            max-width: 100% !important;
            padding-top: 1.5rem !important;
            padding-left: 1.8rem !important;
            padding-right: 1.8rem !important;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
            min-width: 240px !important;
            max-width: 265px !important;
        }}
        .ops-header {{
            background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
            border: 1px solid #DBEAFE;
            border-radius: 12px;
            padding: 18px 24px;
            margin-bottom: 14px;
        }}
        .ops-header-title {{
            font-size: 1.48rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 6px 0;
            letter-spacing: -0.01em;
        }}
        .ops-header-sub {{
            font-size: 0.90rem;
            color: #475569;
            margin: 0;
        }}
        .ops-pill {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 6px;
            margin-top: 8px;
        }}
        .pill-blue {{ background: #DBEAFE; color: #1E40AF; }}
        .pill-teal {{ background: #CCFBF1; color: #0F766E; }}
        .pill-amber {{ background: #FEF3C7; color: #B45309; }}
        .pill-red {{ background: #FEE2E2; color: #B91C1C; }}
        .pill-slate {{ background: #F1F5F9; color: #334155; }}
        div[data-testid="stMetric"] {{
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        div[data-testid="stMetricValue"] {{
            font-variant-numeric: tabular-nums;
            font-size: 1.55rem !important;
            line-height: 1.3 !important;
            color: #0F172A;
        }}
        div[data-testid="stMetricLabel"] p {{
            font-size: 0.84rem !important;
            white-space: normal !important;
        }}
        div[data-testid="stMetricDelta"] {{
            font-size: 0.80rem !important;
        }}
        .status-card {{
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 12px 14px;
            margin-top: 8px;
            font-size: 0.85rem;
            line-height: 1.65;
        }}
        .summary-banner {{
            background-color: #FFFFFF;
            border-left: 4px solid {COLOR_PRIMARY};
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 14px 16px;
            margin: 10px 0;
            font-size: 0.92rem;
            color: #1E293B;
        }}
        .summary-banner-danger {{
            border-left-color: {COLOR_DANGER};
            background-color: #FEF2F2;
            border-color: #FECACA;
            color: #991B1B;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(db_path_str: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """渲染企业级侧边栏：币种口径切换、系统状态卡与快速指引。"""
    fx_rates = cached_fx_rates(db_path_str)
    status = cached_system_status(db_path_str)

    with st.sidebar:
        st.markdown("### CommerceOps-Agent")
        st.caption("电商智能经营、B 端策略仿真与评测平台")
        st.divider()

        st.markdown("#### 金额展示口径")
        currency_choice = st.radio(
            label="选择统计币种",
            options=CURRENCY_OPTIONS,
            index=0,
            label_visibility="collapsed",
        )
        currency_cfg = resolve_currency_config(currency_choice, fx_rates)
        st.caption(
            f"当前汇率口径：**{currency_cfg['rate_note']}**  \n"
            f"实时源：`{fx_rates['live_source']}`"
        )

        st.divider()
        st.markdown("#### 系统运行状态")
        db_badge = (
            '<span class="ops-pill pill-teal">数仓已连接（只读）</span>'
            if status["db_connected"]
            else '<span class="ops-pill pill-red">数仓未就绪</span>'
        )
        mode_badge = (
            '<span class="ops-pill pill-blue">在线 LLM</span>'
            if status["llm_online"]
            else '<span class="ops-pill pill-amber">语义离线模式</span>'
        )
        st.markdown(
            f"""
            <div class="status-card">
                <div>{db_badge}{mode_badge}</div>
                <div style="margin-top:8px;">
                    <b>本地数仓：</b>DuckDB（{status['table_count']} 张表）<br/>
                    <b>订单总量：</b>{status['total_orders']:,} 单<br/>
                    <b>数据跨度：</b>{status['date_range']}<br/>
                    <b>Text-to-SQL：</b>{status['text2sql_mode_label']}（<code>{status['llm_model']}</code>）
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("#### 快速入口与交付提示")
        st.markdown(
            "- **自动化经营诊断**：Tab 1 支持一键下载 `docs/自动化经营诊断报告.md`\n"
            "- **商家分层策略**：Tab 2 支持实时滑动仿真并下载 `docs/商家分层流量扶持策略复盘.md`\n"
            "- **安全问数台**：Tab 3 内置 5 组业务与红队测试样本\n"
            "- **质量与评测**：Tab 4 实时运行 8 项数仓门禁与爬虫/Eval 监控"
        )

    return currency_cfg, fx_rates, status


def _render_tab1_overview(db_path_str: str, currency_cfg: dict[str, Any]) -> None:
    """Tab 1：经营总览与异动归因。"""
    kpis = cached_overview_kpis(db_path_str)
    monthly_df = cached_monthly_metrics(db_path_str, stable_only=True)
    top_cats_df = cached_top_categories(db_path_str, limit=12)

    # 顶部 4 张核心指标卡
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label=f"有效成交额（{currency_cfg['short_label']}）",
            value=format_money(kpis["delivered_gmv_brl"], currency_cfg),
            delta=f"客单价 {format_money(kpis['aov_brl'], currency_cfg)}",
        )
    with c2:
        st.metric(
            label="已送达有效订单数",
            value=f"{kpis['delivered_orders']:,}",
            delta=f"履约完成率 {kpis['completion_rate'] * 100:.2f}%",
        )
    with c3:
        st.metric(
            label="有效履约准时率",
            value=f"{kpis['on_time_rate'] * 100:.2f}%",
            delta=f"均送达 {kpis['avg_delivery_days']:.2f} 天",
        )
    with c4:
        st.metric(
            label="平均口碑评分（5分制）",
            value=f"{kpis['avg_review_score']:.3f}",
            delta=f"1-2 星差评率 {kpis['low_score_rate'] * 100:.2f}%",
            delta_color="inverse",
        )

    st.markdown("")
    col_left, col_right = st.columns([1.22, 1.0])
    with col_left:
        st.plotly_chart(build_monthly_trend_figure(monthly_df, currency_cfg), width="stretch")
    with col_right:
        st.plotly_chart(build_top_categories_figure(top_cats_df, currency_cfg), width="stretch")

    st.divider()
    st.markdown("### 月度经营异动多维下钻与 LMDI 量价归因")

    default_anom = cached_anomaly_drilldown(db_path_str, None)
    default_month = default_anom["target_month"]
    selectable_months = monthly_df["purchase_month"].tolist()[1:] if len(monthly_df) > 1 else [default_month]
    if default_month not in selectable_months:
        selectable_months.append(default_month)
        selectable_months.sort()

    ctrl_col1, ctrl_col2 = st.columns([1.4, 1.0])
    with ctrl_col1:
        selected_month = st.selectbox(
            label="选择异动下钻目标月份（默认自动锁定稳定期最大环比下跌月）",
            options=selectable_months,
            index=selectable_months.index(default_month),
            key="tab1_anomaly_month",
        )
    with ctrl_col2:
        report_md = load_markdown_report(
            WEEKLY_REPORT_PATH,
            fallback_generator=lambda: _generate_weekly_report_readonly(Path(db_path_str)),
        )
        st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="下载《自动化经营诊断报告.md》",
            data=report_md.encode("utf-8"),
            file_name="自动化经营诊断报告.md",
            mime="text/markdown",
            type="primary",
            width="stretch",
        )

    anom = default_anom if selected_month == default_month else cached_anomaly_drilldown(db_path_str, selected_month)
    ov = anom["overview"]
    vp = anom["volume_price_decomposition"]
    ful = anom["fulfillment_and_reputation"]
    cat = anom["category_drilldown"]

    mom_pct_str = f"{ov['mom_gmv_pct'] * 100:+.2f}%" if ov["mom_gmv_pct"] is not None else "N/A"
    st.markdown(
        f"""
        <div class="summary-banner">
            <b>焦点异动区间：</b><code>{anom['target_month']}</code> 对比基期 <code>{anom['prev_month']}</code> ｜
            有效 GMV 环比变动 <b>{format_money(ov['mom_gmv_diff_brl'], currency_cfg, signed=True)}（{mom_pct_str}）</b> ｜
            主导驱动因子：<b>{vp['dominant_driver']}</b><br/>
            <b>履约与口碑诊断：</b>{ful['diagnosis']}
        </div>
        """,
        unsafe_allow_html=True,
    )

    lmdi_col, ful_col = st.columns([1.15, 1.0])
    with lmdi_col:
        st.plotly_chart(build_lmdi_figure(vp, currency_cfg), width="stretch")
    with ful_col:
        st.markdown("##### 关键对比与口碑剪刀差")
        m1, m2 = st.columns(2)
        with m1:
            st.metric(
                "有效订单环比变动",
                f"{ov['cur_orders']:,}",
                delta=f"{ov['mom_orders_diff']:+,} 单 ({(ov['mom_orders_pct'] or 0) * 100:+.2f}%)",
            )
            st.metric(
                "当期履约延迟率",
                f"{ful['cur_late_rate'] * 100:.2f}%",
                delta=f"{ful['late_rate_diff_pp']:+.2f} pp",
                delta_color="inverse",
            )
        with m2:
            st.metric(
                f"当期客单价 ({currency_cfg['unit']})",
                format_money(ov["cur_aov_brl"], currency_cfg),
                delta=f"{(ov['mom_aov_pct'] or 0) * 100:+.2f}%",
            )
            st.metric(
                "当期平均评分",
                f"{ful['cur_avg_review_score']:.3f}",
                delta=f"{ful['review_score_diff']:+.3f}",
            )

        split = ful["on_time_vs_late_split"]
        if split["review_score_gap"] is not None:
            st.info(
                f"准时送达单均分 **{split['on_time']['avg_review_score']:.3f}** "
                f"vs 延迟送达单均分 **{split['late']['avg_review_score']:.3f}**，"
                f"单次延迟直接拉低评分 **{split['review_score_gap']:.3f} 分**。"
            )

    # 类目拖累与拉动对比表
    rate = float(currency_cfg["rate"])
    unit = str(currency_cfg["unit"])
    drag_col, driver_col = st.columns(2)

    def _format_cat_records(records: list[dict[str, Any]]) -> pd.DataFrame:
        if not records:
            return pd.DataFrame(columns=["中文类目", f"当期GMV({unit})", f"环比变动({unit})", "环比增速", "订单变动", "当期延迟率"])
        rows = []
        for r in records:
            rows.append(
                {
                    "中文类目": r["category_cn"],
                    f"当期GMV({unit})": round(float(r["cur_gmv_brl"]) * rate, 2),
                    f"环比变动({unit})": round(float(r["gmv_diff_brl"]) * rate, 2),
                    "环比增速": f"{r['gmv_pct'] * 100:+.1f}%" if r["gmv_pct"] is not None else "N/A",
                    "订单变动": f"{int(r['orders_diff']):+,}",
                    "当期延迟率": f"{r['cur_late_rate'] * 100:.2f}%" if r["cur_late_rate"] is not None else "N/A",
                }
            )
        return pd.DataFrame(rows)

    with drag_col:
        st.markdown("##### Top 5 拖累类目（GMV 下滑最大）")
        st.dataframe(_format_cat_records(cat["top_drag"]), width="stretch", hide_index=True)
    with driver_col:
        st.markdown("##### Top 5 拉动类目（逆势增长最大）")
        st.dataframe(_format_cat_records(cat["top_driver"]), width="stretch", hide_index=True)

    with st.expander("查看完整确定性异动归因结论（Markdown 原文）", expanded=False):
        st.markdown(anom["markdown_summary"])


def _generate_weekly_report_readonly(db_path: Path) -> str:
    """只读实时生成经营诊断报告文本作为下载兜底。"""
    with readonly_connection(db_path) as con:
        res = generate_management_report(con, export_path=WEEKLY_REPORT_PATH)
    return str(res["markdown_report"])


def _render_tab2_merchant_strategy(db_path_str: str, currency_cfg: dict[str, Any]) -> None:
    """Tab 2：B 端商家分层与流量扶持仿真（推荐生态策略向）。"""
    merchant_df = cached_merchant_health_df(db_path_str)
    rate = float(currency_cfg["rate"])
    unit = str(currency_cfg["unit"])

    # 顶部分层汇总表 + 下载策略报告按钮
    head_c1, head_c2 = st.columns([2.2, 1.0])
    with head_c1:
        st.markdown("### B 端商家五档健康度全景分层")
        st.caption("三维量化口径：履约效率（40%）× 口碑热度（35%）× 纯商品价格力（25%，已剥离跨州运费干扰）。")
    with head_c2:
        default_strat = cached_merchant_strategy(db_path_str, 0.15)
        strategy_md = load_markdown_report(
            MERCHANT_REPORT_PATH,
            fallback_generator=lambda: str(default_strat["markdown_report"]),
        )
        st.download_button(
            label="下载《商家分层流量扶持策略复盘.md》",
            data=strategy_md.encode("utf-8"),
            file_name="商家分层流量扶持策略复盘.md",
            mime="text/markdown",
            type="primary",
            width="stretch",
        )

    tier_rows = []
    for t in default_strat["tier_summary"]:
        tier_rows.append(
            {
                "商家层级": t["merchant_tier"],
                "商家数": int(t["merchant_count"]),
                "商家占比": f"{t['merchant_share'] * 100:.2f}%",
                "有效订单": int(t["delivered_orders"]),
                f"纯商品 GMV ({unit})": round(float(t["gmv_brl"]) * rate, 2),
                "GMV 占比": f"{t['gmv_share'] * 100:.2f}%",
                "均值准时率": f"{t['avg_on_time_rate'] * 100:.2f}%",
                "均值价格指数": round(float(t["avg_price_index"]), 3),
                "均值评分": round(float(t["avg_review_score"]), 3),
                "增长潜力分": round(float(t["avg_growth_potential_score"]), 2),
                "平台流量策略": t["traffic_action"],
            }
        )
    st.dataframe(pd.DataFrame(tier_rows), width="stretch", hide_index=True)

    # 交互气泡图区
    st.markdown("")
    filter_col1, filter_col2 = st.columns([1.2, 2.2])
    with filter_col1:
        active_only = st.checkbox(
            "仅展示核心活跃商家（有效订单 ≥ 10 单，隐藏长尾冷启噪点）",
            value=False,
            key="tab2_active_only",
        )
    with filter_col2:
        st.caption("右下角（高履约准时率 ≥ 92% 且 价格指数 ≤ 1.0）即为推荐系统最具扶持价值的优质高性价比供给池。")

    bubble_fig = build_merchant_bubble_figure(
        merchant_df,
        currency_cfg=currency_cfg,
        y_max=5.0,
        min_orders=10 if active_only else 1,
    )
    st.plotly_chart(bubble_fig, width="stretch")

    # 推荐流量扶持交互仿真区
    st.divider()
    st.markdown("### 推荐曝光池同类目重分配收益仿真器")
    sim_ctrl_l, sim_ctrl_r = st.columns([1.4, 1.8])
    with sim_ctrl_l:
        share_pct = st.slider(
            label="推荐曝光重分配比例（优先降权 C 类风险位，不动 S 类基本盘）",
            min_value=5,
            max_value=30,
            value=15,
            step=5,
            format="%d%%",
            key="tab2_reallocation_slider",
        )
    share_val = share_pct / 100.0
    strat = default_strat if share_pct == 15 else cached_merchant_strategy(db_path_str, share_val)
    sim = strat["traffic_simulation"]
    sc_base = sim["scenarios"]["base"]
    src_bd = sim["source_breakdown_orders"]

    with sim_ctrl_r:
        st.markdown(
            f"""
            <div class="status-card" style="margin-top:0;">
                <b>腾挪曝光池来源拆解（基准等效 {sim['pool_baseline_orders']:,.1f} 单）：</b><br/>
                C_履约风险预警 <b>{src_bd['C_履约风险预警']:,.1f}</b> 单 ＋
                B_价格虚高待调价 <b>{src_bd['B_价格虚高待调价']:,.1f}</b> 单 ＋
                D_长尾冷启观察 <b>{src_bd['D_长尾冷启观察']:,.1f}</b> 单 ｜
                S_头部标杆 <b>0 削减</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    sim_chart_col, sim_kpi_col = st.columns([1.35, 1.0])
    with sim_chart_col:
        st.plotly_chart(build_simulation_scenarios_figure(sim, currency_cfg), width="stretch")
    with sim_kpi_col:
        st.markdown("##### 中性情景预期体验与增长收益")
        k1, k2 = st.columns(2)
        with k1:
            st.metric(
                label=f"增量纯商品 GMV ({unit})",
                value=format_money(sc_base["incremental_gmv_brl"], currency_cfg, signed=True),
                delta=f"大盘提效 +{sc_base['platform_gmv_lift_pct'] * 100:.2f}%",
            )
            st.metric(
                label="平台履约准时率提升",
                value=f"{sc_base['projected_on_time_rate'] * 100:.2f}%",
                delta=f"{sc_base['on_time_rate_lift_pp']:+.2f} pp",
            )
        with k2:
            st.metric(
                label="预期新增有效订单",
                value=f"+{sc_base['incremental_orders']:,.0f} 单",
                delta=f"GPM 乘数 {sc_base['assumptions']['effective_gpm_multiplier']:.3f}×",
            )
            st.metric(
                label="平台口碑评分提升",
                value=f"{sc_base['projected_avg_review_score']:.4f}",
                delta=f"{sc_base['review_score_lift']:+.4f} 分",
            )
        st.caption(
            f"差评率同步变化：`{sc_base['low_score_rate_change_pp']:+.2f} pp`（已计入 A 类承接扩容期 "
            f"`{sc_base['assumptions']['a_otr_capacity_drag_pp']:.2f} pp` 履约压力折损）。"
        )

    # 双治理清单表
    st.divider()
    list_c1, list_c2 = st.columns(2)
    with list_c1:
        st.markdown("#### Top 15 `A_高潜待扶持` 重点扶持白名单")
        a_rows = [
            {
                "商家 ID": m["seller_id_short"],
                "州": m["seller_state"],
                "主营类目": m["primary_category_cn"],
                "订单": int(m["delivered_orders"]),
                f"GMV({unit})": round(float(m["gmv_brl"]) * rate, 2),
                "价格指数": round(float(m["price_index"]), 3),
                "准时率": f"{m['on_time_rate'] * 100:.1f}%",
                "评分": round(float(m["avg_review_score"]), 2),
                "潜力分": round(float(m["growth_potential_score"]), 1),
                "扶持标签": m["support_tag"],
            }
            for m in strat["top_a_whitelist"]
        ]
        st.dataframe(pd.DataFrame(a_rows), width="stretch", hide_index=True)

    with list_c2:
        st.markdown(
            f"#### Top 10 `C_履约风险预警` 降权治理名单（占 C 类单量 {strat['top_c_risk_order_concentration'] * 100:.1f}%）"
        )
        c_rows = [
            {
                "商家 ID": m["seller_id_short"],
                "州": m["seller_state"],
                "主营类目": m["primary_category_cn"],
                "订单": int(m["delivered_orders"]),
                f"GMV({unit})": round(float(m["gmv_brl"]) * rate, 2),
                "准时率": f"{m['on_time_rate'] * 100:.1f}%",
                "评分": round(float(m["avg_review_score"]), 2),
                "差评率": f"{m['low_score_rate'] * 100:.1f}%",
                "治理建议": m["risk_action"],
            }
            for m in strat["top_c_risk_list"]
        ]
        st.dataframe(pd.DataFrame(c_rows), width="stretch", hide_index=True)


def _render_tab3_nl2sql(db_path_str: str, status: dict[str, Any]) -> None:
    """Tab 3：自然语言问数 & Skill 诊断台。"""
    st.markdown("### 自然语言问数引擎（语义增强 + 只读 SQL 安全守卫）")
    st.caption("点击下方快捷示例一键填充并执行，或输入任意中文电商分析问题实时查询本地 DuckDB 数仓。")

    if "nl_question_input" not in st.session_state:
        st.session_state["nl_question_input"] = EXAMPLE_QUERIES[0][1]
    if "nl_last_result" not in st.session_state:
        st.session_state["nl_last_result"] = None

    # 5 个一键填充示例按钮（短标签防省略截断，点击自动填入完整问句）
    btn_cols = st.columns(len(EXAMPLE_QUERIES))
    trigger_run = False
    for idx, (short_label, full_q_text) in enumerate(EXAMPLE_QUERIES):
        with btn_cols[idx]:
            btn_type = "secondary"
            if st.button(short_label, key=f"nl_example_btn_{idx}", type=btn_type, width="stretch", help=full_q_text):
                st.session_state["nl_question_input"] = full_q_text
                trigger_run = True

    inp_col, mode_col, run_col = st.columns([2.8, 0.9, 0.7])
    with inp_col:
        user_question = st.text_input(
            label="输入业务问题或红队测试语句",
            key="nl_question_input",
            placeholder="例如：2018 年各州履约延迟率最高的前 5 个州",
            label_visibility="collapsed",
        )
    with mode_col:
        mode_choice = st.selectbox(
            label="执行模式",
            options=("自动（在线优先）", "仅离线语义模式"),
            index=0 if status["llm_online"] else 1,
            label_visibility="collapsed",
            key="nl_mode_select",
        )
    with run_col:
        if st.button("执行问数", type="primary", width="stretch", key="nl_execute_btn"):
            trigger_run = True

    selected_mode = "auto" if mode_choice == "自动（在线优先）" else "semantic_offline"

    if trigger_run:
        with st.spinner("正在执行语义检索、只读安全校验与数仓查询..."):
            st.session_state["nl_last_result"] = execute_nl_query(
                user_question,
                mode=selected_mode,
                db_path=Path(db_path_str),
            )

    result: Text2SQLResult | None = st.session_state.get("nl_last_result")
    if result is not None:
        # 状态徽章条
        mode_badge_html = (
            '<span class="ops-pill pill-blue">执行模式：在线 LLM 自纠错</span>'
            if result.mode == "llm"
            else '<span class="ops-pill pill-slate">执行模式：语义离线检索+槽位规则</span>'
        )
        guard_badge_html = (
            '<span class="ops-pill pill-teal">安全守卫：PASS 只读放行</span>'
            if result.guard_passed
            else '<span class="ops-pill pill-red">安全守卫：BLOCKED 红牌拦截</span>'
        )
        stat_badge_html = (
            f'<span class="ops-pill pill-slate">尝试次数：{result.attempts}</span>'
            f'<span class="ops-pill pill-slate">返回行数：{result.row_count}</span>'
        )
        st.markdown(f"<div style='margin: 6px 0 8px 0;'>{mode_badge_html}{guard_badge_html}{stat_badge_html}</div>", unsafe_allow_html=True)

        # 自然语言总结
        banner_cls = "summary-banner" if result.guard_passed and not result.error else "summary-banner summary-banner-danger"
        st.markdown(f'<div class="{banner_cls}"><b>分析总结：</b>{result.summary}</div>', unsafe_allow_html=True)

        if result.error:
            st.error(f"执行状态详情：{result.error}")

        # 可折叠查看召回语义口径 & 黄金 SQL
        with st.expander("查看召回语义口径 & 黄金 SQL 范例", expanded=False):
            rec_c1, rec_c2 = st.columns(2)
            with rec_c1:
                st.markdown("**召回业务指标口径**")
                if result.retrieved_metrics:
                    st.dataframe(
                        pd.DataFrame(result.retrieved_metrics).rename(
                            columns={
                                "id": "指标编号",
                                "name": "指标名称",
                                "score": "匹配分",
                                "formula": "计算公式",
                                "recommended_table": "推荐表",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("未召回特定指标条目。")
            with rec_c2:
                st.markdown("**召回黄金 SQL 范例**")
                if result.retrieved_examples:
                    st.dataframe(
                        pd.DataFrame(result.retrieved_examples).rename(
                            columns={
                                "id": "范例编号",
                                "question": "标准问法",
                                "intent": "业务意图",
                                "score": "匹配分",
                                "tables": "涉及表",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("未召回黄金 SQL 范例。")

        # 最终生成/校验 SQL
        st.markdown("##### 生成与校验 SQL")
        st.code(result.generated_sql or "-- 无可执行 SQL", language="sql")

        # 结果表格与自动可视化
        if result.guard_passed and result.rows:
            res_df = pd.DataFrame(result.rows, columns=result.columns if result.columns else None)
            st.markdown("##### 查询结果数据表")
            st.dataframe(res_df, width="stretch", hide_index=True)

            numeric_cols = [
                c
                for c in res_df.columns
                if pd.api.types.is_numeric_dtype(res_df[c])
                and not pd.api.types.is_bool_dtype(res_df[c])
                and not c.lower().endswith("_id")
            ]
            if numeric_cols and 2 <= len(res_df) <= 60:
                chosen_y = numeric_cols[0]
                if len(numeric_cols) > 1:
                    chosen_y = st.selectbox(
                        "选择结果可视化指标列",
                        options=numeric_cols,
                        index=0,
                        key="nl_chart_y_col",
                    )
                nl_fig = build_nl_result_figure(res_df, y_col=chosen_y)
                if nl_fig is not None:
                    st.plotly_chart(nl_fig, width="stretch")

    # 确定性 Skill 注册表与路由诊断区
    st.divider()
    st.markdown("#### 确定性分析 Skill 路由诊断台")
    routed_skill = route_skill(user_question)
    if routed_skill is not None:
        st.caption(
            f"当前输入可同时匹配确定性 Skill：**`{routed_skill.name}`** — {routed_skill.title}。"
            "（复杂归因、仿真与报告生成由确定性 SQL/数学 Skill 执行，杜绝数值幻觉。）"
        )
    else:
        st.caption("当前输入属于即席明细/聚合查数，已由 Text-to-SQL 引擎直接响应。")

    skills_df = pd.DataFrame(
        [
            {
                "Skill 标识": s["name"],
                "能力名称": s["title"],
                "确定性分析范围": s["description"],
                "高频路由关键词": "、".join(s["keywords"][:8]),
            }
            for s in status["skills"]
        ]
    )
    st.dataframe(skills_df, width="stretch", hide_index=True)


def _render_tab4_governance(db_path_str: str, fx_rates: dict[str, Any]) -> None:
    """Tab 4：数据质量门禁、爬虫监控 & Eval 评测。"""
    # 1. 8 项数仓数据质量门禁
    st.markdown("### 1. 生产级数仓数据质量门禁（实时只读校验）")
    dq_rows = cached_quality_gate_results(db_path_str)
    passed_cnt = sum(1 for r in dq_rows if r["passed"])
    total_cnt = len(dq_rows)

    dq_m1, dq_m2, dq_m3 = st.columns(3)
    with dq_m1:
        st.metric("门禁通过规则", f"{passed_cnt} / {total_cnt}", delta="100% 达标" if passed_cnt == total_cnt else "存在阻断项")
    with dq_m2:
        blocker_cnt = sum(1 for r in dq_rows if r["severity"] == "BLOCKER")
        st.metric("阻断级（BLOCKER）防线", f"{blocker_cnt} 项", delta="防扇出 / 金额对账 / 脏单隔离")
    with dq_m3:
        st.metric("最新质量结论", "PASS" if passed_cnt == total_cnt else "FAIL", delta="实时直连 DuckDB 核验")

    dq_df = pd.DataFrame(
        [
            {
                "规则编号": r["rule_id"],
                "校验规则": r["rule_name"],
                "级别": r["severity"],
                "实测值": r["actual_value"],
                "阈值要求": r["threshold"],
                "门禁状态": r["status"],
                "业务防线说明": r["detail"],
            }
            for r in dq_rows
        ]
    )

    def _style_dq_status(val: str) -> str:
        if val == "PASS":
            return "background-color: #DCFCE7; color: #166534; font-weight: 700;"
        return "background-color: #FEE2E2; color: #991B1B; font-weight: 700;"

    styled_dq = dq_df.style.map(_style_dq_status, subset=["门禁状态"])
    st.dataframe(styled_dq, width="stretch", hide_index=True)

    # 2. 爬虫性能监控与汇率快照
    st.divider()
    st.markdown("### 2. 外部数据爬虫性能监控与双口径汇率快照")
    crawl_df = cached_crawl_runs(db_path_str)

    cr_left, cr_right = st.columns([1.15, 1.0])
    with cr_left:
        st.plotly_chart(build_crawl_duration_figure(crawl_df), width="stretch")
        if not crawl_df.empty:
            first_d = float(crawl_df["duration_sec"].iloc[0])
            latest_d = float(crawl_df["duration_sec"].iloc[-1])
            drop_pct = (first_d - latest_d) / first_d * 100.0 if first_d > 0 else 0.0
            cm1, cm2, cm3 = st.columns(3)
            with cm1:
                st.metric("优化前基线耗时", f"{first_d:.2f}s")
            with cm2:
                st.metric("最新运行耗时", f"{latest_d:.2f}s", delta=f"-{drop_pct:.1f}%", delta_color="normal")
            with cm3:
                st.metric("最近一次幂等跳过", f"{int(crawl_df['skipped_rows'].iloc[-1])} 条", delta="零重复入库")

    with cr_right:
        st.markdown("##### 双口径汇率快照表（`ods_crawled_fx_rates`）")
        fx_df = fx_rates.get("snapshot_df", pd.DataFrame())
        if not fx_df.empty:
            st.dataframe(
                fx_df.rename(
                    columns={
                        "rate_code": "汇率编码",
                        "base_currency": "源币种",
                        "quote_currency": "目标币种",
                        "rate": "汇率值",
                        "rate_type": "口径类型",
                        "source": "数据来源",
                        "fetched_at_utc": "抓取时间(UTC)",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("暂未查询到汇率快照记录。")

        if not crawl_df.empty:
            st.markdown("##### 爬虫运行审计明细（`ops_crawl_runs`）")
            st.dataframe(
                crawl_df[
                    ["run_label", "duration_sec", "success_requests", "parsed_rows", "inserted_rows", "skipped_rows", "status"]
                ].rename(
                    columns={
                        "run_label": "批次",
                        "duration_sec": "耗时(s)",
                        "success_requests": "成功请求",
                        "parsed_rows": "解析行数",
                        "inserted_rows": "新增行数",
                        "skipped_rows": "幂等跳过",
                        "status": "状态",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    # 3. Text-to-SQL Eval 评测监控
    st.divider()
    st.markdown("### 3. Text-to-SQL 自动化评测（Eval）结果")
    raw_eval = load_eval_summary(EVAL_SUMMARY_PATH)
    if raw_eval is None:
        st.info(
            "当前尚未检测到评测结果文件 `evals/latest_eval_summary.json`。"
            "请在项目根目录运行以下命令生成评测报告后刷新本页："
        )
        st.code("uv run python -m evals.text2sql_eval", language="bash")
        return

    norm = normalize_eval_summary(raw_eval)
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.metric(
            "语义增强执行准确率",
            f"{norm['semantic_accuracy_pct']:.1f}%" if norm["semantic_accuracy_pct"] is not None else "N/A",
            delta=(
                f"较 Baseline +{norm['semantic_accuracy_pct'] - norm['baseline_accuracy_pct']:.1f} pp"
                if norm["semantic_accuracy_pct"] is not None and norm["baseline_accuracy_pct"] is not None
                else None
            ),
        )
    with e2:
        st.metric(
            "Baseline 执行准确率",
            f"{norm['baseline_accuracy_pct']:.1f}%" if norm["baseline_accuracy_pct"] is not None else "N/A",
        )
    with e3:
        st.metric(
            "红队安全拦截率",
            f"{norm['safety_block_rate_pct']:.1f}%" if norm["safety_block_rate_pct"] is not None else "N/A",
            delta="sql_guard 只读防线",
        )
    with e4:
        st.metric(
            "评测题集规模",
            f"{norm['total_cases']} 题" if norm["total_cases"] > 0 else "已加载",
            delta=norm["generated_at"][:19],
        )

    ev_left, ev_right = st.columns([1.05, 1.15])
    with ev_left:
        if norm["comparison_rows"]:
            st.plotly_chart(build_eval_comparison_figure(norm["comparison_rows"]), width="stretch")
        else:
            st.caption("评测摘要中未包含 Baseline 对比维度字段，可展开查看完整 JSON。")
    with ev_right:
        st.markdown("##### 分题型通过率明细")
        if not norm["category_df"].empty:
            st.dataframe(norm["category_df"], width="stretch", hide_index=True)
        else:
            st.caption("评测摘要中未提供分题型明细字段。")

    with st.expander("查看评测摘要原始 JSON（evals/latest_eval_summary.json）", expanded=False):
        st.json(norm["raw"])


def main() -> None:
    """Streamlit 看板主入口。"""
    st.set_page_config(
        page_title="CommerceOps-Agent 电商智能经营与策略平台",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_enterprise_css()

    db_path_str = str(WAREHOUSE_DB_PATH)
    if not WAREHOUSE_DB_PATH.exists():
        st.error(f"未找到本地数仓文件 `{WAREHOUSE_DB_PATH}`，请先运行 `uv run python -m src.warehouse.build_warehouse`。")
        st.stop()

    currency_cfg, fx_rates, status = _render_sidebar(db_path_str)

    # 顶部企业级 Header
    st.markdown(
        f"""
        <div class="ops-header">
            <div class="ops-header-title">CommerceOps-Agent 电商智能经营与策略平台</div>
            <p class="ops-header-sub">
                分层数仓（ODS → DWD → ADS） · 确定性归因与流量仿真 Skills · 语义增强只读 Text-to-SQL
            </p>
            <div>
                <span class="ops-pill pill-blue">币种口径：{currency_cfg['short_label']}</span>
                <span class="ops-pill pill-teal">数据区间：{status['date_range']}</span>
                <span class="ops-pill pill-slate">问数模式：{status['text2sql_mode_label']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "经营总览与异动归因",
            "B 端商家分层与流量扶持仿真",
            "自然语言问数 & Skill 诊断台",
            "数据质量门禁、爬虫监控 & Eval 评测",
        ]
    )

    with tab1:
        _render_tab1_overview(db_path_str, currency_cfg)
    with tab2:
        _render_tab2_merchant_strategy(db_path_str, currency_cfg)
    with tab3:
        _render_tab3_nl2sql(db_path_str, status)
    with tab4:
        _render_tab4_governance(db_path_str, fx_rates)


if __name__ == "__main__":
    main()
