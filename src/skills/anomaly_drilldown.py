"""Day 5 Skill 1：经营异动多维下钻与量价归因（确定性 SQL + LMDI 数学分解）。

设计原则（借鉴 Datalume 确定性 Skill 范式）：
    1. 所有核心数字、占比、环比/同比、量价拆解与维度归因均严格由 DuckDB SQL 与确定性数学公式算出，
       杜绝由大语言模型口算或估算数值。
    2. 自动过滤首尾冷启动/截尾噪音月份（默认稳定经营期门槛：delivered_orders >= 1000），
       精准识别大盘剧烈异动月并输出可复核的业务诊断报告。

命令行运行示例：
    uv run python -m src.skills.anomaly_drilldown
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "warehouse.duckdb"


def _fetch_fx_rates(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """从 ods_crawled_fx_rates 读取双口径汇率，缺失时给出安全兜底。"""
    rates = {
        "brl_to_cny_live": 1.1841,
        "brl_to_cny_hist": 1.95,
    }
    try:
        rows = con.execute(
            """
            SELECT rate_code, rate
            FROM ods_crawled_fx_rates
            WHERE rate_code IN ('BRL_TO_CNY_LIVE', 'BRL_TO_CNY_HIST_2017_2018')
            """
        ).fetchall()
        for code, val in rows:
            if code == "BRL_TO_CNY_LIVE" and val is not None:
                rates["brl_to_cny_live"] = float(val)
            elif code == "BRL_TO_CNY_HIST_2017_2018" and val is not None:
                rates["brl_to_cny_hist"] = float(val)
    except duckdb.Error:
        pass
    return rates


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    return float(val)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    return int(round(float(val)))


def _prev_year_month(month_str: str) -> str:
    """将 'YYYY-MM' 转为去年同月 '(YYYY-1)-MM'。"""
    year_str, mon_str = month_str.split("-")
    return f"{int(year_str) - 1:04d}-{mon_str}"


def compute_volume_price_decomposition(
    prev_gmv: float,
    cur_gmv: float,
    prev_orders: int,
    cur_orders: int,
) -> dict[str, Any]:
    """执行严谨的 LMDI（无残差对数平均迪氏指数）+ 经典加性量价拆解。

    设 G = Q * P（其中 P = G / Q 为精确客单价）：
    - LMDI 分解（当 G0, G1, Q0, Q1 均大于 0）：
        L(G1, G0) = (G1 - G0) / (ln(G1) - ln(G0))  （若 G1 == G0 则 L = G0）
        订单量贡献 ΔG_Q = L(G1, G0) * ln(Q1 / Q0)
        客单价贡献 ΔG_P = L(G1, G0) * ln(P1 / P0)
        严格满足：ΔG_Q + ΔG_P = G1 - G0（零交互项、零残差）。
    - 当存在 0 值边界时自动回退至 Shapley 对称分解，同样严格零残差。
    """
    delta_gmv = cur_gmv - prev_gmv
    prev_aov = prev_gmv / prev_orders if prev_orders > 0 else 0.0
    cur_aov = cur_gmv / cur_orders if cur_orders > 0 else 0.0
    delta_orders = cur_orders - prev_orders
    delta_aov = cur_aov - prev_aov

    # 1. LMDI（优先）或 Shapley（零值边界兜底）
    if prev_gmv > 0 and cur_gmv > 0 and prev_orders > 0 and cur_orders > 0:
        method = "LMDI"
        if math.isclose(cur_gmv, prev_gmv, rel_tol=1e-12, abs_tol=1e-9):
            log_mean = prev_gmv
        else:
            log_mean = (cur_gmv - prev_gmv) / (math.log(cur_gmv) - math.log(prev_gmv))
        lmdi_volume_effect = log_mean * math.log(cur_orders / prev_orders)
        lmdi_price_effect = log_mean * math.log(cur_aov / prev_aov)
    else:
        method = "Shapley_Symmetric"
        lmdi_volume_effect = delta_orders * 0.5 * (prev_aov + cur_aov)
        lmdi_price_effect = delta_aov * 0.5 * (prev_orders + cur_orders)

    lmdi_residual = (lmdi_volume_effect + lmdi_price_effect) - delta_gmv

    # 2. 经典加性分解（含交互项，供财务/传统业务复核）
    classic_volume_effect = delta_orders * prev_aov
    classic_price_effect = prev_orders * delta_aov
    classic_interaction_effect = delta_orders * delta_aov
    classic_residual = (
        classic_volume_effect + classic_price_effect + classic_interaction_effect
    ) - delta_gmv

    if not math.isclose(delta_gmv, 0.0, abs_tol=1e-9):
        volume_share = lmdi_volume_effect / delta_gmv
        price_share = lmdi_price_effect / delta_gmv
    else:
        volume_share = 0.0
        price_share = 0.0

    # 判定主导驱动因子
    if abs(lmdi_volume_effect) >= abs(lmdi_price_effect):
        dominant_driver = "订单量主导（Volume-Driven）"
    else:
        dominant_driver = "客单价主导（Price/AOV-Driven）"

    return {
        "method": method,
        "prev_gmv_brl": round(prev_gmv, 2),
        "cur_gmv_brl": round(cur_gmv, 2),
        "gmv_diff_brl": round(delta_gmv, 2),
        "gmv_pct": round(delta_gmv / prev_gmv, 4) if prev_gmv > 0 else None,
        "prev_orders": prev_orders,
        "cur_orders": cur_orders,
        "orders_diff": delta_orders,
        "orders_pct": round(delta_orders / prev_orders, 4) if prev_orders > 0 else None,
        "prev_aov_exact_brl": round(prev_aov, 4),
        "cur_aov_exact_brl": round(cur_aov, 4),
        "aov_diff_brl": round(delta_aov, 2),
        "aov_pct": round(delta_aov / prev_aov, 4) if prev_aov > 0 else None,
        "lmdi_volume_effect_brl": round(lmdi_volume_effect, 2),
        "lmdi_price_effect_brl": round(lmdi_price_effect, 2),
        "lmdi_volume_contribution_share": round(volume_share, 4),
        "lmdi_price_contribution_share": round(price_share, 4),
        "lmdi_residual_brl": round(lmdi_residual, 6),
        "classic_volume_effect_brl": round(classic_volume_effect, 2),
        "classic_price_effect_brl": round(classic_price_effect, 2),
        "classic_interaction_effect_brl": round(classic_interaction_effect, 2),
        "classic_residual_brl": round(classic_residual, 6),
        "dominant_driver": dominant_driver,
    }


def _select_target_and_prev_month(
    monthly_df: pd.DataFrame,
    target_month: str | None,
    min_stable_orders: int,
) -> tuple[str, str, str, int, list[dict[str, Any]]]:
    """筛选稳定经营期并确定目标异动月与基期对比月。"""
    if monthly_df.empty or len(monthly_df) < 2:
        raise ValueError("ads_monthly_metrics 有效月份不足 2 个，无法执行环比异动下钻。")

    df = monthly_df.sort_values("purchase_month").reset_index(drop=True)
    stable_df = df[df["delivered_orders"] >= min_stable_orders].copy().reset_index(drop=True)

    # 若测试集规模极小无满足 min_stable_orders 的月份，降级为所有 delivered_orders > 0 的有效月
    used_threshold = min_stable_orders
    if len(stable_df) < 2:
        stable_df = df[df["delivered_orders"] > 0].copy().reset_index(drop=True)
        used_threshold = 1
        if len(stable_df) < 2:
            raise ValueError("有效经营月份不足 2 个，无法计算环比变化。")

    # 计算稳定经营期内逐月环比波动，输出全局异动雷达
    stable_df["prev_month"] = stable_df["purchase_month"].shift(1)
    stable_df["prev_gmv"] = stable_df["delivered_gmv_brl"].shift(1)
    stable_df["mom_gmv_diff_brl"] = stable_df["delivered_gmv_brl"] - stable_df["prev_gmv"]
    stable_df["mom_gmv_pct"] = stable_df["mom_gmv_diff_brl"] / stable_df["prev_gmv"].replace(0, pd.NA)

    comparable = stable_df.dropna(subset=["prev_month", "mom_gmv_pct"]).copy()
    notable_anomalies: list[dict[str, Any]] = []
    if not comparable.empty:
        worst_drop_row = comparable.loc[comparable["mom_gmv_pct"].idxmin()]
        best_surge_row = comparable.loc[comparable["mom_gmv_pct"].idxmax()]
        notable_anomalies.append(
            {
                "type": "最大环比下跌月",
                "purchase_month": str(worst_drop_row["purchase_month"]),
                "prev_month": str(worst_drop_row["prev_month"]),
                "mom_gmv_diff_brl": round(_safe_float(worst_drop_row["mom_gmv_diff_brl"]), 2),
                "mom_gmv_pct": round(_safe_float(worst_drop_row["mom_gmv_pct"]), 4),
                "late_rate": round(_safe_float(worst_drop_row["late_rate"]), 4),
            }
        )
        if str(best_surge_row["purchase_month"]) != str(worst_drop_row["purchase_month"]):
            notable_anomalies.append(
                {
                    "type": "最大环比拉升月",
                    "purchase_month": str(best_surge_row["purchase_month"]),
                    "prev_month": str(best_surge_row["prev_month"]),
                    "mom_gmv_diff_brl": round(_safe_float(best_surge_row["mom_gmv_diff_brl"]), 2),
                    "mom_gmv_pct": round(_safe_float(best_surge_row["mom_gmv_pct"]), 4),
                    "late_rate": round(_safe_float(best_surge_row["late_rate"]), 4),
                }
            )
    valid_late = stable_df.dropna(subset=["late_rate"])
    if not valid_late.empty:
        worst_late_row = valid_late.loc[valid_late["late_rate"].idxmax()]
        notable_anomalies.append(
            {
                "type": "履约延迟峰值月",
                "purchase_month": str(worst_late_row["purchase_month"]),
                "prev_month": str(worst_late_row["prev_month"]) if pd.notna(worst_late_row["prev_month"]) else None,
                "mom_gmv_diff_brl": round(_safe_float(worst_late_row["mom_gmv_diff_brl"]), 2)
                if pd.notna(worst_late_row["mom_gmv_diff_brl"])
                else None,
                "mom_gmv_pct": round(_safe_float(worst_late_row["mom_gmv_pct"]), 4)
                if pd.notna(worst_late_row["mom_gmv_pct"])
                else None,
                "late_rate": round(_safe_float(worst_late_row["late_rate"]), 4),
            }
        )

    if target_month is not None:
        all_months = df["purchase_month"].tolist()
        if target_month not in all_months:
            raise ValueError(f"指定月份 '{target_month}' 不存在于 ads_monthly_metrics 中。")
        idx = all_months.index(target_month)
        if idx == 0:
            raise ValueError(f"指定月份 '{target_month}' 为首个经营月，缺少上月基期，无法做环比下钻。")
        prev_month = str(all_months[idx - 1])
        selection_reason = f"用户显式指定目标月份 `{target_month}`，基期为上月 `{prev_month}`。"
        return target_month, prev_month, selection_reason, len(stable_df), notable_anomalies

    # 自动选月：优先从稳定经营期找最大环比下跌月；若全为上涨则找波动绝对值最大月
    declines = comparable[comparable["mom_gmv_pct"] < 0]
    if not declines.empty:
        chosen = declines.loc[declines["mom_gmv_pct"].idxmin()]
        selection_reason = (
            f"从稳定经营期（delivered_orders >= {used_threshold:,}，共 {len(stable_df)} 个完整月份，"
            f"已自动剔除首尾低单量噪音月）中，自动识别出环比 GMV 跌幅最剧烈的月份 `{chosen['purchase_month']}`"
            f"（较 `{chosen['prev_month']}` 变动 {float(chosen['mom_gmv_pct']) * 100:+.2f}%）。"
        )
    else:
        chosen = comparable.loc[comparable["mom_gmv_pct"].abs().idxmax()]
        selection_reason = (
            f"稳定经营期（delivered_orders >= {used_threshold:,}，共 {len(stable_df)} 个月份）内无环比下跌月份，"
            f"自动识别出环比波动最剧烈的月份 `{chosen['purchase_month']}`"
            f"（较 `{chosen['prev_month']}` 变动 {float(chosen['mom_gmv_pct']) * 100:+.2f}%）。"
        )

    return (
        str(chosen["purchase_month"]),
        str(chosen["prev_month"]),
        selection_reason,
        len(stable_df),
        notable_anomalies,
    )


def _drilldown_categories(
    con: duckdb.DuckDBPyConnection,
    prev_month: str,
    target_month: str,
) -> dict[str, Any]:
    """类目维度增量贡献 Top 5 拖累与 Top 5 拉动拆解（基于 dwd_order_item_wide）。"""
    cat_df = con.execute(
        """
        WITH m AS (
            SELECT
                category_cn,
                purchase_month,
                COUNT(DISTINCT order_id) AS orders,
                COUNT(*) AS item_cnt,
                ROUND(SUM(price_brl + freight_brl), 2) AS gmv_brl,
                ROUND(SUM(price_brl), 2) AS item_price_brl,
                ROUND(AVG(CASE WHEN is_fulfillment_time_valid = 1 THEN is_late_delivery * 1.0 END), 4) AS late_rate,
                ROUND(AVG(review_score), 3) AS avg_review_score
            FROM dwd_order_item_wide
            WHERE order_status = 'delivered'
              AND purchase_month IN (?, ?)
            GROUP BY category_cn, purchase_month
        )
        SELECT
            COALESCE(c.category_cn, p.category_cn) AS category_cn,
            COALESCE(p.orders, 0) AS prev_orders,
            COALESCE(c.orders, 0) AS cur_orders,
            COALESCE(p.gmv_brl, 0.0) AS prev_gmv_brl,
            COALESCE(c.gmv_brl, 0.0) AS cur_gmv_brl,
            ROUND(COALESCE(c.gmv_brl, 0.0) - COALESCE(p.gmv_brl, 0.0), 2) AS gmv_diff_brl,
            COALESCE(p.item_price_brl, 0.0) AS prev_item_price_brl,
            COALESCE(c.item_price_brl, 0.0) AS cur_item_price_brl,
            p.late_rate AS prev_late_rate,
            c.late_rate AS cur_late_rate,
            p.avg_review_score AS prev_review_score,
            c.avg_review_score AS cur_review_score
        FROM (SELECT * FROM m WHERE purchase_month = ?) p
        FULL OUTER JOIN (SELECT * FROM m WHERE purchase_month = ?) c
            ON p.category_cn = c.category_cn
        ORDER BY gmv_diff_brl ASC
        """,
        [prev_month, target_month, prev_month, target_month],
    ).fetchdf()

    if cat_df.empty:
        return {
            "total_category_diff_brl": 0.0,
            "top_drag": [],
            "top_driver": [],
        }

    total_diff = float(cat_df["gmv_diff_brl"].sum())

    def _to_records(sub_df: pd.DataFrame) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for _, row in sub_df.iterrows():
            prev_g = _safe_float(row["prev_gmv_brl"])
            cur_g = _safe_float(row["cur_gmv_brl"])
            diff_g = _safe_float(row["gmv_diff_brl"])
            prev_lr = None if pd.isna(row["prev_late_rate"]) else round(float(row["prev_late_rate"]), 4)
            cur_lr = None if pd.isna(row["cur_late_rate"]) else round(float(row["cur_late_rate"]), 4)
            records.append(
                {
                    "category_cn": str(row["category_cn"]),
                    "prev_orders": _safe_int(row["prev_orders"]),
                    "cur_orders": _safe_int(row["cur_orders"]),
                    "orders_diff": _safe_int(row["cur_orders"]) - _safe_int(row["prev_orders"]),
                    "prev_gmv_brl": round(prev_g, 2),
                    "cur_gmv_brl": round(cur_g, 2),
                    "gmv_diff_brl": round(diff_g, 2),
                    "gmv_pct": round(diff_g / prev_g, 4) if prev_g > 0 else None,
                    "contribution_share": round(diff_g / total_diff, 4)
                    if not math.isclose(total_diff, 0.0, abs_tol=1e-9)
                    else 0.0,
                    "prev_late_rate": prev_lr,
                    "cur_late_rate": cur_lr,
                    "late_rate_diff_pp": round((cur_lr - prev_lr) * 100, 2)
                    if (cur_lr is not None and prev_lr is not None)
                    else None,
                    "cur_review_score": None
                    if pd.isna(row["cur_review_score"])
                    else round(float(row["cur_review_score"]), 3),
                }
            )
        return records

    drag_df = cat_df[cat_df["gmv_diff_brl"] < 0].sort_values("gmv_diff_brl", ascending=True).head(5)
    driver_df = cat_df[cat_df["gmv_diff_brl"] > 0].sort_values("gmv_diff_brl", ascending=False).head(5)

    return {
        "metric_scope": "商品价+运费明细口径（dwd_order_item_wide）",
        "total_category_diff_brl": round(total_diff, 2),
        "top_drag": _to_records(drag_df),
        "top_driver": _to_records(driver_df),
    }


def _drilldown_regions(
    con: duckdb.DuckDBPyConnection,
    prev_month: str,
    target_month: str,
) -> dict[str, Any]:
    """地域（客户所在州 customer_state）变化 Top 5 拆解（基于 1行1单 dwd_order_wide 实付口径）。"""
    reg_df = con.execute(
        """
        WITH m AS (
            SELECT
                COALESCE(customer_state, 'UNKNOWN') AS customer_state,
                purchase_month,
                COUNT(*) AS orders,
                ROUND(SUM(payment_brl), 2) AS gmv_brl,
                ROUND(AVG(CASE WHEN is_fulfillment_time_valid = 1 THEN is_late_delivery * 1.0 END), 4) AS late_rate,
                ROUND(AVG(CASE WHEN is_fulfillment_time_valid = 1 THEN delivery_days END), 2) AS avg_delivery_days,
                ROUND(AVG(review_score), 3) AS avg_review_score
            FROM dwd_order_wide
            WHERE order_status = 'delivered'
              AND purchase_month IN (?, ?)
            GROUP BY COALESCE(customer_state, 'UNKNOWN'), purchase_month
        )
        SELECT
            COALESCE(c.customer_state, p.customer_state) AS customer_state,
            COALESCE(p.orders, 0) AS prev_orders,
            COALESCE(c.orders, 0) AS cur_orders,
            COALESCE(p.gmv_brl, 0.0) AS prev_gmv_brl,
            COALESCE(c.gmv_brl, 0.0) AS cur_gmv_brl,
            ROUND(COALESCE(c.gmv_brl, 0.0) - COALESCE(p.gmv_brl, 0.0), 2) AS gmv_diff_brl,
            p.late_rate AS prev_late_rate,
            c.late_rate AS cur_late_rate,
            p.avg_delivery_days AS prev_delivery_days,
            c.avg_delivery_days AS cur_delivery_days,
            p.avg_review_score AS prev_review_score,
            c.avg_review_score AS cur_review_score
        FROM (SELECT * FROM m WHERE purchase_month = ?) p
        FULL OUTER JOIN (SELECT * FROM m WHERE purchase_month = ?) c
            ON p.customer_state = c.customer_state
        """,
        [prev_month, target_month, prev_month, target_month],
    ).fetchdf()

    if reg_df.empty:
        return {
            "total_region_diff_brl": 0.0,
            "top_changed": [],
            "top_drag": [],
            "top_driver": [],
        }

    total_diff = float(reg_df["gmv_diff_brl"].sum())

    def _to_records(sub_df: pd.DataFrame) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for _, row in sub_df.iterrows():
            prev_g = _safe_float(row["prev_gmv_brl"])
            cur_g = _safe_float(row["cur_gmv_brl"])
            diff_g = _safe_float(row["gmv_diff_brl"])
            prev_lr = None if pd.isna(row["prev_late_rate"]) else round(float(row["prev_late_rate"]), 4)
            cur_lr = None if pd.isna(row["cur_late_rate"]) else round(float(row["cur_late_rate"]), 4)
            records.append(
                {
                    "customer_state": str(row["customer_state"]),
                    "prev_orders": _safe_int(row["prev_orders"]),
                    "cur_orders": _safe_int(row["cur_orders"]),
                    "orders_diff": _safe_int(row["cur_orders"]) - _safe_int(row["prev_orders"]),
                    "prev_gmv_brl": round(prev_g, 2),
                    "cur_gmv_brl": round(cur_g, 2),
                    "gmv_diff_brl": round(diff_g, 2),
                    "gmv_pct": round(diff_g / prev_g, 4) if prev_g > 0 else None,
                    "contribution_share": round(diff_g / total_diff, 4)
                    if not math.isclose(total_diff, 0.0, abs_tol=1e-9)
                    else 0.0,
                    "prev_late_rate": prev_lr,
                    "cur_late_rate": cur_lr,
                    "late_rate_diff_pp": round((cur_lr - prev_lr) * 100, 2)
                    if (cur_lr is not None and prev_lr is not None)
                    else None,
                    "cur_delivery_days": None
                    if pd.isna(row["cur_delivery_days"])
                    else round(float(row["cur_delivery_days"]), 2),
                    "cur_review_score": None
                    if pd.isna(row["cur_review_score"])
                    else round(float(row["cur_review_score"]), 3),
                }
            )
        return records

    reg_df["abs_diff"] = reg_df["gmv_diff_brl"].abs()
    top_changed = reg_df.sort_values("abs_diff", ascending=False).head(5)
    top_drag = reg_df[reg_df["gmv_diff_brl"] < 0].sort_values("gmv_diff_brl", ascending=True).head(5)
    top_driver = reg_df[reg_df["gmv_diff_brl"] > 0].sort_values("gmv_diff_brl", ascending=False).head(5)

    return {
        "metric_scope": "订单级实付有效成交额口径（dwd_order_wide，各州变化加和严格等于大盘变化）",
        "total_region_diff_brl": round(total_diff, 2),
        "top_changed": _to_records(top_changed),
        "top_drag": _to_records(top_drag),
        "top_driver": _to_records(top_driver),
    }


def _drilldown_fulfillment_and_reputation(
    con: duckdb.DuckDBPyConnection,
    prev_month: str,
    target_month: str,
    prev_row: pd.Series,
    cur_row: pd.Series,
) -> dict[str, Any]:
    """履约延迟率与口碑评分变化归因（含准时 vs 延迟订单评分剪刀差验证）。"""
    # 1. 目标月与基期低分率（1-2 星差评占比）
    low_score_rows = con.execute(
        """
        SELECT
            purchase_month,
            ROUND(AVG(CASE WHEN review_score <= 2 THEN 1.0 ELSE 0.0 END), 4) AS low_score_rate
        FROM dwd_order_wide
        WHERE order_status = 'delivered'
          AND review_score IS NOT NULL
          AND purchase_month IN (?, ?)
        GROUP BY purchase_month
        """,
        [prev_month, target_month],
    ).fetchall()
    low_map = {str(m): _safe_float(r) for m, r in low_score_rows}
    prev_low_rate = low_map.get(prev_month, 0.0)
    cur_low_rate = low_map.get(target_month, 0.0)

    # 2. 目标月准时单 vs 延迟单口碑剪刀差
    split_rows = con.execute(
        """
        SELECT
            is_late_delivery,
            COUNT(*) AS valid_orders,
            ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
            ROUND(AVG(review_score), 3) AS avg_review_score,
            ROUND(AVG(CASE WHEN review_score <= 2 THEN 1.0 ELSE 0.0 END), 4) AS low_score_rate
        FROM dwd_order_wide
        WHERE order_status = 'delivered'
          AND is_fulfillment_time_valid = 1
          AND purchase_month = ?
        GROUP BY is_late_delivery
        """,
        [target_month],
    ).fetchall()

    on_time_group = {"valid_orders": 0, "avg_delivery_days": None, "avg_review_score": None, "low_score_rate": None}
    late_group = {"valid_orders": 0, "avg_delivery_days": None, "avg_review_score": None, "low_score_rate": None}
    for is_late, cnt, days, score, low_r in split_rows:
        target_dict = late_group if int(is_late) == 1 else on_time_group
        target_dict["valid_orders"] = int(cnt)
        target_dict["avg_delivery_days"] = None if days is None else round(float(days), 2)
        target_dict["avg_review_score"] = None if score is None else round(float(score), 3)
        target_dict["low_score_rate"] = None if low_r is None else round(float(low_r), 4)

    review_gap = None
    if on_time_group["avg_review_score"] is not None and late_group["avg_review_score"] is not None:
        review_gap = round(on_time_group["avg_review_score"] - late_group["avg_review_score"], 3)

    # 3. 目标月延迟率最高 Top 5 州（动态样本门槛，避免极小测试库无结果）
    state_late_df = con.execute(
        """
        SELECT
            COALESCE(customer_state, 'UNKNOWN') AS customer_state,
            COUNT(*) AS valid_orders,
            ROUND(AVG(is_late_delivery * 1.0), 4) AS late_rate,
            ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
            ROUND(AVG(review_score), 3) AS avg_review_score
        FROM dwd_order_wide
        WHERE order_status = 'delivered'
          AND is_fulfillment_time_valid = 1
          AND purchase_month = ?
        GROUP BY COALESCE(customer_state, 'UNKNOWN')
        ORDER BY late_rate DESC, valid_orders DESC
        """,
        [target_month],
    ).fetchdf()
    if not state_late_df.empty:
        filtered_states = state_late_df[state_late_df["valid_orders"] >= 30]
        if filtered_states.empty:
            filtered_states = state_late_df
        worst_late_states = [
            {
                "customer_state": str(r["customer_state"]),
                "valid_orders": int(r["valid_orders"]),
                "late_rate": round(_safe_float(r["late_rate"]), 4),
                "avg_delivery_days": round(_safe_float(r["avg_delivery_days"]), 2),
                "avg_review_score": None if pd.isna(r["avg_review_score"]) else round(float(r["avg_review_score"]), 3),
            }
            for _, r in filtered_states.head(5).iterrows()
        ]
    else:
        worst_late_states = []

    prev_late = _safe_float(prev_row["late_rate"])
    cur_late = _safe_float(cur_row["late_rate"])
    prev_otr = _safe_float(prev_row["on_time_rate"])
    cur_otr = _safe_float(cur_row["on_time_rate"])
    prev_days = _safe_float(prev_row["avg_delivery_days"])
    cur_days = _safe_float(cur_row["avg_delivery_days"])
    prev_score = _safe_float(prev_row["avg_review_score"])
    cur_score = _safe_float(cur_row["avg_review_score"])

    late_diff_pp = round((cur_late - prev_late) * 100, 2)
    score_diff = round(cur_score - prev_score, 3)

    if late_diff_pp > 1.0 and score_diff < -0.03:
        diagnosis = "履约恶化同步传导至口碑下滑：延迟率上升导致差评攀升，履约瓶颈是核心体验拖累。"
    elif late_diff_pp < -1.0 and score_diff > 0.03:
        diagnosis = "履约时效显著修复带动口碑回升：延迟率回落后用户评分同步改善，GMV 波动并非由履约恶化引发，更偏向大促透支/流量周期性回落。"
    elif late_diff_pp > 1.0:
        diagnosis = "履约延迟率环比走高，需警惕后续延迟评价滞后传导至口碑下滑。"
    else:
        diagnosis = "履约时效与评分整体平稳，经营波动主要由需求端流量/客单结构变化驱动。"

    return {
        "prev_on_time_rate": round(prev_otr, 4),
        "cur_on_time_rate": round(cur_otr, 4),
        "on_time_rate_diff_pp": round((cur_otr - prev_otr) * 100, 2),
        "prev_late_rate": round(prev_late, 4),
        "cur_late_rate": round(cur_late, 4),
        "late_rate_diff_pp": late_diff_pp,
        "prev_avg_delivery_days": round(prev_days, 2),
        "cur_avg_delivery_days": round(cur_days, 2),
        "delivery_days_diff": round(cur_days - prev_days, 2),
        "prev_avg_review_score": round(prev_score, 3),
        "cur_avg_review_score": round(cur_score, 3),
        "review_score_diff": score_diff,
        "prev_low_score_rate": round(prev_low_rate, 4),
        "cur_low_score_rate": round(cur_low_rate, 4),
        "low_score_rate_diff_pp": round((cur_low_rate - prev_low_rate) * 100, 2),
        "on_time_vs_late_split": {
            "on_time": on_time_group,
            "late": late_group,
            "review_score_gap": review_gap,
        },
        "worst_late_states": worst_late_states,
        "diagnosis": diagnosis,
    }


def _fmt_pct(val: float | None, signed: bool = True) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:+.2f}%" if signed else f"{val * 100:.2f}%"


def _build_markdown_summary(result: dict[str, Any]) -> str:
    """将确定性计算结果渲染为可直接交付业务/管理层的 Markdown 归因诊断结论。"""
    ov = result["overview"]
    vp = result["volume_price_decomposition"]
    cat = result["category_drilldown"]
    reg = result["region_drilldown"]
    ful = result["fulfillment_and_reputation"]

    direction = "下跌" if ov["mom_gmv_diff_brl"] < 0 else "增长"
    lines: list[str] = [
        f"## 经营异动多维下钻诊断（目标月：`{result['target_month']}` vs 基期：`{result['prev_month']}`）",
        "",
        f"> **选月口径**：{result['selection_reason']}",
        "",
        "### 1. 大盘异动概览（已送达有效实付口径）",
        "",
        "| 指标 | 基期 (`" + result["prev_month"] + "`) | 当期 (`" + result["target_month"] + "`) | 环比变动 | 同比参考 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]

    yoy_fallback = ov.get("yoy_note") or "无去年同期完整经营数据"
    yoy_gmv_str = (
        f"{_fmt_pct(ov['yoy_gmv_pct'])}（对比 `{result['yoy_month']}`）"
        if ov["yoy_gmv_pct"] is not None
        else yoy_fallback
    )
    yoy_ord_str = (
        f"{_fmt_pct(ov['yoy_orders_pct'])}（对比 `{result['yoy_month']}`）"
        if ov["yoy_orders_pct"] is not None
        else yoy_fallback
    )
    lines.extend(
        [
            f"| 有效成交额（BRL） | {ov['prev_gmv_brl']:,.2f} | {ov['cur_gmv_brl']:,.2f} | {ov['mom_gmv_diff_brl']:+,.2f}（{_fmt_pct(ov['mom_gmv_pct'])}） | {yoy_gmv_str} |",
            f"| 有效成交额（CNY·实时汇率） | {ov['prev_gmv_cny_live']:,.2f} | {ov['cur_gmv_cny_live']:,.2f} | {ov['cur_gmv_cny_live'] - ov['prev_gmv_cny_live']:+,.2f} | — |",
            f"| 有效成交额（CNY·历史锚点） | {ov['prev_gmv_cny_hist']:,.2f} | {ov['cur_gmv_cny_hist']:,.2f} | {ov['cur_gmv_cny_hist'] - ov['prev_gmv_cny_hist']:+,.2f} | — |",
            f"| 有效订单数（单） | {ov['prev_orders']:,} | {ov['cur_orders']:,} | {ov['mom_orders_diff']:+,}（{_fmt_pct(ov['mom_orders_pct'])}） | {yoy_ord_str} |",
            f"| 客单价 AOV（BRL） | {ov['prev_aov_brl']:,.2f} | {ov['cur_aov_brl']:,.2f} | {ov['mom_aov_diff_brl']:+,.2f}（{_fmt_pct(ov['mom_aov_pct'])}） | — |",
            f"| 履约延迟率 | {_fmt_pct(ful['prev_late_rate'], False)} | {_fmt_pct(ful['cur_late_rate'], False)} | {ful['late_rate_diff_pp']:+.2f} pp | — |",
            f"| 平均口碑评分（5分制） | {ful['prev_avg_review_score']:.3f} | {ful['cur_avg_review_score']:.3f} | {ful['review_score_diff']:+.3f} | — |",
            "",
            f"### 2. 量价拆解结论（{vp['method']} 无残差分解）",
            "",
            f"- **总变动拆解**：当期有效 GMV 环比{direction} **`{vp['gmv_diff_brl']:+,.2f} BRL`**（`{_fmt_pct(vp['gmv_pct'])}`），主导因子为 **{vp['dominant_driver']}**。",
            f"- **订单量贡献（Volume）**：`{vp['lmdi_volume_effect_brl']:+,.2f} BRL`（占总变动的 **`{vp['lmdi_volume_contribution_share'] * 100:.2f}%`**）。",
            f"- **客单价贡献（Price/AOV）**：`{vp['lmdi_price_effect_brl']:+,.2f} BRL`（占总变动的 **`{vp['lmdi_price_contribution_share'] * 100:.2f}%`**）。",
            f"- **数学一致性校验**：LMDI 分项之和残差 = `{vp['lmdi_residual_brl']:.6f} BRL`；传统加性分解参考（量 `{vp['classic_volume_effect_brl']:+,.2f}` + 价 `{vp['classic_price_effect_brl']:+,.2f}` + 交互项 `{vp['classic_interaction_effect_brl']:+,.2f}`，残差 `{vp['classic_residual_brl']:.6f}`）。",
            "",
            "### 3. 类目增量贡献拆解（明细商品+运费口径）",
            "",
        ]
    )

    if cat["top_drag"]:
        lines.extend(
            [
                "**Top 5 拖累类目（GMV 环比下滑最大）**：",
                "",
                "| 类目 | 基期 GMV (BRL) | 当期 GMV (BRL) | 变动额 (BRL) | 环比增速 | 订单变动 | 当期延迟率 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in cat["top_drag"]:
            lines.append(
                f"| {item['category_cn']} | {item['prev_gmv_brl']:,.2f} | {item['cur_gmv_brl']:,.2f} | "
                f"{item['gmv_diff_brl']:+,.2f} | {_fmt_pct(item['gmv_pct'])} | {item['orders_diff']:+,} | "
                f"{_fmt_pct(item['cur_late_rate'], False)} |"
            )
        lines.append("")

    if cat["top_driver"]:
        lines.extend(
            [
                "**Top 5 拉动类目（GMV 环比逆势增长）**：",
                "",
                "| 类目 | 基期 GMV (BRL) | 当期 GMV (BRL) | 变动额 (BRL) | 环比增速 | 订单变动 | 当期延迟率 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in cat["top_driver"]:
            lines.append(
                f"| {item['category_cn']} | {item['prev_gmv_brl']:,.2f} | {item['cur_gmv_brl']:,.2f} | "
                f"{item['gmv_diff_brl']:+,.2f} | {_fmt_pct(item['gmv_pct'])} | {item['orders_diff']:+,} | "
                f"{_fmt_pct(item['cur_late_rate'], False)} |"
            )
        lines.append("")

    if reg["top_changed"]:
        lines.extend(
            [
                "### 4. 地域（州）变化 Top 5（订单实付口径）",
                "",
                "| 客户所在州 | 基期 GMV (BRL) | 当期 GMV (BRL) | 变动额 (BRL) | 变动贡献占比 | 订单变动 | 延迟率变动 |",
                "| :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in reg["top_changed"]:
            lr_diff = f"{item['late_rate_diff_pp']:+.2f} pp" if item["late_rate_diff_pp"] is not None else "N/A"
            lines.append(
                f"| `{item['customer_state']}` | {item['prev_gmv_brl']:,.2f} | {item['cur_gmv_brl']:,.2f} | "
                f"{item['gmv_diff_brl']:+,.2f} | {item['contribution_share'] * 100:.2f}% | "
                f"{item['orders_diff']:+,} | {lr_diff} |"
            )
        lines.append("")

    split = ful["on_time_vs_late_split"]
    lines.extend(
        [
            "### 5. 履约时效与口碑归因",
            "",
            f"- **核心诊断**：{ful['diagnosis']}",
            f"- **大盘履约变化**：准时率由 `{_fmt_pct(ful['prev_on_time_rate'], False)}` 变为 `{_fmt_pct(ful['cur_on_time_rate'], False)}`（`{ful['on_time_rate_diff_pp']:+.2f} pp`），平均履约天数 `{ful['prev_avg_delivery_days']:.2f}d -> {ful['cur_avg_delivery_days']:.2f}d`（`{ful['delivery_days_diff']:+.2f}d`）。",
            f"- **口碑与差评率**：平均评分 `{ful['prev_avg_review_score']:.3f} -> {ful['cur_avg_review_score']:.3f}`（`{ful['review_score_diff']:+.3f}`），1-2 星差评率 `{_fmt_pct(ful['prev_low_score_rate'], False)} -> {_fmt_pct(ful['cur_low_score_rate'], False)}`（`{ful['low_score_rate_diff_pp']:+.2f} pp`）。",
        ]
    )
    if split["review_score_gap"] is not None:
        lines.append(
            f"- **准时 vs 延迟口碑剪刀差**：当期准时送达单均分 **`{split['on_time']['avg_review_score']:.3f}`**（差评率 `{_fmt_pct(split['on_time']['low_score_rate'], False)}`），"
            f"而延迟送达单均分骤降至 **`{split['late']['avg_review_score']:.3f}`**（差评率 `{_fmt_pct(split['late']['low_score_rate'], False)}`），"
            f"单次延迟直接拉低评分 **`{split['review_score_gap']:.3f}` 分**。"
        )

    if ful["worst_late_states"]:
        top_states_str = "、".join(
            f"`{s['customer_state']}`({s['late_rate'] * 100:.1f}%)" for s in ful["worst_late_states"][:5]
        )
        lines.append(f"- **当期高延迟预警州 Top 5**：{top_states_str}。")

    return "\n".join(lines)


def run_anomaly_drilldown(
    con: duckdb.DuckDBPyConnection,
    target_month: str | None = None,
    min_stable_orders: int = 1000,
) -> dict[str, Any]:
    """运行经营异动多维下钻 Skill，返回完整结构化字典与 Markdown 诊断结论。"""
    monthly_df = con.execute(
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
            delivered_item_price_brl,
            delivered_freight_brl,
            freight_ratio,
            aov_brl,
            valid_fulfillment_orders,
            avg_delivery_days,
            on_time_rate,
            late_rate,
            avg_review_score
        FROM ads_monthly_metrics
        ORDER BY purchase_month
        """
    ).fetchdf()

    fx = _fetch_fx_rates(con)
    resolved_target, prev_month, selection_reason, stable_cnt, notable_anomalies = _select_target_and_prev_month(
        monthly_df,
        target_month=target_month,
        min_stable_orders=min_stable_orders,
    )

    indexed = monthly_df.set_index("purchase_month")
    cur_row = indexed.loc[resolved_target]
    prev_row = indexed.loc[prev_month]

    # 同比参考月（仅当去年同月也满足稳定经营门槛，避免首月极小基数引发百万级失真同比）
    yoy_month_candidate = _prev_year_month(resolved_target)
    yoy_month: str | None = None
    yoy_gmv_diff_brl: float | None = None
    yoy_gmv_pct: float | None = None
    yoy_orders_pct: float | None = None
    yoy_note: str | None = None
    if yoy_month_candidate in indexed.index:
        yoy_row = indexed.loc[yoy_month_candidate]
        yoy_gmv = _safe_float(yoy_row["delivered_gmv_brl"])
        yoy_orders = _safe_int(yoy_row["delivered_orders"])
        if yoy_gmv > 0 and yoy_orders >= min_stable_orders:
            yoy_month = yoy_month_candidate
            cur_gmv_val = _safe_float(cur_row["delivered_gmv_brl"])
            cur_orders_val = _safe_int(cur_row["delivered_orders"])
            yoy_gmv_diff_brl = round(cur_gmv_val - yoy_gmv, 2)
            yoy_gmv_pct = round((cur_gmv_val - yoy_gmv) / yoy_gmv, 4)
            yoy_orders_pct = round((cur_orders_val - yoy_orders) / yoy_orders, 4)
        else:
            yoy_note = f"去年同期 `{yoy_month_candidate}` 仅 {yoy_orders:,} 单（低于稳定期门槛），不具同比可比性"
    else:
        yoy_note = "无去年同期完整经营数据"

    prev_gmv = _safe_float(prev_row["delivered_gmv_brl"])
    cur_gmv = _safe_float(cur_row["delivered_gmv_brl"])
    prev_orders = _safe_int(prev_row["delivered_orders"])
    cur_orders = _safe_int(cur_row["delivered_orders"])

    vp = compute_volume_price_decomposition(
        prev_gmv=prev_gmv,
        cur_gmv=cur_gmv,
        prev_orders=prev_orders,
        cur_orders=cur_orders,
    )
    cat_drill = _drilldown_categories(con, prev_month=prev_month, target_month=resolved_target)
    reg_drill = _drilldown_regions(con, prev_month=prev_month, target_month=resolved_target)
    ful_drill = _drilldown_fulfillment_and_reputation(
        con,
        prev_month=prev_month,
        target_month=resolved_target,
        prev_row=prev_row,
        cur_row=cur_row,
    )

    prev_gmv_cny_live = _safe_float(prev_row["delivered_gmv_cny_live"], prev_gmv * fx["brl_to_cny_live"])
    cur_gmv_cny_live = _safe_float(cur_row["delivered_gmv_cny_live"], cur_gmv * fx["brl_to_cny_live"])
    prev_gmv_cny_hist = _safe_float(prev_row["delivered_gmv_cny_hist"], prev_gmv * fx["brl_to_cny_hist"])
    cur_gmv_cny_hist = _safe_float(cur_row["delivered_gmv_cny_hist"], cur_gmv * fx["brl_to_cny_hist"])

    prev_aov_display = _safe_float(prev_row["aov_brl"], vp["prev_aov_exact_brl"])
    cur_aov_display = _safe_float(cur_row["aov_brl"], vp["cur_aov_exact_brl"])

    overview = {
        "prev_gmv_brl": round(prev_gmv, 2),
        "cur_gmv_brl": round(cur_gmv, 2),
        "mom_gmv_diff_brl": round(cur_gmv - prev_gmv, 2),
        "mom_gmv_pct": round((cur_gmv - prev_gmv) / prev_gmv, 4) if prev_gmv > 0 else None,
        "prev_gmv_cny_live": round(prev_gmv_cny_live, 2),
        "cur_gmv_cny_live": round(cur_gmv_cny_live, 2),
        "prev_gmv_cny_hist": round(prev_gmv_cny_hist, 2),
        "cur_gmv_cny_hist": round(cur_gmv_cny_hist, 2),
        "prev_orders": prev_orders,
        "cur_orders": cur_orders,
        "mom_orders_diff": cur_orders - prev_orders,
        "mom_orders_pct": round((cur_orders - prev_orders) / prev_orders, 4) if prev_orders > 0 else None,
        "prev_aov_brl": round(prev_aov_display, 2),
        "cur_aov_brl": round(cur_aov_display, 2),
        "mom_aov_diff_brl": round(cur_aov_display - prev_aov_display, 2),
        "mom_aov_pct": round((cur_aov_display - prev_aov_display) / prev_aov_display, 4)
        if prev_aov_display > 0
        else None,
        "yoy_gmv_diff_brl": yoy_gmv_diff_brl,
        "yoy_gmv_pct": yoy_gmv_pct,
        "yoy_orders_pct": yoy_orders_pct,
        "yoy_note": yoy_note,
        "prev_repeat_rate": round(_safe_float(prev_row["repeat_purchase_rate"]), 4),
        "cur_repeat_rate": round(_safe_float(cur_row["repeat_purchase_rate"]), 4),
    }

    result: dict[str, Any] = {
        "skill_name": "anomaly_drilldown",
        "target_month": resolved_target,
        "prev_month": prev_month,
        "yoy_month": yoy_month,
        "min_stable_orders": min_stable_orders,
        "stable_months_count": stable_cnt,
        "selection_reason": selection_reason,
        "fx_rates": fx,
        "overview": overview,
        "volume_price_decomposition": vp,
        "category_drilldown": cat_drill,
        "region_drilldown": reg_drill,
        "fulfillment_and_reputation": ful_drill,
        "notable_anomalies": notable_anomalies,
    }
    result["markdown_summary"] = _build_markdown_summary(result)
    return result


def main() -> None:
    con = duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)
    try:
        res = run_anomaly_drilldown(con)
        print(res["markdown_summary"])
    finally:
        con.close()


if __name__ == "__main__":
    main()
