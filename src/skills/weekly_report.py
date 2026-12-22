"""Day 5 Skill 3：一键自动化经营诊断周报/月报生成引擎。

核心能力：
    1. 确定性聚合大盘全链路核心 KPI（BRL + CNY 实时/历史双口径、运费占比、自然人去重复购率、履约与口碑）。
    2. 生成稳定经营期月度趋势透视表与 Top 10 核心贡献类目盘点（自动预警高 GMV 低体验类目）。
    3. 复用 Skill 1（`run_anomaly_drilldown`）嵌入异动量价拆解与多维归因。
    4. 复用 Skill 2（`run_merchant_strategy(export_report=False)`）嵌入 B 端商家分层治理与流量扶持收益测算。
    5. 自动导出面向管理层的交付级文档 `docs/自动化经营诊断报告.md`（零占位符、可直接发送业务方）。

命令行运行示例：
    uv run python -m src.skills.weekly_report
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.skills.anomaly_drilldown import run_anomaly_drilldown
from src.skills.merchant_strategy import run_merchant_strategy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "warehouse.duckdb"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "自动化经营诊断报告.md"


def _fetch_fx_snapshot(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """查询双口径汇率快照元信息。"""
    info: dict[str, Any] = {
        "brl_to_cny_live": 1.1841,
        "brl_to_cny_hist": 1.95,
        "live_source": "default_fallback",
        "fetched_at_utc": "N/A",
    }
    try:
        rows = con.execute(
            """
            SELECT rate_code, rate, source, fetched_at_utc
            FROM ods_crawled_fx_rates
            WHERE rate_code IN ('BRL_TO_CNY_LIVE', 'BRL_TO_CNY_HIST_2017_2018')
            """
        ).fetchall()
        for code, rate, source, ts in rows:
            if code == "BRL_TO_CNY_LIVE" and rate is not None:
                info["brl_to_cny_live"] = float(rate)
                info["live_source"] = str(source or "unknown")
                info["fetched_at_utc"] = str(ts or "N/A")
            elif code == "BRL_TO_CNY_HIST_2017_2018" and rate is not None:
                info["brl_to_cny_hist"] = float(rate)
    except duckdb.Error:
        pass
    return info


def _compute_platform_kpis(con: duckdb.DuckDBPyConnection, fx: dict[str, Any]) -> dict[str, Any]:
    """基于 dwd_order_wide 计算全周期确定性大盘核心 KPI。"""
    row = con.execute(
        """
        WITH buyer_orders AS (
            SELECT
                customer_unique_id,
                COUNT(*) AS delivered_cnt
            FROM dwd_order_wide
            WHERE order_status = 'delivered'
              AND customer_unique_id IS NOT NULL
            GROUP BY customer_unique_id
        ),
        repeat_agg AS (
            SELECT
                COUNT(*) AS unique_delivered_buyers,
                SUM(CASE WHEN delivered_cnt >= 2 THEN 1 ELSE 0 END) AS repeat_delivered_buyers
            FROM buyer_orders
        )
        SELECT
            MIN(purchase_date) AS min_date,
            MAX(purchase_date) AS max_date,
            COUNT(*) AS total_orders,
            SUM(CASE WHEN order_status = 'delivered' THEN 1 ELSE 0 END) AS delivered_orders,
            ROUND(SUM(payment_brl), 2) AS gross_gmv_brl,
            ROUND(SUM(CASE WHEN order_status = 'delivered' THEN payment_brl ELSE 0 END), 2) AS delivered_gmv_brl,
            ROUND(SUM(CASE WHEN order_status = 'delivered' THEN payment_cny_live ELSE 0 END), 2) AS delivered_gmv_cny_live,
            ROUND(SUM(CASE WHEN order_status = 'delivered' THEN payment_cny_hist ELSE 0 END), 2) AS delivered_gmv_cny_hist,
            ROUND(SUM(CASE WHEN order_status = 'delivered' THEN item_price_brl ELSE 0 END), 2) AS delivered_item_price_brl,
            ROUND(SUM(CASE WHEN order_status = 'delivered' THEN freight_brl ELSE 0 END), 2) AS delivered_freight_brl,
            SUM(is_fulfillment_time_valid) AS valid_fulfillment_orders,
            ROUND(AVG(CASE WHEN is_fulfillment_time_valid = 1 THEN delivery_days END), 2) AS avg_delivery_days,
            ROUND(AVG(CASE WHEN is_fulfillment_time_valid = 1 THEN 1.0 - is_late_delivery END), 4) AS on_time_rate,
            ROUND(AVG(CASE WHEN is_fulfillment_time_valid = 1 THEN is_late_delivery * 1.0 END), 4) AS late_rate,
            ROUND(AVG(CASE WHEN order_status = 'delivered' THEN review_score END), 3) AS avg_review_score,
            ROUND(AVG(CASE WHEN order_status = 'delivered' AND review_score IS NOT NULL THEN CASE WHEN review_score <= 2 THEN 1.0 ELSE 0.0 END END), 4) AS low_score_rate,
            ra.unique_delivered_buyers,
            ra.repeat_delivered_buyers
        FROM dwd_order_wide
        CROSS JOIN repeat_agg ra
        GROUP BY ra.unique_delivered_buyers, ra.repeat_delivered_buyers
        """
    ).fetchone()

    if row is None:
        raise ValueError("dwd_order_wide 表为空，无法生成经营诊断报告。")

    (
        min_date,
        max_date,
        total_orders,
        delivered_orders,
        gross_gmv_brl,
        delivered_gmv_brl,
        delivered_gmv_cny_live,
        delivered_gmv_cny_hist,
        delivered_item_price_brl,
        delivered_freight_brl,
        valid_fulfillment_orders,
        avg_delivery_days,
        on_time_rate,
        late_rate,
        avg_review_score,
        low_score_rate,
        unique_buyers,
        repeat_buyers,
    ) = row

    total_orders = int(total_orders or 0)
    delivered_orders = int(delivered_orders or 0)
    gross_gmv = float(gross_gmv_brl or 0.0)
    deliv_gmv = float(delivered_gmv_brl or 0.0)
    item_price = float(delivered_item_price_brl or 0.0)
    freight = float(delivered_freight_brl or 0.0)
    unique_buyers = int(unique_buyers or 0)
    repeat_buyers = int(repeat_buyers or 0)

    cny_live = float(delivered_gmv_cny_live) if delivered_gmv_cny_live is not None else deliv_gmv * fx["brl_to_cny_live"]
    cny_hist = float(delivered_gmv_cny_hist) if delivered_gmv_cny_hist is not None else deliv_gmv * fx["brl_to_cny_hist"]

    freight_ratio = freight / (item_price + freight) if (item_price + freight) > 0 else 0.0
    aov_brl = deliv_gmv / delivered_orders if delivered_orders > 0 else 0.0
    completion_rate = delivered_orders / total_orders if total_orders > 0 else 0.0
    repeat_rate = repeat_buyers / unique_buyers if unique_buyers > 0 else 0.0

    return {
        "date_range": f"{min_date} 至 {max_date}",
        "total_orders": total_orders,
        "delivered_orders": delivered_orders,
        "order_completion_rate": round(completion_rate, 4),
        "gross_gmv_brl": round(gross_gmv, 2),
        "delivered_gmv_brl": round(deliv_gmv, 2),
        "delivered_gmv_cny_live": round(cny_live, 2),
        "delivered_gmv_cny_hist": round(cny_hist, 2),
        "delivered_item_price_brl": round(item_price, 2),
        "delivered_freight_brl": round(freight, 2),
        "freight_ratio": round(freight_ratio, 4),
        "aov_brl": round(aov_brl, 2),
        "unique_delivered_buyers": unique_buyers,
        "repeat_delivered_buyers": repeat_buyers,
        "lifecycle_repeat_rate": round(repeat_rate, 4),
        "valid_fulfillment_orders": int(valid_fulfillment_orders or 0),
        "avg_delivery_days": round(float(avg_delivery_days or 0.0), 2),
        "on_time_rate": round(float(on_time_rate or 0.0), 4),
        "late_rate": round(float(late_rate or 0.0), 4),
        "avg_review_score": round(float(avg_review_score or 0.0), 3),
        "low_score_rate": round(float(low_score_rate or 0.0), 4),
    }


def _fetch_monthly_trend(con: duckdb.DuckDBPyConnection, fx: dict[str, Any]) -> dict[str, Any]:
    """读取月度趋势并补充环比增速，区分稳定经营期与截尾噪音月。"""
    df = con.execute(
        """
        SELECT
            purchase_month,
            total_orders,
            delivered_orders,
            delivered_gmv_brl,
            delivered_gmv_cny_live,
            delivered_gmv_cny_hist,
            aov_brl,
            on_time_rate,
            late_rate,
            avg_review_score,
            repeat_purchase_rate
        FROM ads_monthly_metrics
        ORDER BY purchase_month
        """
    ).fetchdf()

    stable_df = df[df["delivered_orders"] >= 1000].copy().reset_index(drop=True)
    if stable_df.empty:
        stable_df = df[df["delivered_orders"] > 0].copy().reset_index(drop=True)

    stable_df["prev_gmv"] = stable_df["delivered_gmv_brl"].shift(1)
    stable_df["mom_gmv_pct"] = (stable_df["delivered_gmv_brl"] - stable_df["prev_gmv"]) / stable_df["prev_gmv"].replace(
        0, pd.NA
    )

    records: list[dict[str, Any]] = []
    for _, r in stable_df.iterrows():
        gmv_brl = float(r["delivered_gmv_brl"] or 0.0)
        cny_live = float(r["delivered_gmv_cny_live"]) if pd.notna(r["delivered_gmv_cny_live"]) else gmv_brl * fx["brl_to_cny_live"]
        records.append(
            {
                "purchase_month": str(r["purchase_month"]),
                "delivered_orders": int(r["delivered_orders"] or 0),
                "delivered_gmv_brl": round(gmv_brl, 2),
                "delivered_gmv_cny_live": round(cny_live, 2),
                "mom_gmv_pct": None if pd.isna(r["mom_gmv_pct"]) else round(float(r["mom_gmv_pct"]), 4),
                "aov_brl": round(float(r["aov_brl"] or 0.0), 2),
                "on_time_rate": None if pd.isna(r["on_time_rate"]) else round(float(r["on_time_rate"]), 4),
                "late_rate": None if pd.isna(r["late_rate"]) else round(float(r["late_rate"]), 4),
                "avg_review_score": None if pd.isna(r["avg_review_score"]) else round(float(r["avg_review_score"]), 3),
                "repeat_purchase_rate": round(float(r["repeat_purchase_rate"] or 0.0), 4),
            }
        )

    excluded_months = [
        str(m)
        for m in df["purchase_month"].tolist()
        if str(m) not in {rec["purchase_month"] for rec in records}
    ]

    latest_complete = records[-1] if records else None
    peak_month = max(records, key=lambda x: x["delivered_gmv_brl"]) if records else None

    return {
        "stable_months": records,
        "excluded_noise_months": excluded_months,
        "latest_complete_month": latest_complete,
        "peak_gmv_month": peak_month,
    }


def _fetch_top_categories(con: duckdb.DuckDBPyConnection, fx: dict[str, Any], limit: int = 10) -> dict[str, Any]:
    """查询 Top 10 贡献类目，并识别高 GMV 低体验警戒类目。"""
    total_cat_gmv = float(
        con.execute("SELECT COALESCE(SUM(gmv_brl), 0.0) FROM ads_category_metrics").fetchone()[0] or 0.0
    )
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

    top_items: list[dict[str, Any]] = []
    watch_items: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        gmv_brl = float(r["gmv_brl"] or 0.0)
        # ads_category_metrics.gmv_brl 为商品+运费口径，而 gmv_cny_live 为纯商品价折算；
        # 展示给管理层时按同一含运费口径乘以实时汇率，确保 BRL 与 CNY 列可互相复核。
        gmv_cny_live_aligned = round(gmv_brl * fx["brl_to_cny_live"], 2)
        item_gmv_cny_live = float(r["gmv_cny_live"]) if pd.notna(r["gmv_cny_live"]) else gmv_cny_live_aligned
        otr = float(r["on_time_rate"] or 0.0)
        score = float(r["avg_review_score"] or 0.0)
        rec = {
            "category_cn": str(r["category_cn"]),
            "category_en": str(r["category_en"]),
            "delivered_orders": int(r["delivered_orders"] or 0),
            "item_sold_cnt": int(r["item_sold_cnt"] or 0),
            "seller_cnt": int(r["seller_cnt"] or 0),
            "gmv_brl": round(gmv_brl, 2),
            "gmv_cny_live": gmv_cny_live_aligned,
            "item_gmv_cny_live": round(item_gmv_cny_live, 2),
            "gmv_share": round(gmv_brl / total_cat_gmv, 4) if total_cat_gmv > 0 else 0.0,
            "avg_price_brl": round(float(r["avg_price_brl"] or 0.0), 2),
            "freight_ratio": round(float(r["freight_ratio"] or 0.0), 4),
            "on_time_rate": round(otr, 4),
            "avg_review_score": round(score, 3),
        }
        top_items.append(rec)
        if score < 4.0 or otr < 0.91:
            watch_items.append(rec)

    top_share = sum(x["gmv_share"] for x in top_items)
    return {
        "total_category_gmv_brl": round(total_cat_gmv, 2),
        "top_10_gmv_share": round(top_share, 4),
        "top_categories": top_items,
        "low_experience_watch_categories": watch_items,
    }


def _build_management_markdown(report: dict[str, Any]) -> str:
    """组装可直接发给业务管理层的自动化经营诊断报告 Markdown。"""
    kpi = report["kpis"]
    fx = report["fx_rates"]
    trend = report["monthly_trend"]
    cats = report["top_categories"]
    anom = report["anomaly_drilldown"]
    strat = report["merchant_strategy"]

    base_sim = strat["traffic_simulation"]["scenarios"]["base"]
    cons_sim = strat["traffic_simulation"]["scenarios"]["conservative"]
    opt_sim = strat["traffic_simulation"]["scenarios"]["optimistic"]
    tier_map = {t["merchant_tier"]: t for t in strat["tier_summary"]}

    peak = trend["peak_gmv_month"]
    latest = trend["latest_complete_month"]

    lines: list[str] = [
        "# 电商平台自动化经营诊断报告（管理层月度/周期复盘）",
        "",
        f"> **报告生成时间（UTC）**：`{report['generated_at_utc']}`  |  **数据覆盖区间**：`{kpi['date_range']}`  |  **双口径汇率**：实时 `1 BRL = {fx['brl_to_cny_live']:.4f} CNY`（来源 `{fx['live_source']}`），2017–2018 历史锚点 `1 BRL = {fx['brl_to_cny_hist']:.2f} CNY`",
        "",
        "---",
        "",
        "## 一、管理层核心结论（TL;DR）",
        "",
        f"1. **大盘交易规模**：全周期累计下单 **`{kpi['total_orders']:,}` 单**（广义实付 `{kpi['gross_gmv_brl']:,.2f} BRL`），有效已送达 **`{kpi['delivered_orders']:,}` 单**（履约完成率 `{kpi['order_completion_rate'] * 100:.2f}%`），有效成交额 **`{kpi['delivered_gmv_brl']:,.2f} BRL`**（折合实时人民币 **`{kpi['delivered_gmv_cny_live']:,.2f} CNY`** / 历史锚点 **`{kpi['delivered_gmv_cny_hist']:,.2f} CNY`**）。",
        f"2. **结构与体验瓶颈**：平台运费占比达 **`{kpi['freight_ratio'] * 100:.2f}%`**、有效履约延迟率 **`{kpi['late_rate'] * 100:.2f}%`**（平均送达 `{kpi['avg_delivery_days']:.2f}` 天）、自然人去重复购率仅 **`{kpi['lifecycle_repeat_rate'] * 100:.2f}%`**（`{kpi['repeat_delivered_buyers']:,} / {kpi['unique_delivered_buyers']:,}`），说明“履约体验不稳定 + 优质商家曝光不足”是制约复购的核心短板。",
        f"3. **经营异动归因焦点**：系统在稳定经营期自动锁定波动最剧烈月 **`{anom['target_month']}`**（较 `{anom['prev_month']}` 变动 `{anom['overview']['mom_gmv_diff_brl']:+,.2f} BRL` / `{anom['overview']['mom_gmv_pct'] * 100:+.2f}%`），LMDI 量价拆解确认 **{anom['volume_price_decomposition']['dominant_driver']}**（订单量贡献 `{anom['volume_price_decomposition']['lmdi_volume_contribution_share'] * 100:.1f}%`，客单价贡献 `{anom['volume_price_decomposition']['lmdi_price_contribution_share'] * 100:.1f}%`）。",
        f"4. **B 端商家增长抓手**：将平台 15% 推荐曝光池从 `C_履约风险预警` 及低效位同类目重分配至 `A_高潜待扶持` 商家，中性情景预计贡献纯商品增量 GMV **`+{base_sim['incremental_gmv_brl']:,.2f} BRL`**（`+{base_sim['incremental_gmv_cny_live']:,.2f} CNY` 实时），同时推动全平台履约准时率提升 **`{base_sim['on_time_rate_lift_pp']:+.2f} pp`**、评分提升 **`{base_sim['review_score_lift']:+.4f}` 分**。",
        "",
        "---",
        "",
        "## 二、大盘核心 KPI 仪表盘（全周期双口径对齐）",
        "",
        "| 核心维度 | 指标名称 | 实测数值 | 口径说明 |",
        "| :--- | :--- | ---: | :--- |",
        f"| 交易规模 | 全状态下单实付（广义 GMV） | `{kpi['gross_gmv_brl']:,.2f} BRL` | 含未送达/取消单，衡量流量与下单盘子 |",
        f"| 交易规模 | **有效已送达成交额（BRL）** | **`{kpi['delivered_gmv_brl']:,.2f} BRL`** | `order_status = 'delivered'` 实付口径 |",
        f"| 交易规模 | 有效成交额（CNY·实时汇率） | `{kpi['delivered_gmv_cny_live']:,.2f} CNY` | 按最新汇率 `1 BRL = {fx['brl_to_cny_live']:.4f} CNY` 折算 |",
        f"| 交易规模 | 有效成交额（CNY·历史锚点） | `{kpi['delivered_gmv_cny_hist']:,.2f} CNY` | 按交易期历史锚点 `1 BRL = {fx['brl_to_cny_hist']:.2f} CNY` 折算 |",
        f"| 成本结构 | 纯商品额 / 运费占比 | `{kpi['delivered_item_price_brl']:,.2f} BRL` / `{kpi['freight_ratio'] * 100:.2f}%` | 评估商家价格力时已剥离地理运费干扰 |",
        f"| 订单质量 | 有效订单数 / 客单价 AOV | `{kpi['delivered_orders']:,}` 单 / `{kpi['aov_brl']:,.2f} BRL` | 严格 1 行 1 单无扇出聚合 |",
        f"| 用户粘性 | 自然人买家数 / 周期复购率 | `{kpi['unique_delivered_buyers']:,}` 人 / `{kpi['lifecycle_repeat_rate'] * 100:.2f}%` | 按 `customer_unique_id` 去重（非订单级 ID） |",
        f"| 履约体验 | 有效履约准时率 / 平均送达 | `{kpi['on_time_rate'] * 100:.2f}%` / `{kpi['avg_delivery_days']:.2f} 天` | 仅统计 `is_fulfillment_time_valid = 1` 净样本 |",
        f"| 平台口碑 | 平均评分 / 1-2星差评率 | `{kpi['avg_review_score']:.3f} / 5.0` / `{kpi['low_score_rate'] * 100:.2f}%` | 已送达且有评价订单均值 |",
        "",
        "---",
        "",
        "## 三、稳定经营期月度趋势洞察",
        "",
    ]

    if peak and latest:
        lines.append(
            f"- **峰值与最新完整月**：稳定经营期峰值月为 **`{peak['purchase_month']}`**（`{peak['delivered_gmv_brl']:,.2f} BRL`，`{peak['delivered_orders']:,}` 单）；最新完整经营月为 **`{latest['purchase_month']}`**（`{latest['delivered_gmv_brl']:,.2f} BRL`，准时率 `{(latest['on_time_rate'] or 0) * 100:.2f}%`，评分 `{latest['avg_review_score'] or 0:.3f}`）。"
        )
    if trend["excluded_noise_months"]:
        excluded_str = "、".join(f"`{m}`" for m in trend["excluded_noise_months"])
        lines.append(f"- **噪音月隔离说明**：以下冷启动/截尾月份单量不足 1,000 单，已从环比趋势与异动自动扫描中隔离：{excluded_str}。")

    lines.extend(
        [
            "",
            "| 月份 | 有效订单 | 有效 GMV (BRL) | 有效 GMV (CNY·实时) | GMV 环比 | AOV (BRL) | 履约准时率 | 延迟率 | 平均评分 | 月度复购率 |",
            "| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in trend["stable_months"]:
        if m["mom_gmv_pct"] is None:
            mom_str = "基期"
        else:
            arrow = "▲" if m["mom_gmv_pct"] >= 0 else "▼"
            mom_str = f"{arrow} {m['mom_gmv_pct'] * 100:+.2f}%"
        otr_s = f"{m['on_time_rate'] * 100:.2f}%" if m["on_time_rate"] is not None else "N/A"
        late_s = f"{m['late_rate'] * 100:.2f}%" if m["late_rate"] is not None else "N/A"
        score_s = f"{m['avg_review_score']:.3f}" if m["avg_review_score"] is not None else "N/A"
        lines.append(
            f"| `{m['purchase_month']}` | {m['delivered_orders']:,} | {m['delivered_gmv_brl']:,.2f} | "
            f"{m['delivered_gmv_cny_live']:,.2f} | {mom_str} | {m['aov_brl']:,.2f} | "
            f"{otr_s} | {late_s} | {score_s} | {m['repeat_purchase_rate'] * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 四、Top 10 核心贡献类目盘点（合计占全平台 `{cats['top_10_gmv_share'] * 100:.2f}%`）",
            "",
            "| 排名 | 中文标准类目 | 有效订单 | 商家数 | 成交额 (BRL) | 成交额 (CNY·实时) | 大盘占比 | 均价 (BRL) | 运费占比 | 准时率 | 平均评分 |",
            "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for idx, c in enumerate(cats["top_categories"], start=1):
        lines.append(
            f"| {idx} | {c['category_cn']} | {c['delivered_orders']:,} | {c['seller_cnt']:,} | "
            f"{c['gmv_brl']:,.2f} | {c['gmv_cny_live']:,.2f} | {c['gmv_share'] * 100:.2f}% | "
            f"{c['avg_price_brl']:,.2f} | {c['freight_ratio'] * 100:.2f}% | "
            f"{c['on_time_rate'] * 100:.2f}% | {c['avg_review_score']:.3f} |"
        )

    if cats["low_experience_watch_categories"]:
        watch_desc = "、".join(
            f"**{c['category_cn']}**（评分 `{c['avg_review_score']:.3f}` / 准时率 `{c['on_time_rate'] * 100:.2f}%`）"
            for c in cats["low_experience_watch_categories"]
        )
        lines.extend(
            [
                "",
                f"> **品类体验警戒**：在 Top 10 核心主力类目中，{watch_desc} 的口碑或履约指标低于健康阈值（评分 < 4.0 或准时率 < 91%），建议品类运营优先针对上述类目的高差评/高延迟商家开展专项排查。",
            ]
        )

    # 降级嵌入异动诊断的 Markdown 标题层级，避免出现连续重复二级标题与内部术语
    embedded_anom_lines: list[str] = []
    for raw_line in anom["markdown_summary"].splitlines():
        if raw_line.startswith("## 经营异动多维下钻诊断"):
            continue
        if raw_line.startswith("### "):
            embedded_anom_lines.append("### 5." + raw_line[4:])
        else:
            embedded_anom_lines.append(raw_line)
    embedded_anom_md = "\n".join(embedded_anom_lines).lstrip("\n")

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 五、经营异动多维下钻与量价归因（焦点月：`{anom['target_month']}` vs `{anom['prev_month']}`）",
            "",
            embedded_anom_md,
            "",
            "---",
            "",
            "## 六、B 端商家健康度分层与流量扶持建议",
            "",
            "| 商家层级 | 商家数 | 商家占比 | 纯商品 GMV (BRL) | GMV 占比 | 均值准时率 | 均值价格指数 | 均值评分 | 核心分发动作 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for t in strat["tier_summary"]:
        lines.append(
            f"| `{t['merchant_tier']}` | {t['merchant_count']:,} | {t['merchant_share'] * 100:.2f}% | "
            f"{t['gmv_brl']:,.2f} | {t['gmv_share'] * 100:.2f}% | {t['avg_on_time_rate'] * 100:.2f}% | "
            f"{t['avg_price_index']:.3f} | {t['avg_review_score']:.3f} | {t['traffic_action']} |"
        )

    lines.extend(
        [
            "",
            "### 15% 推荐曝光重分配收益预测汇总",
            "",
            "| 预测情景 | 预期新增订单 | 增量 GMV (BRL) | 增量 GMV (CNY·实时) | 增量 GMV (CNY·历史) | 平台准时率变化 | 平台评分变化 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| {cons_sim['label']} | +{cons_sim['incremental_orders']:,.1f} | +{cons_sim['incremental_gmv_brl']:,.2f} | +{cons_sim['incremental_gmv_cny_live']:,.2f} | +{cons_sim['incremental_gmv_cny_hist']:,.2f} | {cons_sim['on_time_rate_lift_pp']:+.2f} pp | {cons_sim['review_score_lift']:+.4f} |",
            f"| **{base_sim['label']}** | **+{base_sim['incremental_orders']:,.1f}** | **+{base_sim['incremental_gmv_brl']:,.2f}** | **+{base_sim['incremental_gmv_cny_live']:,.2f}** | **+{base_sim['incremental_gmv_cny_hist']:,.2f}** | **{base_sim['on_time_rate_lift_pp']:+.2f} pp** | **{base_sim['review_score_lift']:+.4f}** |",
            f"| {opt_sim['label']} | +{opt_sim['incremental_orders']:,.1f} | +{opt_sim['incremental_gmv_brl']:,.2f} | +{opt_sim['incremental_gmv_cny_live']:,.2f} | +{opt_sim['incremental_gmv_cny_hist']:,.2f} | {opt_sim['on_time_rate_lift_pp']:+.2f} pp | {opt_sim['review_score_lift']:+.4f} |",
            "",
            "### 下阶段管理层优先级行动清单",
            "",
            f"- **P0（本周立项 · 风险止血）**：对 `C_履约风险预警` 中单量最大的 Top 10 商家（占全部风险层订单量的 `{strat['top_c_risk_order_concentration'] * 100:.2f}%`）启动推荐降权与 14 天履约整改，优先堵住延迟率对全平台口碑的持续失血。",
            f"- **P1（2 周内 AB 实验 · 增量提效）**：围绕 `A_高潜待扶持` 共 `{tier_map.get('A_高潜待扶持', {}).get('merchant_count', 0)}` 家优质商家（首批聚焦 Top 15 白名单），开启 10% 用户分桶搜推提权实验，验证中性情景 `+{base_sim['incremental_gmv_brl']:,.2f} BRL` 增量 GMV 与履约正向收益，并部署爆单熔断护栏。",
            f"- **P2（月度持续治理 · 价格力优化）**：针对占纯商品 GMV `{tier_map.get('B_价格虚高待调价', {}).get('gmv_share', 0) * 100:.2f}%` 的 `B_价格虚高待调价` 商家推出价格力诊断工具与大促补贴券，同时完善大促后次月（如 12 月）的返场复购承接机制，平滑大促后流量陡降。",
        ]
    )

    return "\n".join(lines)


def generate_management_report(
    con: duckdb.DuckDBPyConnection,
    export_path: Path | None = None,
    target_month: str | None = None,
) -> dict[str, Any]:
    """一键聚合大盘 KPI、月度趋势、Top 类目、异动归因与商家策略，导出自动化经营诊断报告。"""
    fx = _fetch_fx_snapshot(con)
    kpis = _compute_platform_kpis(con, fx=fx)
    monthly_trend = _fetch_monthly_trend(con, fx=fx)
    top_categories = _fetch_top_categories(con, fx=fx, limit=10)
    anomaly_result = run_anomaly_drilldown(con, target_month=target_month)
    merchant_result = run_merchant_strategy(con, export_report=False)

    target_export = Path(export_path) if export_path is not None else DEFAULT_REPORT_PATH
    result: dict[str, Any] = {
        "skill_name": "weekly_report",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "export_path": str(target_export),
        "fx_rates": fx,
        "kpis": kpis,
        "monthly_trend": monthly_trend,
        "top_categories": top_categories,
        "anomaly_drilldown": anomaly_result,
        "merchant_strategy": merchant_result,
    }
    markdown_report = _build_management_markdown(result)
    result["markdown_report"] = markdown_report

    target_export.parent.mkdir(parents=True, exist_ok=True)
    target_export.write_text(markdown_report, encoding="utf-8")

    return result


def main() -> None:
    con = duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)
    try:
        res = generate_management_report(con)
        print(f"已导出管理层自动化经营诊断报告：{res['export_path']}")
        print(
            f"有效成交额：{res['kpis']['delivered_gmv_brl']:,.2f} BRL "
            f"（实时 {res['kpis']['delivered_gmv_cny_live']:,.2f} CNY / 历史 {res['kpis']['delivered_gmv_cny_hist']:,.2f} CNY）"
        )
    finally:
        con.close()


if __name__ == "__main__":
    main()
