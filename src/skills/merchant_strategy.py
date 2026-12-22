"""Day 5 Skill 2：B 端商家分层诊断与流量扶持收益仿真（确定性策略评估模型）。

业务目标（对齐电商推荐与商家增长策略）：
    1. 基于 ads_merchant_health 统计五大商家层级（S/A/B/C/D）的结构占比、GMV 贡献、
       履约准时率、价格力指数、口碑评分与差评率，定位“优质低曝光”与“高曝光低体验”的供需错配。
    2. 精准圈选 Top 15 `A_高潜待扶持` 重点扶持白名单 与 Top 10 `C_履约风险预警` 降权治理名单。
    3. 构建可解释的“15% 推荐曝光池同类目重分配”仿真模型（保守 / 中性 / 乐观三档情景 + 敏感性矩阵），
       确定性测算预期增量 GMV（BRL & CNY 双口径）、履约准时率提升百分点与评分提升幅度。
    4. 支持一键导出面向业务与管理层的专题复盘报告 `docs/商家分层流量扶持策略复盘.md`。

命令行运行示例：
    uv run python -m src.skills.merchant_strategy
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "warehouse.duckdb"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "商家分层流量扶持策略复盘.md"

TIER_ORDER: tuple[str, ...] = (
    "S_头部标杆",
    "A_高潜待扶持",
    "B_价格虚高待调价",
    "C_履约风险预警",
    "D_长尾冷启观察",
)

TIER_POLICY_META: dict[str, dict[str, str]] = {
    "S_头部标杆": {
        "positioning": "平台核心基本盘（高单量 + 高履约 + 稳口碑）",
        "traffic_action": "稳定核心自然与推荐流量，优先承接大促主会场，避免频繁波动",
    },
    "A_高潜待扶持": {
        "positioning": "质优价优但曝光不足（高准时率 + 高评分 + 高价格力）",
        "traffic_action": "作为推荐流量重分配核心承接池，给予搜推加权、精选标签与冷启助推",
    },
    "B_价格虚高待调价": {
        "positioning": "履约与口碑尚可但定价显著高于类目中位价",
        "traffic_action": "温和引导调价或匹配满减/大促补贴券，价格力达标后晋级扶持池",
    },
    "C_履约风险预警": {
        "positioning": "高延迟或高差评风险供给，直接拉低平台体验与留存",
        "traffic_action": "立即实施推荐降权与限流，下发 14 天履约整改单，达标后解除限制",
    },
    "D_长尾冷启观察": {
        "positioning": "近周期成交 < 10 单的新入驻或长尾商家",
        "traffic_action": "纳入赛马冷启池小流量试探，考核首 10 单准时率与评分择优晋级",
    },
}

# 可解释的三档推荐流量重分配情景假设（按同类目坑位重分配口径）
SCENARIO_ASSUMPTIONS: tuple[dict[str, Any], ...] = (
    {
        "key": "conservative",
        "label": "保守情景（Conservative）",
        "ctr_cvr_lift": 0.12,
        "fulfillment_retention_lift": 0.02,
        "price_and_capacity_factor": 0.94,
        "a_otr_capacity_drag": 0.003,
        "a_score_capacity_drag": 0.02,
        "rationale": "仅考虑价格力与评分带来的基础转化提升（+12%），并计入 6% 客单结构折让与产能爬坡损耗。",
    },
    {
        "key": "base",
        "label": "中性情景（Base）",
        "ctr_cvr_lift": 0.22,
        "fulfillment_retention_lift": 0.03,
        "price_and_capacity_factor": 0.96,
        "a_otr_capacity_drag": 0.002,
        "a_score_capacity_drag": 0.01,
        "rationale": "推荐系统结合类目相关性匹配 + 优质口碑背书实现稳健转化提升（+22%），承接效率达 96%。",
    },
    {
        "key": "optimistic",
        "label": "乐观情景（Optimistic）",
        "ctr_cvr_lift": 0.35,
        "fulfillment_retention_lift": 0.04,
        "price_and_capacity_factor": 0.98,
        "a_otr_capacity_drag": 0.001,
        "a_score_capacity_drag": 0.005,
        "rationale": "配套平台精选货盘标签、冷启流量券及履约保障补贴，高潜商家高性价比转化势能充分释放（+35%）。",
    },
)


def _fetch_fx_rates(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """读取双口径汇率与快照来源。"""
    fx: dict[str, Any] = {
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
                fx["brl_to_cny_live"] = float(rate)
                fx["live_source"] = str(source or "unknown")
                fx["fetched_at_utc"] = str(ts or "N/A")
            elif code == "BRL_TO_CNY_HIST_2017_2018" and rate is not None:
                fx["brl_to_cny_hist"] = float(rate)
    except duckdb.Error:
        pass
    return fx


def _classify_a_tag(row: pd.Series) -> str:
    """为 A_高潜待扶持 白名单商家生成可执行的业务推荐标签。"""
    tags: list[str] = []
    if float(row["price_index"]) <= 0.80:
        tags.append("极致性价比")
    elif float(row["price_index"]) <= 1.05:
        tags.append("类目强价格力")
    if float(row["on_time_rate"]) >= 0.97:
        tags.append("超稳履约")
    if float(row["avg_review_score"]) >= 4.50:
        tags.append("高口碑标杆")
    if float(row["repeat_buyer_rate"]) >= 0.05:
        tags.append("高复购粘性")
    return " + ".join(tags) if tags else "综合均衡高潜"


def _classify_c_risk_reason(row: pd.Series) -> str:
    """为 C_履约风险预警 商家判定核心风险类型与治理手段。"""
    otr = float(row["on_time_rate"])
    low = float(row["low_score_rate"])
    if otr < 0.85 and low > 0.20:
        return "履约延迟+高差评双高危（降权 50% + 限期 14 天整改）"
    if otr < 0.85:
        return "严重延迟主导（降权 35% + 强制切换合作物流）"
    return "差评/品控主导（降权 35% + 商品质检抽查）"


def _simulate_for_reallocation_share(
    tier_lookup: dict[str, dict[str, Any]],
    total_orders: int,
    total_gmv_brl: float,
    baseline_weighted_otr: float,
    baseline_weighted_score: float,
    baseline_weighted_low_rate: float,
    fx: dict[str, Any],
    reallocation_share: float,
) -> dict[str, Any]:
    """针对给定推荐流量重分配比例，计算三档情景的确定性收益与体验改善。"""
    a_info = tier_lookup.get("A_高潜待扶持", {})
    c_info = tier_lookup.get("C_履约风险预警", {})
    b_info = tier_lookup.get("B_价格虚高待调价", {})
    d_info = tier_lookup.get("D_长尾冷启观察", {})

    c_orders = int(c_info.get("delivered_orders", 0))
    b_orders = int(b_info.get("delivered_orders", 0))
    d_orders = int(d_info.get("delivered_orders", 0))

    target_pool_orders = total_orders * reallocation_share

    # 流量腾挪规则：
    # 1) 优先削减 C_履约风险预警（最高削减其 60% 流量，避免供给休克）；
    # 2) 不动 S_头部标杆 基本盘；
    # 3) 剩余额度由 B_价格虚高 与 D_长尾低效位按现有单量权重分摊（各自上限 50%）。
    from_c_orders = min(target_pool_orders, c_orders * 0.60)
    remaining = max(0.0, target_pool_orders - from_c_orders)

    bd_cap = b_orders * 0.50 + d_orders * 0.50
    actual_bd_orders = min(remaining, bd_cap)
    if b_orders + d_orders > 0 and actual_bd_orders > 0:
        b_weight = b_orders / (b_orders + d_orders)
        from_b_orders = min(b_orders * 0.50, actual_bd_orders * b_weight)
        from_d_orders = min(d_orders * 0.50, actual_bd_orders - from_b_orders)
        if from_b_orders + from_d_orders < actual_bd_orders:
            shortfall = actual_bd_orders - (from_b_orders + from_d_orders)
            b_spare = max(0.0, b_orders * 0.50 - from_b_orders)
            add_b = min(b_spare, shortfall)
            from_b_orders += add_b
            from_d_orders += max(0.0, shortfall - add_b)
    else:
        from_b_orders = 0.0
        from_d_orders = 0.0

    pool_orders = from_c_orders + from_b_orders + from_d_orders

    def _tier_aov(info: dict[str, Any]) -> float:
        o = int(info.get("delivered_orders", 0))
        return float(info.get("gmv_brl", 0.0)) / o if o > 0 else 0.0

    c_aov = _tier_aov(c_info)
    b_aov = _tier_aov(b_info)
    d_aov = _tier_aov(d_info)
    pool_baseline_gmv_brl = from_c_orders * c_aov + from_b_orders * b_aov + from_d_orders * d_aov

    c_otr = float(c_info.get("weighted_on_time_rate", baseline_weighted_otr))
    b_otr = float(b_info.get("weighted_on_time_rate", baseline_weighted_otr))
    d_otr = float(d_info.get("weighted_on_time_rate", baseline_weighted_otr))
    a_otr = float(a_info.get("weighted_on_time_rate", baseline_weighted_otr))

    c_score = float(c_info.get("weighted_review_score", baseline_weighted_score))
    b_score = float(b_info.get("weighted_review_score", baseline_weighted_score))
    d_score = float(d_info.get("weighted_review_score", baseline_weighted_score))
    a_score = float(a_info.get("weighted_review_score", baseline_weighted_score))

    c_low = float(c_info.get("weighted_low_score_rate", baseline_weighted_low_rate))
    b_low = float(b_info.get("weighted_low_score_rate", baseline_weighted_low_rate))
    d_low = float(d_info.get("weighted_low_score_rate", baseline_weighted_low_rate))
    a_low = float(a_info.get("weighted_low_score_rate", baseline_weighted_low_rate))

    removed_otr_sum = from_c_orders * c_otr + from_b_orders * b_otr + from_d_orders * d_otr
    removed_score_sum = from_c_orders * c_score + from_b_orders * b_score + from_d_orders * d_score
    removed_low_sum = from_c_orders * c_low + from_b_orders * b_low + from_d_orders * d_low

    base_otr_sum = total_orders * baseline_weighted_otr
    base_score_sum = total_orders * baseline_weighted_score
    base_low_sum = total_orders * baseline_weighted_low_rate

    scenarios: dict[str, dict[str, Any]] = {}
    for cfg in SCENARIO_ASSUMPTIONS:
        order_multiplier = (1.0 + cfg["ctr_cvr_lift"]) * (1.0 + cfg["fulfillment_retention_lift"])
        gpm_multiplier = order_multiplier * cfg["price_and_capacity_factor"]

        in_orders = pool_orders * order_multiplier
        incremental_orders = in_orders - pool_orders
        new_total_orders = total_orders - pool_orders + in_orders

        incremental_gmv_brl = pool_baseline_gmv_brl * (gpm_multiplier - 1.0)
        incremental_gmv_cny_live = incremental_gmv_brl * fx["brl_to_cny_live"]
        incremental_gmv_cny_hist = incremental_gmv_brl * fx["brl_to_cny_hist"]
        gmv_lift_pct = incremental_gmv_brl / total_gmv_brl if total_gmv_brl > 0 else 0.0

        # 计入承接扩张带来的微小履约/口碑压力折损（仍保证高质量承接）
        eff_a_otr = max(0.0, a_otr - cfg["a_otr_capacity_drag"])
        eff_a_score = max(1.0, a_score - cfg["a_score_capacity_drag"])
        eff_a_low = min(1.0, a_low + cfg["a_otr_capacity_drag"])

        if new_total_orders > 0:
            new_otr = (base_otr_sum - removed_otr_sum + in_orders * eff_a_otr) / new_total_orders
            new_score = (base_score_sum - removed_score_sum + in_orders * eff_a_score) / new_total_orders
            new_low_rate = (base_low_sum - removed_low_sum + in_orders * eff_a_low) / new_total_orders
        else:
            new_otr = baseline_weighted_otr
            new_score = baseline_weighted_score
            new_low_rate = baseline_weighted_low_rate

        scenarios[cfg["key"]] = {
            "key": cfg["key"],
            "label": cfg["label"],
            "assumptions": {
                "ctr_cvr_lift": cfg["ctr_cvr_lift"],
                "fulfillment_retention_lift": cfg["fulfillment_retention_lift"],
                "price_and_capacity_factor": cfg["price_and_capacity_factor"],
                "effective_gpm_multiplier": round(gpm_multiplier, 4),
                "a_otr_capacity_drag_pp": round(cfg["a_otr_capacity_drag"] * 100, 2),
                "rationale": cfg["rationale"],
            },
            "reallocated_in_orders": round(in_orders, 1),
            "incremental_orders": round(incremental_orders, 1),
            "incremental_gmv_brl": round(incremental_gmv_brl, 2),
            "incremental_gmv_cny_live": round(incremental_gmv_cny_live, 2),
            "incremental_gmv_cny_hist": round(incremental_gmv_cny_hist, 2),
            "platform_gmv_lift_pct": round(gmv_lift_pct, 4),
            "projected_on_time_rate": round(new_otr, 4),
            "on_time_rate_lift_pp": round((new_otr - baseline_weighted_otr) * 100, 2),
            "projected_avg_review_score": round(new_score, 4),
            "review_score_lift": round(new_score - baseline_weighted_score, 4),
            "projected_low_score_rate": round(new_low_rate, 4),
            "low_score_rate_change_pp": round((new_low_rate - baseline_weighted_low_rate) * 100, 2),
        }

    return {
        "reallocation_share": round(reallocation_share, 4),
        "actual_pool_share": round(pool_orders / total_orders, 4) if total_orders > 0 else 0.0,
        "pool_baseline_orders": round(pool_orders, 1),
        "pool_baseline_gmv_brl": round(pool_baseline_gmv_brl, 2),
        "pool_baseline_gmv_cny_live": round(pool_baseline_gmv_brl * fx["brl_to_cny_live"], 2),
        "source_breakdown_orders": {
            "C_履约风险预警": round(from_c_orders, 1),
            "B_价格虚高待调价": round(from_b_orders, 1),
            "D_长尾冷启观察": round(from_d_orders, 1),
            "S_头部标杆": 0.0,
        },
        "scenarios": scenarios,
    }


def _build_strategy_markdown(result: dict[str, Any]) -> str:
    """生成图文结构清晰、无占位符的专题复盘 Markdown 文档。"""
    ov = result["platform_overview"]
    fx = result["fx_rates"]
    sim = result["traffic_simulation"]
    sc_cons = sim["scenarios"]["conservative"]
    sc_base = sim["scenarios"]["base"]
    sc_opt = sim["scenarios"]["optimistic"]

    tier_map = {t["merchant_tier"]: t for t in result["tier_summary"]}
    a_tier = tier_map.get("A_高潜待扶持", {})
    c_tier = tier_map.get("C_履约风险预警", {})

    lines: list[str] = [
        "# B 端商家健康度分层与推荐流量扶持策略复盘",
        "",
        f"> **生成时间（UTC）**：`{result['generated_at_utc']}`  |  **覆盖在营有效商家**：`{ov['total_merchants']:,}` 家  |  **口径基准**：纯商品成交额（剔除运费干扰）+ 双口径人民币换算（实时 `1 BRL = {fx['brl_to_cny_live']:.4f} CNY`，历史锚点 `1 BRL = {fx['brl_to_cny_hist']:.2f} CNY`）",
        "",
        "---",
        "",
        "## 一、执行摘要（核心供需错配与预期收益）",
        "",
        f"1. **优质供给曝光严重不足**：`A_高潜待扶持` 商家共 **`{a_tier.get('merchant_count', 0):,}` 家**（占比 `{a_tier.get('merchant_share', 0) * 100:.2f}%`），平均履约准时率高达 **`{a_tier.get('avg_on_time_rate', 0) * 100:.2f}%`**、平均价格指数 **`{a_tier.get('avg_price_index', 0):.3f}`**（低于类目中位价）、平均评分 **`{a_tier.get('avg_review_score', 0):.3f}`**，均为全平台最优；但当前仅获得 **`{a_tier.get('gmv_share', 0) * 100:.2f}%`** 的 GMV 份额与 **`{a_tier.get('order_share', 0) * 100:.2f}%`** 的订单流量。",
        f"2. **风险供给占用大量公域流量**：`C_履约风险预警` 商家共 **`{c_tier.get('merchant_count', 0):,}` 家**（占比 `{c_tier.get('merchant_share', 0) * 100:.2f}%`），当前仍占据 **`{c_tier.get('gmv_share', 0) * 100:.2f}%`** 的成交份额（`{c_tier.get('gmv_brl', 0):,.2f} BRL`），但其平均履约准时率低至 **`{c_tier.get('avg_on_time_rate', 0) * 100:.2f}%`**、平均差评率高达 **`{c_tier.get('avg_low_score_rate', 0) * 100:.2f}%`**，持续侵蚀消费者留存。",
        f"3. **15% 流量重分配预期收益（中性情景）**：将全平台 **`{sim['reallocation_share'] * 100:.0f}%`** 推荐曝光池（优先降权 C 类风险位、不动 S 类基本盘）在同类目内重分配至 A 类高潜商家，预计带来纯商品增量 GMV **`+{sc_base['incremental_gmv_brl']:,.2f} BRL`**（折合实时人民币 **`+{sc_base['incremental_gmv_cny_live']:,.2f} CNY`** / 历史锚点 **`+{sc_base['incremental_gmv_cny_hist']:,.2f} CNY`**，大盘提效 **`+{sc_base['platform_gmv_lift_pct'] * 100:.2f}%`**），同时带动全平台订单加权履约准时率提升 **`{sc_base['on_time_rate_lift_pp']:+.2f} pp`**、平均口碑评分提升 **`{sc_base['review_score_lift']:+.4f}` 分**。",
        "",
        "---",
        "",
        "## 二、B 端商家五档健康度分层全景盘点",
        "",
        "评估体系采用**履约效率（40%）× 口碑热度（35%）× 纯商品价格力（25%）**三维量化模型（价格力严格基于 `price_brl / category_median_price_brl`，彻底剔除跨州运费干扰）：",
        "",
        "| 商家层级 | 商家数 | 商家占比 | 有效订单数 | 订单占比 | 纯商品 GMV (BRL) | GMV 占比 | 均值准时率 | 均值价格指数 | 均值评分 | 均值差评率 | 增长潜力分 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for t in result["tier_summary"]:
        lines.append(
            f"| `{t['merchant_tier']}` | {t['merchant_count']:,} | {t['merchant_share'] * 100:.2f}% | "
            f"{t['delivered_orders']:,} | {t['order_share'] * 100:.2f}% | "
            f"{t['gmv_brl']:,.2f} | {t['gmv_share'] * 100:.2f}% | "
            f"{t['avg_on_time_rate'] * 100:.2f}% | {t['avg_price_index']:.3f} | "
            f"{t['avg_review_score']:.3f} | {t['avg_low_score_rate'] * 100:.2f}% | "
            f"{t['avg_growth_potential_score']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### 分层治理与搜推分发动作矩阵",
            "",
            "| 商家层级 | 核心画像定位 | 平台流量与运营策略 |",
            "| :--- | :--- | :--- |",
        ]
    )
    for tier_name in TIER_ORDER:
        meta = TIER_POLICY_META[tier_name]
        lines.append(f"| `{tier_name}` | {meta['positioning']} | {meta['traffic_action']} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、Top 15 `A_高潜待扶持` 重点扶持白名单",
            "",
            "筛选规则：从 `A_高潜待扶持` 商家中按 **综合增长潜力分 → 履约准时率 → 口碑评分 → 有效订单量** 确定性排序，锁定履约极稳、性价比突出但流量尚未见顶的标杆供给：",
            "",
            "| 排名 | 商家 ID（前缀） | 所在州/城 | 主营类目 | 有效订单 | 纯商品 GMV (BRL) | 价格指数 | 准时率 | 均履约天数 | 平均评分 | 差评率 | 潜力分 | 推荐扶持标签 |",
            "| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for idx, m in enumerate(result["top_a_whitelist"], start=1):
        lines.append(
            f"| {idx} | `{m['seller_id_short']}` | {m['seller_state']}/{m['seller_city']} | {m['primary_category_cn']} | "
            f"{m['delivered_orders']:,} | {m['gmv_brl']:,.2f} | {m['price_index']:.3f} | "
            f"{m['on_time_rate'] * 100:.2f}% | {m['avg_delivery_days']:.2f}d | "
            f"{m['avg_review_score']:.3f} | {m['low_score_rate'] * 100:.2f}% | "
            f"{m['growth_potential_score']:.2f} | {m['support_tag']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 四、Top 10 `C_履约风险预警` 降权治理名单",
            "",
            f"筛选规则：遵循「抓大放小」治理效率原则，按**有效订单规模降序**锁定对平台整体履约与口碑拖累最严重的 Top 10 高影响风险商家（该 10 家商家即占全部 `C_履约风险预警` 订单量的 **`{result['top_c_risk_order_concentration'] * 100:.2f}%`**）：",
            "",
            "| 排名 | 商家 ID（前缀） | 所在州 | 主营类目 | 有效订单 | 纯商品 GMV (BRL) | 准时率 | 均履约天数 | 平均评分 | 差评率 | 风险归因与治理动作 |",
            "| :---: | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for idx, m in enumerate(result["top_c_risk_list"], start=1):
        lines.append(
            f"| {idx} | `{m['seller_id_short']}` | {m['seller_state']} | {m['primary_category_cn']} | "
            f"{m['delivered_orders']:,} | {m['gmv_brl']:,.2f} | "
            f"{m['on_time_rate'] * 100:.2f}% | {m['avg_delivery_days']:.2f}d | "
            f"{m['avg_review_score']:.3f} | {m['low_score_rate'] * 100:.2f}% | {m['risk_action']} |"
        )

    src_bd = sim["source_breakdown_orders"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 五、15% 推荐曝光池重分配收益仿真与敏感性分析",
            "",
            "### 5.1 仿真模型机制与透明假设口径",
            "",
            f"- **流量池规模**：抽取全平台 **`{sim['reallocation_share'] * 100:.0f}%`** 推荐曝光池，对应等效基准订单 **`{sim['pool_baseline_orders']:,.1f}` 单**、基准槽位 GMV **`{sim['pool_baseline_gmv_brl']:,.2f} BRL`**（`{sim['pool_baseline_gmv_cny_live']:,.2f} CNY`）。",
            f"- **来源拆解（不伤头部基本盘）**：优先降权 `C_履约风险预警`（最高削减其 60% 流量，贡献 **`{src_bd['C_履约风险预警']:,.1f}` 单**），剩余由 `B_价格虚高待调价`（**`{src_bd['B_价格虚高待调价']:,.1f}` 单**）与 `D_长尾冷启观察`（**`{src_bd['D_长尾冷启观察']:,.1f}` 单**）按权重分摊；`S_头部标杆` 保持 **0 削减**。",
            "- **同类目坑位承接公式**：推荐分发严格在同类目需求意图内替换坑位，避免跨品类错配；单坑位 GPM 乘数 = `(1 + 转化率相对提升) × (1 + 履约防流失增益) × 客单与承接效率系数`，同步计入 A 层扩容期 `0.1–0.3 pp` 履约压力折损。",
            f"- **大盘基线体验指标（订单加权）**：准时率 **`{ov['weighted_on_time_rate'] * 100:.2f}%`**、平均评分 **`{ov['weighted_review_score']:.4f}`**、差评率 **`{ov['weighted_low_score_rate'] * 100:.2f}%`**。",
            "",
            "### 5.2 保守 / 中性 / 乐观三档情景收益测算",
            "",
            "| 情景档位 | CTR×CVR 提升 | 净 GPM 乘数 | 预期新增订单 | 增量 GMV (BRL) | 增量 GMV (CNY·实时) | 增量 GMV (CNY·历史) | 大盘 GMV 提效 | 平台准时率变化 | 平台评分变化 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for sc in (sc_cons, sc_base, sc_opt):
        a = sc["assumptions"]
        lines.append(
            f"| **{sc['label']}** | +{a['ctr_cvr_lift'] * 100:.0f}% | {a['effective_gpm_multiplier']:.4f}× | "
            f"+{sc['incremental_orders']:,.1f} | +{sc['incremental_gmv_brl']:,.2f} | "
            f"+{sc['incremental_gmv_cny_live']:,.2f} | +{sc['incremental_gmv_cny_hist']:,.2f} | "
            f"+{sc['platform_gmv_lift_pct'] * 100:.2f}% | {sc['on_time_rate_lift_pp']:+.2f} pp | "
            f"{sc['review_score_lift']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "### 5.3 曝光重分配比例敏感性矩阵（10% / 15% / 20%）",
            "",
            "| 曝光重分配比例 | 保守增量 GMV (BRL) | 中性增量 GMV (BRL) | 乐观增量 GMV (BRL) | 中性增量 (CNY·实时) | 中性准时率提升 | 中性评分提升 |",
            "| :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["sensitivity_matrix"]:
        lines.append(
            f"| **{row['reallocation_share'] * 100:.0f}%** | +{row['conservative_gmv_brl']:,.2f} | "
            f"+{row['base_gmv_brl']:,.2f} | +{row['optimistic_gmv_brl']:,.2f} | "
            f"+{row['base_gmv_cny_live']:,.2f} | {row['base_on_time_rate_lift_pp']:+.2f} pp | "
            f"{row['base_review_score_lift']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 六、策略落地节奏与风控护栏",
            "",
            "1. **Phase 1（第 1–2 周 · 10% 用户分桶 AB 实验）**：选取白名单 Top 15 及核心类目 A 类商家在推荐首页/类目频道做 `1.2×–1.4×` 精排提权，同时对 Top 10 C 类高危商家执行降权；对比实验组与对照组的 GPM、加购支付转化率、7 日退货率与 30 日复购率。",
            "2. **产能与履约熔断护栏**：为防止高潜中小商家突发爆单导致发货崩溃，设置**动态单量上限熔断**（当日单量超近 14 日均值 `2.5×` 或 48 小时揽收率跌破 `90%` 时自动暂停加权加码）。",
            f"3. **B 类价格力召回与 C 类整改闭环**：针对占平台纯商品成交额 **`{tier_map.get('B_价格虚高待调价', {}).get('gmv_share', 0) * 100:.2f}%`** 的 `B_价格虚高待调价` 商家，上线价格力诊断弹窗与梯度返佣政策，推动其价格指数回落至 `<= 1.25`；对 C 类商家建立“14 天整改观察期 + 达标自动恢复流量”的正向退出机制。",
        ]
    )

    return "\n".join(lines)


def run_merchant_strategy(
    con: duckdb.DuckDBPyConnection,
    export_report: bool = True,
    export_path: Path | None = None,
    reallocation_share: float = 0.15,
) -> dict[str, Any]:
    """运行 B 端商家分层诊断与流量扶持收益仿真 Skill。"""
    if not (0.01 <= reallocation_share <= 0.50):
        raise ValueError("reallocation_share 必须在 0.01 到 0.50 之间。")

    df = con.execute(
        """
        SELECT
            seller_id,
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
            valid_fulfillment_orders,
            COALESCE(avg_delivery_days, 12.5) AS avg_delivery_days,
            on_time_rate,
            avg_review_score,
            low_score_rate,
            repeat_buyer_rate,
            fulfillment_score,
            price_power_score,
            reputation_score,
            growth_potential_score,
            merchant_tier
        FROM ads_merchant_health
        """
    ).fetchdf()

    if df.empty:
        raise ValueError("ads_merchant_health 表为空，无法运行商家分层策略仿真。")

    fx = _fetch_fx_rates(con)

    total_merchants = int(len(df))
    total_orders = int(df["delivered_orders"].sum())
    total_gmv_brl = float(df["gmv_brl"].sum())
    total_gmv_cny_live = total_gmv_brl * fx["brl_to_cny_live"]
    total_gmv_cny_hist = total_gmv_brl * fx["brl_to_cny_hist"]

    # 全平台订单加权体验指标（作为仿真对比基线）
    if total_orders > 0:
        baseline_weighted_otr = float((df["delivered_orders"] * df["on_time_rate"]).sum() / total_orders)
        baseline_weighted_score = float((df["delivered_orders"] * df["avg_review_score"]).sum() / total_orders)
        baseline_weighted_low_rate = float((df["delivered_orders"] * df["low_score_rate"]).sum() / total_orders)
    else:
        baseline_weighted_otr = float(df["on_time_rate"].mean())
        baseline_weighted_score = float(df["avg_review_score"].mean())
        baseline_weighted_low_rate = float(df["low_score_rate"].mean())

    # 1. 五大层级汇总
    tier_summary: list[dict[str, Any]] = []
    tier_lookup: dict[str, dict[str, Any]] = {}
    for tier in TIER_ORDER:
        sub = df[df["merchant_tier"] == tier]
        cnt = int(len(sub))
        orders = int(sub["delivered_orders"].sum()) if cnt > 0 else 0
        gmv = float(sub["gmv_brl"].sum()) if cnt > 0 else 0.0
        w_otr = float((sub["delivered_orders"] * sub["on_time_rate"]).sum() / orders) if orders > 0 else 0.0
        w_score = float((sub["delivered_orders"] * sub["avg_review_score"]).sum() / orders) if orders > 0 else 0.0
        w_low = float((sub["delivered_orders"] * sub["low_score_rate"]).sum() / orders) if orders > 0 else 0.0

        item = {
            "merchant_tier": tier,
            "merchant_count": cnt,
            "merchant_share": round(cnt / total_merchants, 4) if total_merchants > 0 else 0.0,
            "delivered_orders": orders,
            "order_share": round(orders / total_orders, 4) if total_orders > 0 else 0.0,
            "gmv_brl": round(gmv, 2),
            "gmv_cny_live": round(gmv * fx["brl_to_cny_live"], 2),
            "gmv_cny_hist": round(gmv * fx["brl_to_cny_hist"], 2),
            "gmv_share": round(gmv / total_gmv_brl, 4) if total_gmv_brl > 0 else 0.0,
            "avg_orders_per_merchant": round(orders / cnt, 2) if cnt > 0 else 0.0,
            "avg_gmv_per_merchant_brl": round(gmv / cnt, 2) if cnt > 0 else 0.0,
            "avg_on_time_rate": round(float(sub["on_time_rate"].mean()), 4) if cnt > 0 else 0.0,
            "weighted_on_time_rate": round(w_otr, 4),
            "avg_price_index": round(float(sub["price_index"].mean()), 3) if cnt > 0 else 0.0,
            "avg_review_score": round(float(sub["avg_review_score"].mean()), 3) if cnt > 0 else 0.0,
            "weighted_review_score": round(w_score, 4),
            "avg_low_score_rate": round(float(sub["low_score_rate"].mean()), 4) if cnt > 0 else 0.0,
            "weighted_low_score_rate": round(w_low, 4),
            "avg_growth_potential_score": round(float(sub["growth_potential_score"].mean()), 2) if cnt > 0 else 0.0,
            "positioning": TIER_POLICY_META[tier]["positioning"],
            "traffic_action": TIER_POLICY_META[tier]["traffic_action"],
        }
        tier_summary.append(item)
        tier_lookup[tier] = item

    # 2. Top 15 A_高潜待扶持 重点扶持白名单
    a_df = (
        df[df["merchant_tier"] == "A_高潜待扶持"]
        .sort_values(
            by=["growth_potential_score", "on_time_rate", "avg_review_score", "delivered_orders"],
            ascending=[False, False, False, False],
        )
        .head(15)
    )
    top_a_whitelist: list[dict[str, Any]] = []
    for _, r in a_df.iterrows():
        gmv_v = float(r["gmv_brl"])
        top_a_whitelist.append(
            {
                "seller_id": str(r["seller_id"]),
                "seller_id_short": str(r["seller_id"])[:8],
                "seller_state": str(r["seller_state"]),
                "seller_city": str(r["seller_city"]),
                "primary_category_cn": str(r["primary_category_cn"]),
                "delivered_orders": int(r["delivered_orders"]),
                "gmv_brl": round(gmv_v, 2),
                "gmv_cny_live": round(gmv_v * fx["brl_to_cny_live"], 2),
                "avg_price_brl": round(float(r["avg_price_brl"]), 2),
                "price_index": round(float(r["price_index"]), 3),
                "on_time_rate": round(float(r["on_time_rate"]), 4),
                "avg_delivery_days": round(float(r["avg_delivery_days"]), 2),
                "avg_review_score": round(float(r["avg_review_score"]), 3),
                "low_score_rate": round(float(r["low_score_rate"]), 4),
                "repeat_buyer_rate": round(float(r["repeat_buyer_rate"]), 4),
                "growth_potential_score": round(float(r["growth_potential_score"]), 2),
                "support_tag": _classify_a_tag(r),
            }
        )

    # 3. Top 10 C_履约风险预警 降权治理名单（按单量影响优先排序）
    c_all_df = df[df["merchant_tier"] == "C_履约风险预警"]
    c_top_df = c_all_df.sort_values(
        by=["delivered_orders", "low_score_rate", "on_time_rate"],
        ascending=[False, False, True],
    ).head(10)
    top_c_risk_list: list[dict[str, Any]] = []
    for _, r in c_top_df.iterrows():
        gmv_v = float(r["gmv_brl"])
        top_c_risk_list.append(
            {
                "seller_id": str(r["seller_id"]),
                "seller_id_short": str(r["seller_id"])[:8],
                "seller_state": str(r["seller_state"]),
                "seller_city": str(r["seller_city"]),
                "primary_category_cn": str(r["primary_category_cn"]),
                "delivered_orders": int(r["delivered_orders"]),
                "gmv_brl": round(gmv_v, 2),
                "gmv_cny_live": round(gmv_v * fx["brl_to_cny_live"], 2),
                "on_time_rate": round(float(r["on_time_rate"]), 4),
                "avg_delivery_days": round(float(r["avg_delivery_days"]), 2),
                "avg_review_score": round(float(r["avg_review_score"]), 3),
                "low_score_rate": round(float(r["low_score_rate"]), 4),
                "growth_potential_score": round(float(r["growth_potential_score"]), 2),
                "risk_action": _classify_c_risk_reason(r),
            }
        )

    c_total_orders = int(c_all_df["delivered_orders"].sum())
    top_c_orders = int(c_top_df["delivered_orders"].sum())
    top_c_concentration = round(top_c_orders / c_total_orders, 4) if c_total_orders > 0 else 0.0

    # 4. 流量重分配收益仿真 + 敏感性分析矩阵（10% / 15% / 20%）
    traffic_simulation = _simulate_for_reallocation_share(
        tier_lookup=tier_lookup,
        total_orders=total_orders,
        total_gmv_brl=total_gmv_brl,
        baseline_weighted_otr=baseline_weighted_otr,
        baseline_weighted_score=baseline_weighted_score,
        baseline_weighted_low_rate=baseline_weighted_low_rate,
        fx=fx,
        reallocation_share=reallocation_share,
    )

    sensitivity_shares = sorted({0.10, round(reallocation_share, 4), 0.20})
    sensitivity_matrix: list[dict[str, Any]] = []
    for share in sensitivity_shares:
        s_res = (
            traffic_simulation
            if abs(share - reallocation_share) < 1e-9
            else _simulate_for_reallocation_share(
                tier_lookup=tier_lookup,
                total_orders=total_orders,
                total_gmv_brl=total_gmv_brl,
                baseline_weighted_otr=baseline_weighted_otr,
                baseline_weighted_score=baseline_weighted_score,
                baseline_weighted_low_rate=baseline_weighted_low_rate,
                fx=fx,
                reallocation_share=share,
            )
        )
        sensitivity_matrix.append(
            {
                "reallocation_share": share,
                "conservative_gmv_brl": s_res["scenarios"]["conservative"]["incremental_gmv_brl"],
                "base_gmv_brl": s_res["scenarios"]["base"]["incremental_gmv_brl"],
                "optimistic_gmv_brl": s_res["scenarios"]["optimistic"]["incremental_gmv_brl"],
                "base_gmv_cny_live": s_res["scenarios"]["base"]["incremental_gmv_cny_live"],
                "base_on_time_rate_lift_pp": s_res["scenarios"]["base"]["on_time_rate_lift_pp"],
                "base_review_score_lift": s_res["scenarios"]["base"]["review_score_lift"],
            }
        )

    result: dict[str, Any] = {
        "skill_name": "merchant_strategy",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "fx_rates": fx,
        "platform_overview": {
            "total_merchants": total_merchants,
            "total_delivered_orders": total_orders,
            "total_gmv_brl": round(total_gmv_brl, 2),
            "total_gmv_cny_live": round(total_gmv_cny_live, 2),
            "total_gmv_cny_hist": round(total_gmv_cny_hist, 2),
            "weighted_on_time_rate": round(baseline_weighted_otr, 4),
            "weighted_review_score": round(baseline_weighted_score, 4),
            "weighted_low_score_rate": round(baseline_weighted_low_rate, 4),
        },
        "tier_summary": tier_summary,
        "top_a_whitelist": top_a_whitelist,
        "top_c_risk_list": top_c_risk_list,
        "top_c_risk_order_concentration": top_c_concentration,
        "traffic_simulation": traffic_simulation,
        "sensitivity_matrix": sensitivity_matrix,
        "exported_report_path": None,
    }
    markdown_report = _build_strategy_markdown(result)
    result["markdown_report"] = markdown_report

    if export_report:
        target_path = Path(export_path) if export_path is not None else DEFAULT_REPORT_PATH
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(markdown_report, encoding="utf-8")
        result["exported_report_path"] = str(target_path)

    return result


def main() -> None:
    con = duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)
    try:
        res = run_merchant_strategy(con, export_report=True)
        print(f"已生成专题策略复盘文档：{res['exported_report_path']}")
        base = res["traffic_simulation"]["scenarios"]["base"]
        print(
            f"中性情景预期增量 GMV：+{base['incremental_gmv_brl']:,.2f} BRL "
            f"(+{base['incremental_gmv_cny_live']:,.2f} CNY 实时)，"
            f"准时率 {base['on_time_rate_lift_pp']:+.2f} pp，评分 {base['review_score_lift']:+.4f}"
        )
    finally:
        con.close()


if __name__ == "__main__":
    main()
