"""Day 5 确定性分析 Skills 统一注册表与路由入口。

提供：
    - `SkillSpec`：不可变 Skill 元数据契约（名称、中文标题、功能说明、触发关键词、执行函数）
    - `SkillRegistry`：支持精确名称查询、自然语言关键词意图路由、参数透传与统一执行
    - 模块级便捷入口：`list_skills()`、`route_skill(query)`、`dispatch_skill(name, con, **kwargs)`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import duckdb

from src.skills.anomaly_drilldown import run_anomaly_drilldown
from src.skills.merchant_strategy import run_merchant_strategy
from src.skills.weekly_report import generate_management_report

SkillHandler = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class SkillSpec:
    """确定性分析 Skill 元数据规格。"""

    name: str
    title: str
    description: str
    keywords: tuple[str, ...]
    handler: SkillHandler
    default_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_metadata_dict(self) -> dict[str, Any]:
        """导出可序列化元信息，供 Streamlit 看板或 Agent Tool Schema 消费。"""
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "keywords": list(self.keywords),
        }


class SkillRegistry:
    """统一 Skill 注册表与自然语言/精确名双模路由器。"""

    def __init__(self) -> None:
        self._skills: dict[str, SkillSpec] = {}

    def register(self, spec: SkillSpec) -> None:
        if not spec.name or not spec.name.strip():
            raise ValueError("Skill name 不能为空。")
        self._skills[spec.name] = spec

    def get(self, name: str) -> SkillSpec:
        if name not in self._skills:
            available = ", ".join(sorted(self._skills.keys()))
            raise KeyError(f"未找到 Skill '{name}'，当前已注册：{available}")
        return self._skills[name]

    def list_skills(self) -> list[dict[str, Any]]:
        return [spec.to_metadata_dict() for spec in self._skills.values()]

    def route_query(self, query: str) -> SkillSpec | None:
        """按精确名称或自然语言关键词打分路由到最匹配的 Skill。"""
        cleaned = (query or "").strip().lower()
        if not cleaned:
            return None

        # 1. 精确 Skill 名命中优先
        for name, spec in self._skills.items():
            if cleaned == name.lower() or cleaned == spec.title.lower():
                return spec

        # 2. 关键词多命中加权打分（更长、更具体的关键词权重更高）
        best_spec: SkillSpec | None = None
        best_score = 0
        for spec in self._skills.values():
            score = 0
            for kw in spec.keywords:
                kw_l = kw.lower()
                if kw_l in cleaned:
                    score += max(1, len(kw_l))
            if score > best_score:
                best_score = score
                best_spec = spec

        return best_spec

    def dispatch(
        self,
        name_or_query: str,
        con: duckdb.DuckDBPyConnection,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """按名称或自然语言关键词调度执行对应 Skill，返回完整结构化结果。"""
        if name_or_query in self._skills:
            spec = self._skills[name_or_query]
        else:
            routed = self.route_query(name_or_query)
            if routed is None:
                available = ", ".join(sorted(self._skills.keys()))
                raise KeyError(
                    f"无法将输入 '{name_or_query}' 路由到已注册 Skill，可用 Skill：{available}"
                )
            spec = routed

        merged_kwargs = {**spec.default_kwargs, **kwargs}
        return spec.handler(con, **merged_kwargs)


def build_default_registry() -> SkillRegistry:
    """构建预注册三大核心确定性分析 Skills 的默认注册表。"""
    registry = SkillRegistry()

    registry.register(
        SkillSpec(
            name="anomaly_drilldown",
            title="经营异动多维下钻（量价拆解 + 类目/地域/履约归因）",
            description=(
                "自动识别稳定经营期 GMV 环比剧烈异动月（过滤首尾噪音），执行无残差 LMDI 量价拆解、"
                "Top 5 拖累/拉动类目、地域变化与履约延迟/评分剪刀差归因。"
            ),
            keywords=(
                "anomaly",
                "drilldown",
                "异动",
                "下钻",
                "归因",
                "量价拆解",
                "量价",
                "暴跌",
                "下滑",
                "下跌",
                "波动",
                "为什么跌",
                "lmdi",
                "环比下降",
            ),
            handler=run_anomaly_drilldown,
        )
    )

    registry.register(
        SkillSpec(
            name="merchant_strategy",
            title="B 端商家分层与流量扶持收益仿真",
            description=(
                "盘点 S/A/B/C/D 五档商家健康度，圈选 Top 15 高潜白名单与 Top 10 风险降权名单，"
                "仿真 15% 推荐曝光池重分配在保守/中性/乐观三档情景下的增量 GMV 与履约口碑收益。"
            ),
            keywords=(
                "merchant",
                "strategy",
                "商家分层",
                "商家策略",
                "流量扶持",
                "扶持",
                "白名单",
                "降权",
                "高潜",
                "仿真",
                "敏感性分析",
                "推荐流量",
                "履约风险",
                "b端",
            ),
            handler=run_merchant_strategy,
        )
    )

    registry.register(
        SkillSpec(
            name="weekly_report",
            title="自动化经营诊断周报 / 月报生成",
            description=(
                "一键聚合大盘双口径核心 KPI、稳定期月度趋势、Top 10 核心类目、异动下钻归因"
                "与 B 端商家扶持建议，导出可直接交付管理层的 Markdown 经营诊断报告。"
            ),
            keywords=(
                "weekly",
                "report",
                "周报",
                "月报",
                "经营报告",
                "诊断报告",
                "管理层报告",
                "经营复盘",
                "大盘复盘",
                "自动报告",
                "一键报告",
            ),
            handler=generate_management_report,
        )
    )

    return registry


DEFAULT_REGISTRY = build_default_registry()


def list_skills() -> list[dict[str, Any]]:
    """列出全部已注册的确定性分析 Skills 元信息。"""
    return DEFAULT_REGISTRY.list_skills()


def route_skill(query: str) -> SkillSpec | None:
    """根据 Skill 名称或自然语言关键词路由到最匹配的 SkillSpec。"""
    return DEFAULT_REGISTRY.route_query(query)


def dispatch_skill(
    name: str,
    con: duckdb.DuckDBPyConnection,
    **kwargs: Any,
) -> dict[str, Any]:
    """统一执行入口：支持传入 Skill 名称或自然语言意图词。"""
    return DEFAULT_REGISTRY.dispatch(name, con, **kwargs)
