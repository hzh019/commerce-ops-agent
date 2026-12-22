"""确定性可复用经营分析与商家策略 Skills 模块（延迟导出，避免 python -m 子模块告警）。"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_REGISTRY",
    "SkillRegistry",
    "SkillSpec",
    "dispatch_skill",
    "generate_management_report",
    "list_skills",
    "route_skill",
    "run_anomaly_drilldown",
    "run_merchant_strategy",
]


def __getattr__(name: str) -> Any:
    if name == "run_anomaly_drilldown":
        from src.skills.anomaly_drilldown import run_anomaly_drilldown

        return run_anomaly_drilldown
    if name == "run_merchant_strategy":
        from src.skills.merchant_strategy import run_merchant_strategy

        return run_merchant_strategy
    if name == "generate_management_report":
        from src.skills.weekly_report import generate_management_report

        return generate_management_report
    if name in {
        "DEFAULT_REGISTRY",
        "SkillRegistry",
        "SkillSpec",
        "dispatch_skill",
        "list_skills",
        "route_skill",
    }:
        from src.skills import registry

        return getattr(registry, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
