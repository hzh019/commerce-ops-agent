"""多源容灾汇率采集器：为 Olist（BRL）与海外商品行情（GBP/USD）提供双口径汇率换算。

核心面试亮点：
1. 三级容灾（Failover）：主源 open.er-api -> 备源 frankfurter(欧洲央行) -> 本地历史快照兜底，确保数仓 T+1 调度不中断。
2. 双口径设计：同时提供「实时抓取汇率（折算当下人民币视角）」与「历史交易期锚定汇率（Olist 2016-2018 均值参考）」，
   直接应对跨国/跨期数据分析中经典的汇率口径失真问题。
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from src.crawler.http_client import ResilientHttpClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FX_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "crawled" / "fx_rates.json"

# 历史参考锚点：Olist 数据集中交易发生在 2016-2018，期间 BRL->CNY 平均约 1.95，BRL->USD 约 0.29
HISTORICAL_BRL_ANCHOR: dict[str, float] = {
    "BRL_TO_CNY_HIST_2017_2018": 1.95,
    "BRL_TO_USD_HIST_2017_2018": 0.29,
}

# 极端断网时的最后一级降级兜底汇率
OFFLINE_FALLBACK_RATES: dict[str, float] = {
    "CNY": 1.20,
    "USD": 0.17,
    "GBP": 0.13,
    "EUR": 0.16,
    "BRL": 1.0,
}


def fetch_brl_fx_rates(client: ResilientHttpClient | None = None) -> dict[str, Any]:
    """按 主源 -> 备源 -> 本地缓存/兜底 三级策略抓取以 BRL 为基准的汇率快照。"""
    http = client or ResilientHttpClient(min_interval_sec=0.1, jitter_sec=0.05)
    fetched_at = datetime.now(timezone.utc).isoformat()
    source_used = ""
    rates_from_brl: dict[str, float] = {}

    # 第一优先级：open.er-api（覆盖全币种）
    try:
        payload = http.get_json("https://open.er-api.com/v6/latest/BRL")
        raw_rates = payload.get("rates", {})
        if {"CNY", "USD", "GBP", "EUR"}.issubset(raw_rates.keys()):
            rates_from_brl = {
                "BRL": 1.0,
                "CNY": round(float(raw_rates["CNY"]), 6),
                "USD": round(float(raw_rates["USD"]), 6),
                "GBP": round(float(raw_rates["GBP"]), 6),
                "EUR": round(float(raw_rates["EUR"]), 6),
            }
            source_used = "open.er-api.com"
    except Exception:
        pass

    # 第二优先级：European Central Bank via Frankfurter 备源
    if not rates_from_brl:
        try:
            payload = http.get_json(
                "https://api.frankfurter.dev/v1/latest?base=BRL&symbols=CNY,USD,GBP,EUR"
            )
            raw_rates = payload.get("rates", {})
            if {"CNY", "USD", "GBP"}.issubset(raw_rates.keys()):
                rates_from_brl = {
                    "BRL": 1.0,
                    "CNY": round(float(raw_rates["CNY"]), 6),
                    "USD": round(float(raw_rates["USD"]), 6),
                    "GBP": round(float(raw_rates["GBP"]), 6),
                    "EUR": round(float(raw_rates.get("EUR", 0.16)), 6),
                }
                source_used = "api.frankfurter.dev"
        except Exception:
            pass

    # 第三优先级：读取上次本地缓存，仍无则使用内置兜底值
    if not rates_from_brl:
        if FX_OUTPUT_PATH.exists():
            cached = json.loads(FX_OUTPUT_PATH.read_text(encoding="utf-8"))
            rates_from_brl = cached["rates_from_brl"]
            source_used = f"local_cache({cached.get('source', 'unknown')})"
        else:
            rates_from_brl = dict(OFFLINE_FALLBACK_RATES)
            source_used = "offline_fallback"

    # 交叉换算 GBP -> CNY（供外部英镑电商商品行情页做统一人民币口径对齐）
    gbp_to_cny = round(rates_from_brl["CNY"] / rates_from_brl["GBP"], 4)
    usd_to_cny = round(rates_from_brl["CNY"] / rates_from_brl["USD"], 4)

    snapshot: dict[str, Any] = {
        "fetched_at_utc": fetched_at,
        "source": source_used,
        "base_currency": "BRL",
        "rates_from_brl": rates_from_brl,
        "cross_rates_to_cny": {
            "BRL_TO_CNY_LIVE": round(rates_from_brl["CNY"], 4),
            "BRL_TO_USD_LIVE": round(rates_from_brl["USD"], 4),
            "GBP_TO_CNY_LIVE": gbp_to_cny,
            "USD_TO_CNY_LIVE": usd_to_cny,
            **HISTORICAL_BRL_ANCHOR,
        },
        "metrics": {
            "total_requests": http.metrics.total_requests,
            "retry_count": http.metrics.retry_count,
            "failed_requests": http.metrics.failed_requests,
        },
    }

    FX_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    FX_OUTPUT_PATH.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return snapshot
