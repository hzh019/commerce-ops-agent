"""Day 2 爬虫统一调度入口：串联汇率抓取 + 商品分页抓取 + 增量去重入库 + 监控报告产出。

运行方式：
    uv run python -m src.crawler.run_crawler --pages 5
    # 立即再执行一次可实测验证“幂等重跑 0 重复”：
    uv run python -m src.crawler.run_crawler --pages 5
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time
import uuid

import duckdb
from rich.console import Console
from rich.table import Table

from src.crawler.fx_crawler import fetch_brl_fx_rates
from src.crawler.market_crawler import (
    WAREHOUSE_DB_PATH,
    crawl_market_pages,
    ensure_crawler_tables,
    export_crawled_files,
    upsert_fx_rates,
    upsert_market_products,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MONITOR_REPORT_PATH = PROJECT_ROOT / "docs" / "Day2_爬虫运行监控报告.md"


def write_monitor_report(con: duckdb.DuckDBPyConnection, fx_snapshot: dict) -> None:
    """将 ops_crawl_runs 历史运行日志与质量检查汇总生成 Markdown 监控报告。"""
    runs = con.execute(
        """
        SELECT run_id, started_at_utc, duration_sec, total_requests, success_requests,
               retry_count, failed_requests, parsed_rows, inserted_rows, updated_rows,
               skipped_rows, error_count, status
        FROM ops_crawl_runs
        ORDER BY started_at_utc DESC
        LIMIT 10
        """
    ).fetchall()

    total_products, avg_price_cny, min_price_cny, max_price_cny, invalid_prices = con.execute(
        """
        SELECT
            COUNT(*),
            ROUND(AVG(price_cny), 2),
            ROUND(MIN(price_cny), 2),
            ROUND(MAX(price_cny), 2),
            SUM(CASE WHEN price_cny IS NULL OR price_cny <= 0 THEN 1 ELSE 0 END)
        FROM ods_crawled_market_products
        """
    ).fetchone()

    cross = fx_snapshot["cross_rates_to_cny"]
    lines = [
        "# Day 2 合规外部采集（爬虫）运行监控与幂等去重报告",
        "",
        f"> **最新汇率数据源**：`{fx_snapshot['source']}`  |  **抓取时间（UTC）**：`{fx_snapshot['fetched_at_utc']}`",
        "",
        "## 一、双口径汇率抓取快照（供 Day 3 Olist DWD 换算与行情对齐）",
        "",
        "| 口径编码 | 汇率值 | 说明 |",
        "| :--- | ---: | :--- |",
        f"| `BRL_TO_CNY_LIVE` | `{cross['BRL_TO_CNY_LIVE']}` | 实时巴西雷亚尔 -> 人民币 |",
        f"| `BRL_TO_USD_LIVE` | `{cross['BRL_TO_USD_LIVE']}` | 实时巴西雷亚尔 -> 美元 |",
        f"| `BRL_TO_CNY_HIST_2017_2018` | `{cross['BRL_TO_CNY_HIST_2017_2018']}` | Olist 交易期（2016-2018）历史参考锚定汇率 |",
        f"| `GBP_TO_CNY_LIVE` | `{cross['GBP_TO_CNY_LIVE']}` | 实时英镑 -> 人民币（用于外部商品行情页跨币种对齐） |",
        "",
        "## 二、入库商品行情质量核验（`ods_crawled_market_products`）",
        "",
        f"- 当前去重后商品总数：**`{total_products}` 条**",
        f"- 折合人民币均价：**`¥{avg_price_cny}`**（区间 `¥{min_price_cny} ~ ¥{max_price_cny}`）",
        f"- 价格异常行（空值或 `<= 0`）：**`{invalid_prices}` 条**（质量门禁：`{'通过' if invalid_prices == 0 else '告警'}`）",
        "",
        "## 三、近期采集运行与幂等重跑监控记录（`ops_crawl_runs`）",
        "",
        "| Run ID | 耗时(s) | 请求/成功/重试/失败 | 解析行 | 新增 | 变更 | 指纹跳过 | 异常 | 状态 |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in runs:
        (
            run_id,
            _started,
            dur,
            tot,
            ok,
            ret,
            fail,
            parsed,
            ins,
            upd,
            skp,
            errs,
            status,
        ) = r
        lines.append(
            f"| `{run_id[:8]}` | {dur:.2f} | {tot}/{ok}/{ret}/{fail} | {parsed} | {ins} | {upd} | {skp} | {errs} | {status} |"
        )
    lines.append("")

    MONITOR_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MONITOR_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(pages: int = 5) -> dict:
    console = Console()
    console.rule("[bold cyan]CommerceOps-Agent · Day 2 合规外部采集与增量去重入库[/bold cyan]")

    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    # 1. 多源容灾抓取汇率
    fx_snapshot = fetch_brl_fx_rates()
    gbp_to_cny = fx_snapshot["cross_rates_to_cny"]["GBP_TO_CNY_LIVE"]
    console.print(
        f"[green]✓[/green] 汇率采集成功（源：{fx_snapshot['source']}）："
        f"1 BRL = {fx_snapshot['cross_rates_to_cny']['BRL_TO_CNY_LIVE']} CNY | "
        f"1 GBP = {gbp_to_cny} CNY"
    )

    # 2. 分页抓取公开商品行情
    records, parse_errors, http_client = crawl_market_pages(
        max_pages=pages, gbp_to_cny=gbp_to_cny
    )
    csv_path, json_path = export_crawled_files(records)

    # 3. 幂等去重入库 DuckDB + 记录监控表
    WAREHOUSE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WAREHOUSE_DB_PATH))
    ensure_crawler_tables(con)
    fx_count = upsert_fx_rates(con, fx_snapshot)
    upsert_stats = upsert_market_products(con, records)

    duration_sec = round(time.perf_counter() - t0, 2)
    run_id = str(uuid.uuid4())
    status = "SUCCESS" if (http_client.metrics.failed_requests == 0 and len(parse_errors) == 0) else "WARN"

    con.execute(
        """
        INSERT INTO ops_crawl_runs
        (run_id, job_name, started_at_utc, duration_sec, total_requests, success_requests,
         retry_count, failed_requests, parsed_rows, inserted_rows, updated_rows, skipped_rows,
         error_count, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            "fx_and_market_crawl",
            started_utc,
            duration_sec,
            http_client.metrics.total_requests,
            http_client.metrics.success_requests,
            http_client.metrics.retry_count,
            http_client.metrics.failed_requests,
            len(records),
            upsert_stats["inserted"],
            upsert_stats["updated"],
            upsert_stats["skipped"],
            len(parse_errors) + http_client.metrics.failed_requests,
            status,
        ),
    )

    write_monitor_report(con, fx_snapshot)
    con.close()

    # 控制台输出结果摘要
    tbl = Table(title=f"本次采集运行摘要（Run {run_id[:8]}）")
    tbl.add_column("维度", style="cyan")
    tbl.add_column("实测结果", justify="right")
    tbl.add_row("写入汇率口径数", str(fx_count))
    tbl.add_row("抓取页数 / 解析商品数", f"{pages} 页 / {len(records)} 条")
    tbl.add_row("HTTP 成功 / 重试 / 失败", f"{http_client.metrics.success_requests} / {http_client.metrics.retry_count} / {http_client.metrics.failed_requests}")
    tbl.add_row("新增入库 (Inserted)", f"[green]{upsert_stats['inserted']}[/green]")
    tbl.add_row("内容变更 (Updated)", f"[yellow]{upsert_stats['updated']}[/yellow]")
    tbl.add_row("指纹幂等跳过 (Skipped)", f"[cyan]{upsert_stats['skipped']}[/cyan]")
    tbl.add_row("耗时", f"{duration_sec:.2f}s")
    console.print(tbl)
    console.print(f"CSV/JSON 备份：{csv_path} | {json_path}")
    console.print(f"[bold green]监控报告已更新：{MONITOR_REPORT_PATH}[/bold green]")

    return {
        "run_id": run_id,
        "fx_source": fx_snapshot["source"],
        "parsed": len(records),
        **upsert_stats,
        "status": status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 Day 2 合规汇率与行情采集任务")
    parser.add_argument("--pages", type=int, default=5, help="抓取目录页数（每页 20 件）")
    args = parser.parse_args()
    run_pipeline(pages=args.pages)


if __name__ == "__main__":
    main()
