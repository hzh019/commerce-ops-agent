"""CommerceOps-Agent 全链路一键重跑编排入口（Day 1 ~ Day 6 端到端闭环）。

运行方式：
    # 默认跳过耗时外网下载/重爬（若数据已存在），快速重刷数仓 + 质量门禁 + 三大 Skills + Eval 评测
    uv run python scripts/run_all_pipeline.py
    # 如需包含实时爬虫抓取：
    uv run python scripts/run_all_pipeline.py --with-crawler
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_step(console: Console, title: str, cmd: list[str]) -> None:
    console.rule(f"[bold cyan]{title}[/bold cyan]")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise SystemExit(f"步骤失败：{title}（退出码 {proc.returncode}）")
    console.print(f"[green]✓ {title} 完成（{elapsed:.2f}s）[/green]\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="一键端到端重跑 CommerceOps-Agent 全链路")
    parser.add_argument("--with-crawler", action="store_true", help="是否重新执行外部合规汇率与商品爬虫")
    parser.add_argument("--eval-mode", choices=["offline", "llm"], default="offline", help="Eval 评测运行模式")
    args = parser.parse_args()

    console = Console()
    py = sys.executable

    steps: list[tuple[str, list[str]]] = []
    if not (PROJECT_ROOT / "data" / "raw" / "olist" / "olist_orders_dataset.csv").exists():
        steps.append(("Step 1: 下载 Olist 9 表真实数据", [py, "scripts/download_olist.py"]))
    steps.append(("Step 2: Day 1 原始数据体检", [py, "-m", "src.warehouse.data_audit"]))

    if args.with_crawler:
        steps.append(("Step 3: Day 2 合规汇率与行情爬虫", [py, "-m", "src.crawler.run_crawler", "--pages", "5"]))

    steps.extend(
        [
            ("Step 4: Day 3 分层数仓（ODS->DWD->ADS）一键重建", [py, "-m", "src.warehouse.build_warehouse"]),
            ("Step 5: Day 3 自动化数据质量门禁校验（8 项）", [py, "-m", "src.warehouse.quality_gate"]),
            ("Step 6: Day 5 B 端商家分层策略仿真与复盘报告", [py, "-m", "src.skills.merchant_strategy"]),
            ("Step 7: Day 5 自动化经营诊断报告生成", [py, "-m", "src.skills.weekly_report"]),
        ]
    )

    if (PROJECT_ROOT / "evals" / "text2sql_eval.py").exists():
        steps.append(
            (
                f"Step 8: Day 6 Text-to-SQL 量化评测闭环（mode={args.eval_mode}）",
                [py, "-m", "evals.text2sql_eval", "--mode", args.eval_mode],
            )
        )

    t_all = time.perf_counter()
    for title, cmd in steps:
        run_step(console, title, cmd)

    console.print(
        f"[bold green]全链路端到端运行完成！总耗时 {time.perf_counter() - t_all:.2f}s。[/bold green]"
    )
    console.print("启动交互式看板：`uv run streamlit run src/app/dashboard.py`")


if __name__ == "__main__":
    main()
