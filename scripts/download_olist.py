"""Day 1：自动拉取 Olist 10 万级 9 表真实电商公开数据集（带并发下载、重试与防 LFS 指针校验）。

运行方式：
    uv run python scripts/download_olist.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

import httpx
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "olist"

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "robintux/Datasets4StackOverFlowQuestions/master/olist_brazil"
)

# 文件名与最小合法字节数（防止下载到 130 字节左右的 Git LFS 指针文本）
FILES: dict[str, int] = {
    "olist_orders_dataset.csv": 10_000_000,
    "olist_order_items_dataset.csv": 10_000_000,
    "olist_order_payments_dataset.csv": 3_000_000,
    "olist_order_reviews_dataset.csv": 10_000_000,
    "olist_customers_dataset.csv": 5_000_000,
    "olist_products_dataset.csv": 1_000_000,
    "olist_sellers_dataset.csv": 100_000,
    "product_category_name_translation.csv": 1_500,
    "olist_geolocation_dataset.csv": 30_000_000,
}


def download_one(filename: str, min_bytes: int, max_retries: int = 3) -> tuple[str, int, str]:
    """下载单个 CSV 文件并进行完整性（非 LFS 指针 / 非空）校验。"""
    target = RAW_DIR / filename
    if target.exists() and target.stat().st_size >= min_bytes:
        return filename, target.stat().st_size, "已存在跳过"

    url = f"{BASE_URL}/{filename}"
    tmp_path = target.with_suffix(".csv.tmp")

    for attempt in range(1, max_retries + 1):
        try:
            with httpx.Client(timeout=120.0, follow_redirects=True) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tmp_path.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=131072):
                            f.write(chunk)

            size = tmp_path.stat().st_size
            # 检查首行是否为 Git LFS 指针
            first_line = tmp_path.open("rb").readline().decode("utf-8", errors="ignore")
            if first_line.startswith("version https://git-lfs.github.com"):
                raise ValueError(f"{filename} 命中了 Git LFS 指针而非真实 CSV")
            if size < min_bytes:
                raise ValueError(f"{filename} 文件过小（{size} bytes < {min_bytes}）")

            tmp_path.replace(target)
            return filename, size, f"下载成功（第 {attempt} 次）"
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt == max_retries:
                raise RuntimeError(f"下载 {filename} 失败：{exc}") from exc
            time.sleep(2 * attempt)

    raise RuntimeError(f"下载 {filename} 意外终止")


def main() -> None:
    console = Console()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    console.rule("[bold cyan]拉取 Olist 真实 9 表电商数据集[/bold cyan]")
    console.print(f"目标目录：{RAW_DIR}\n")

    start = time.perf_counter()
    results: list[tuple[str, int, str]] = []

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(download_one, fname, min_b): fname
            for fname, min_b in FILES.items()
        }
        for fut in as_completed(futures):
            fname, size, status = fut.result()
            results.append((fname, size, status))
            console.print(
                f"  [green]✓[/green] {fname:<40} {size / 1024 / 1024:6.2f} MB  ({status})"
            )

    total_mb = sum(r[1] for r in results) / 1024 / 1024
    elapsed = time.perf_counter() - start
    console.print(
        f"\n[bold green]全部 {len(results)} 张表校验就绪！总计 {total_mb:.2f} MB，耗时 {elapsed:.1f}s。[/bold green]"
    )


if __name__ == "__main__":
    main()
