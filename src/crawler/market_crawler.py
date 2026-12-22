"""公开电商商品行情分页爬虫：演示 CSS/正则解析、跨源汇率换算与 SHA-256 增量去重入库。

抓取目标：books.toscrape.com（国际公开合规爬虫测试电商站，无登录壁垒、无反爬验证码红线）。
对应目标岗位核心考点：
- 太平洋爬虫：CSS 选择器、正则清洗货币/字段、分页抓取、增量去重、异常处理、多格式持久化（DuckDB/CSV/JSON）
- AI 自动化数分：外部 GBP 外币行情自动关联汇率表换算为 CNY 统一口径
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup
import duckdb
import pandas as pd

from src.crawler.http_client import ResilientHttpClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WAREHOUSE_DB_PATH = PROJECT_ROOT / "data" / "warehouse.duckdb"
CRAWLED_DIR = PROJECT_ROOT / "data" / "raw" / "crawled"

BASE_CATALOG_URL = "https://books.toscrape.com/catalogue/"
PRICE_PATTERN = re.compile(r"(?P<symbol>[£$€¥]|R\$)\s*(?P<amount>\d+(?:,\d{3})*(?:\.\d+)?)")
SYMBOL_TO_CURRENCY: dict[str, str] = {
    "£": "GBP",
    "$": "USD",
    "€": "EUR",
    "¥": "CNY",
    "R$": "BRL",
}
STAR_MAP: dict[str, int] = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5,
}


@dataclass
class MarketProductRecord:
    """单条清洗后的外部电商商品行情记录。"""

    product_key: str
    title: str
    product_url: str
    currency: str
    price_raw: float
    price_cny: float
    rating: int
    in_stock: bool
    content_hash: str
    page_num: int
    crawled_at_utc: str


def parse_price(raw_text: str) -> tuple[str, float]:
    """用正则从带货币符号的字符串（如 'Â£51.77' 或 '£51.77'）中提取币种与数值。"""
    cleaned = raw_text.replace("Â", "").strip()
    match = PRICE_PATTERN.search(cleaned)
    if not match:
        raise ValueError(f"无法解析价格字符串：{raw_text!r}")
    currency = SYMBOL_TO_CURRENCY.get(match.group("symbol"), "UNKNOWN")
    amount = float(match.group("amount").replace(",", ""))
    return currency, amount


def parse_star_rating(classes: list[str] | None) -> int:
    """将 CSS class 中的英文星级（如 ['star-rating', 'Three']）映射为整数 1~5。"""
    if not classes:
        return 0
    for cls in classes:
        if cls in STAR_MAP:
            return STAR_MAP[cls]
    return 0


def compute_product_key(canonical_url: str) -> str:
    """基于规范化 URL 生成确定性业务主键。"""
    return hashlib.sha256(canonical_url.strip().encode("utf-8")).hexdigest()[:16]


def compute_content_hash(title: str, price_raw: float, rating: int, in_stock: bool) -> str:
    """基于核心业务属性生成内容指纹，用于增量检测价格/库存变动与幂等去重。"""
    payload = f"{title.strip()}|{price_raw:.2f}|{rating}|{int(in_stock)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def parse_catalog_page(
    html: str,
    page_num: int,
    gbp_to_cny: float,
    crawled_at_utc: str | None = None,
) -> tuple[list[MarketProductRecord], list[str]]:
    """解析单页电商目录 HTML，返回合法记录与解析异常清单。"""
    ts = crawled_at_utc or datetime.now(timezone.utc).isoformat()
    soup = BeautifulSoup(html, "html.parser")
    cards = soup.select("article.product_pod")

    records: list[MarketProductRecord] = []
    parse_errors: list[str] = []

    for idx, card in enumerate(cards, start=1):
        try:
            anchor = card.select_one("h3 a")
            price_el = card.select_one("p.price_color")
            rating_el = card.select_one("p.star-rating")
            avail_el = card.select_one("p.instock.availability")

            if not anchor or not price_el:
                raise ValueError("缺少标题链接或价格节点")

            title = str(anchor.get("title") or anchor.get_text(strip=True)).strip()
            rel_href = str(anchor.get("href") or "").strip()
            canonical_url = urljoin(BASE_CATALOG_URL, rel_href)

            currency, price_raw = parse_price(price_el.get_text(strip=True))
            if price_raw <= 0:
                raise ValueError(f"非法价格 {price_raw}")

            rating = parse_star_rating(rating_el.get("class") if rating_el else None)
            avail_text = avail_el.get_text(" ", strip=True).lower() if avail_el else ""
            in_stock = "in stock" in avail_text

            price_cny = round(price_raw * gbp_to_cny, 2) if currency == "GBP" else price_raw
            product_key = compute_product_key(canonical_url)
            content_hash = compute_content_hash(title, price_raw, rating, in_stock)

            records.append(
                MarketProductRecord(
                    product_key=product_key,
                    title=title,
                    product_url=canonical_url,
                    currency=currency,
                    price_raw=price_raw,
                    price_cny=price_cny,
                    rating=rating,
                    in_stock=in_stock,
                    content_hash=content_hash,
                    page_num=page_num,
                    crawled_at_utc=ts,
                )
            )
        except Exception as exc:
            parse_errors.append(f"page={page_num} card#{idx}: {exc}")

    return records, parse_errors


def crawl_market_pages(
    max_pages: int = 5,
    gbp_to_cny: float = 9.0,
    client: ResilientHttpClient | None = None,
) -> tuple[list[MarketProductRecord], list[str], ResilientHttpClient]:
    """顺序分页抓取前 max_pages 页商品行情（每页 20 件），保留频率控制与观测指标。"""
    http = client or ResilientHttpClient(min_interval_sec=0.2, jitter_sec=0.1)
    all_records: list[MarketProductRecord] = []
    all_errors: list[str] = []

    for page_num in range(1, max_pages + 1):
        url = f"{BASE_CATALOG_URL}page-{page_num}.html"
        html = http.get_text(url)
        page_records, page_errors = parse_catalog_page(
            html=html,
            page_num=page_num,
            gbp_to_cny=gbp_to_cny,
        )
        all_records.extend(page_records)
        all_errors.extend(page_errors)

    return all_records, all_errors, http


def ensure_crawler_tables(con: duckdb.DuckDBPyConnection) -> None:
    """在本地 DuckDB 数仓中初始化爬虫 ODS 表与运行监控表（标准 SQL 兼容 MySQL 思路）。"""
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS ods_crawled_fx_rates (
            rate_code VARCHAR PRIMARY KEY,
            base_currency VARCHAR,
            quote_currency VARCHAR,
            rate DOUBLE,
            rate_type VARCHAR,
            source VARCHAR,
            fetched_at_utc VARCHAR
        );
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS ods_crawled_market_products (
            product_key VARCHAR PRIMARY KEY,
            title VARCHAR NOT NULL,
            product_url VARCHAR NOT NULL,
            currency VARCHAR NOT NULL,
            price_raw DOUBLE NOT NULL,
            price_cny DOUBLE NOT NULL,
            rating INTEGER,
            in_stock BOOLEAN,
            content_hash VARCHAR NOT NULL,
            page_num INTEGER,
            first_seen_utc VARCHAR NOT NULL,
            last_updated_utc VARCHAR NOT NULL
        );
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS ops_crawl_runs (
            run_id VARCHAR PRIMARY KEY,
            job_name VARCHAR NOT NULL,
            started_at_utc VARCHAR NOT NULL,
            duration_sec DOUBLE NOT NULL,
            total_requests INTEGER,
            success_requests INTEGER,
            retry_count INTEGER,
            failed_requests INTEGER,
            parsed_rows INTEGER,
            inserted_rows INTEGER,
            updated_rows INTEGER,
            skipped_rows INTEGER,
            error_count INTEGER,
            status VARCHAR NOT NULL
        );
        """
    )


def upsert_fx_rates(con: duckdb.DuckDBPyConnection, fx_snapshot: dict[str, Any]) -> int:
    """将双口径汇率快照幂等写入 ods_crawled_fx_rates。"""
    ensure_crawler_tables(con)
    cross = fx_snapshot["cross_rates_to_cny"]
    rows = [
        ("BRL_TO_CNY_LIVE", "BRL", "CNY", cross["BRL_TO_CNY_LIVE"], "live", fx_snapshot["source"], fx_snapshot["fetched_at_utc"]),
        ("BRL_TO_USD_LIVE", "BRL", "USD", cross["BRL_TO_USD_LIVE"], "live", fx_snapshot["source"], fx_snapshot["fetched_at_utc"]),
        ("GBP_TO_CNY_LIVE", "GBP", "CNY", cross["GBP_TO_CNY_LIVE"], "live", fx_snapshot["source"], fx_snapshot["fetched_at_utc"]),
        ("USD_TO_CNY_LIVE", "USD", "CNY", cross["USD_TO_CNY_LIVE"], "live", fx_snapshot["source"], fx_snapshot["fetched_at_utc"]),
        ("BRL_TO_CNY_HIST_2017_2018", "BRL", "CNY", cross["BRL_TO_CNY_HIST_2017_2018"], "historical_anchor", "olist_period_anchor", fx_snapshot["fetched_at_utc"]),
        ("BRL_TO_USD_HIST_2017_2018", "BRL", "USD", cross["BRL_TO_USD_HIST_2017_2018"], "historical_anchor", "olist_period_anchor", fx_snapshot["fetched_at_utc"]),
    ]
    for row in rows:
        con.execute(
            """
            INSERT OR REPLACE INTO ods_crawled_fx_rates
            (rate_code, base_currency, quote_currency, rate, rate_type, source, fetched_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            row,
        )
    return len(rows)


def upsert_market_products(
    con: duckdb.DuckDBPyConnection,
    records: list[MarketProductRecord],
) -> dict[str, int]:
    """基于 product_key + content_hash 实现增量去重与幂等入库。

    返回精确计数：inserted（新增）、updated（价格/库存变更）、skipped（内容未变幂等跳过）。
    """
    ensure_crawler_tables(con)
    existing_map = {
        row[0]: row[1]
        for row in con.execute(
            "SELECT product_key, content_hash FROM ods_crawled_market_products"
        ).fetchall()
    }

    inserted = 0
    updated = 0
    skipped = 0
    seen_in_batch: set[str] = set()

    for rec in records:
        if rec.product_key in seen_in_batch:
            skipped += 1
            continue
        seen_in_batch.add(rec.product_key)

        prev_hash = existing_map.get(rec.product_key)
        if prev_hash is None:
            con.execute(
                """
                INSERT INTO ods_crawled_market_products
                (product_key, title, product_url, currency, price_raw, price_cny,
                 rating, in_stock, content_hash, page_num, first_seen_utc, last_updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.product_key,
                    rec.title,
                    rec.product_url,
                    rec.currency,
                    rec.price_raw,
                    rec.price_cny,
                    rec.rating,
                    rec.in_stock,
                    rec.content_hash,
                    rec.page_num,
                    rec.crawled_at_utc,
                    rec.crawled_at_utc,
                ),
            )
            inserted += 1
        elif prev_hash != rec.content_hash:
            con.execute(
                """
                UPDATE ods_crawled_market_products
                SET title = ?, price_raw = ?, price_cny = ?, rating = ?,
                    in_stock = ?, content_hash = ?, last_updated_utc = ?
                WHERE product_key = ?
                """,
                (
                    rec.title,
                    rec.price_raw,
                    rec.price_cny,
                    rec.rating,
                    rec.in_stock,
                    rec.content_hash,
                    rec.crawled_at_utc,
                    rec.product_key,
                ),
            )
            updated += 1
        else:
            skipped += 1

    return {"inserted": inserted, "updated": updated, "skipped": skipped}


def export_crawled_files(records: list[MarketProductRecord]) -> tuple[Path, Path]:
    """将最新抓取数据同时持久化为 CSV 与 JSON，满足多下游消费习惯。"""
    CRAWLED_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = CRAWLED_DIR / "market_products.csv"
    json_path = CRAWLED_DIR / "market_products.json"

    rows = [asdict(r) for r in records]
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, json_path
