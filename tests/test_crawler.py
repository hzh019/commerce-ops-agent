"""Day 2 合规爬虫解析、指纹去重与幂等入库单元测试（纯离线确定性测试）。"""

from __future__ import annotations

import duckdb

from src.crawler.market_crawler import (
    compute_content_hash,
    parse_catalog_page,
    parse_price,
    parse_star_rating,
    upsert_market_products,
)

SAMPLE_HTML = """
<html><body>
  <article class="product_pod">
    <p class="star-rating Three"></p>
    <h3><a href="a-light-in-the-attic_1000/index.html" title="A Light in the Attic">A Light in the ...</a></h3>
    <div class="product_price">
      <p class="price_color">Â£51.77</p>
      <p class="instock availability"> In stock </p>
    </div>
  </article>
  <article class="product_pod">
    <p class="star-rating Five"></p>
    <h3><a href="tipping-the-velvet_999/index.html" title="Tipping the Velvet">Tipping the Velvet</a></h3>
    <div class="product_price">
      <p class="price_color">£53.74</p>
      <p class="instock availability"> Out of stock </p>
    </div>
  </article>
</body></html>
"""


def test_parse_price_and_rating() -> None:
    assert parse_price("Â£51.77") == ("GBP", 51.77)
    assert parse_price("R$ 1,299.50") == ("BRL", 1299.50)
    assert parse_star_rating(["star-rating", "Four"]) == 4
    assert parse_star_rating(["star-rating", "Unknown"]) == 0


def test_parse_catalog_and_idempotent_upsert() -> None:
    records, errors = parse_catalog_page(SAMPLE_HTML, page_num=1, gbp_to_cny=9.2)
    assert errors == []
    assert len(records) == 2
    assert records[0].title == "A Light in the Attic"
    assert records[0].price_cny == round(51.77 * 9.2, 2)
    assert records[0].rating == 3
    assert records[0].in_stock is True
    assert records[1].in_stock is False

    con = duckdb.connect(":memory:")
    # 第 1 次写入：全部新增
    first = upsert_market_products(con, records)
    assert first == {"inserted": 2, "updated": 0, "skipped": 0}

    # 第 2 次重跑同样数据：必须 100% 指纹跳过（0 新增、0 更新）
    second = upsert_market_products(con, records)
    assert second == {"inserted": 0, "updated": 0, "skipped": 2}

    # 模拟第 1 条商品降价：应触发精准 updated=1、skipped=1
    records[0].price_raw = 49.00
    records[0].price_cny = round(49.00 * 9.2, 2)
    records[0].content_hash = compute_content_hash(
        records[0].title, records[0].price_raw, records[0].rating, records[0].in_stock
    )
    third = upsert_market_products(con, records)
    assert third == {"inserted": 0, "updated": 1, "skipped": 1}
    con.close()
