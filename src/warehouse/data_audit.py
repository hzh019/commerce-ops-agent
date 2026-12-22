"""Day 1：Olist 10 万级 9 表真实电商数据集自动化体检与面试痛点实测脚本。

运行方式：
    uv run python -m src.warehouse.data_audit

核心目标：
    1. 摸清 9 张真实表的行数、列数与真实粒度（主键唯一性验证）。
    2. 排查核心字段缺失率与脏数据（为 Day 3 数仓清洗规则提供依据）。
    3. 实测 4 个大厂数分/数研高频面试真坑：
       - 1 对多 JOIN 扇出膨胀（Fan-out Bug）真实误差率
       - 不同订单状态与三大金额口径（商品价 / 含运费 / 实付额）的差异
       - 多源对齐缺口（孤儿类目 / 外币 BRL 口径待换算）
       - 物流履约异常与延迟送达现状（为 Day 5 商家分层策略打基础）
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_OLIST_DIR = PROJECT_ROOT / "data" / "raw" / "olist"
REPORT_PATH = PROJECT_ROOT / "docs" / "Day1_数据体检报告.md"

# 9 张表的逻辑名、文件名及预期业务主键（用于验证真实粒度是否为 1:1）
OLIST_TABLES: list[dict[str, Any]] = [
    {
        "name": "orders",
        "file": "olist_orders_dataset.csv",
        "pk": ["order_id"],
        "desc": "订单主表（下单/审核/发货/签收/预计送达时间与订单状态）",
    },
    {
        "name": "order_items",
        "file": "olist_order_items_dataset.csv",
        "pk": ["order_id", "order_item_id"],
        "desc": "订单明细表（1单可含多件商品，关联 product_id 与 seller_id）",
    },
    {
        "name": "order_payments",
        "file": "olist_order_payments_dataset.csv",
        "pk": ["order_id", "payment_sequential"],
        "desc": "支付流水表（1单可拆分多笔支付，如信用卡+代金券）",
    },
    {
        "name": "order_reviews",
        "file": "olist_order_reviews_dataset.csv",
        "pk": ["review_id"],
        "desc": "用户评价表（1~5星评分与评论，注意 1单可能有多条评价、同 review_id 甚至跨单）",
    },
    {
        "name": "customers",
        "file": "olist_customers_dataset.csv",
        "pk": ["customer_id"],
        "desc": "客户表（注意 customer_id 是订单级，customer_unique_id 才是真实自然人！）",
    },
    {
        "name": "products",
        "file": "olist_products_dataset.csv",
        "pk": ["product_id"],
        "desc": "商品主表（葡语类目、重量与长宽高）",
    },
    {
        "name": "sellers",
        "file": "olist_sellers_dataset.csv",
        "pk": ["seller_id"],
        "desc": "B端商家表（卖家ID及所在州/城市）",
    },
    {
        "name": "category_translation",
        "file": "product_category_name_translation.csv",
        "pk": ["product_category_name"],
        "desc": "葡语->英语类目翻译维表",
    },
    {
        "name": "geolocation",
        "file": "olist_geolocation_dataset.csv",
        "pk": ["geolocation_zip_code_prefix"],
        "desc": "巴西邮编地理坐标表（同一邮编存在大量重复采样点！）",
    },
]


def register_raw_views(con: duckdb.DuckDBPyConnection, data_dir: Path) -> None:
    """将 9 张原始 CSV 注册为 DuckDB 内存视图，零导入延迟秒级查询。"""
    for tbl in OLIST_TABLES:
        csv_path = data_dir / tbl["file"]
        if not csv_path.exists():
            raise FileNotFoundError(
                f"缺少原始数据文件：{csv_path}，请先执行 `uv run python scripts/download_olist.py`"
            )
        # 显式 all_varchar=false 自动类型推断，同时 ignore_errors=false 确保不静默丢行
        escaped = str(csv_path).replace("\\", "/")
        con.execute(
            f"""
            CREATE OR REPLACE VIEW {tbl['name']} AS
            SELECT * FROM read_csv_auto('{escaped}', header=true)
            """
        )


def audit_table_profiles(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """体检 1：各表行数、列数与预期主键唯一性检验。"""
    profiles: list[dict[str, Any]] = []
    for tbl in OLIST_TABLES:
        name = tbl["name"]
        pk_cols = tbl["pk"]
        row_count = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        col_count = len(con.execute(f"DESCRIBE {name}").fetchall())

        pk_expr = " || '|' || ".join(
            [f"COALESCE(CAST({c} AS VARCHAR), '<NULL>')" for c in pk_cols]
        )
        distinct_pk = con.execute(
            f"SELECT COUNT(DISTINCT ({pk_expr})) FROM {name}"
        ).fetchone()[0]
        dup_rows = row_count - distinct_pk

        profiles.append(
            {
                "name": name,
                "rows": row_count,
                "cols": col_count,
                "pk": "+".join(pk_cols),
                "distinct_pk": distinct_pk,
                "dup_rows": dup_rows,
                "is_unique": dup_rows == 0,
                "desc": tbl["desc"],
            }
        )
    return profiles


def audit_key_null_rates(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """体检 2：业务关键字段缺失率扫描。"""
    checks = [
        ("orders", "order_approved_at", "订单审核时间"),
        ("orders", "order_delivered_carrier_date", "交付物流时间"),
        ("orders", "order_delivered_customer_date", "客户实际签收时间"),
        ("products", "product_category_name", "商品葡语类目"),
        ("products", "product_weight_g", "商品重量"),
        ("order_reviews", "review_comment_title", "评论标题"),
        ("order_reviews", "review_comment_message", "评论正文"),
    ]
    results: list[dict[str, Any]] = []
    for table, col, label in checks:
        total, nulls = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_cnt,
                SUM(CASE WHEN {col} IS NULL OR TRIM(CAST({col} AS VARCHAR)) = '' THEN 1 ELSE 0 END) AS null_cnt
            FROM {table}
            """
        ).fetchone()
        results.append(
            {
                "table": table,
                "column": col,
                "label": label,
                "null_cnt": nulls,
                "total_cnt": total,
                "null_rate_pct": round(nulls * 100.0 / total, 2) if total else 0.0,
            }
        )
    return sorted(results, key=lambda x: x["null_rate_pct"], reverse=True)


def audit_fanout_trap(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """体检 3（面试杀手锏）：复现 1 对多直接 JOIN 导致的 GMV 扇出膨胀 Bug。"""
    # 错误示范：直接把 orders、order_items、order_payments 三张表 JOIN 后求和
    naive_rows, naive_payment_sum, naive_item_sum = con.execute(
        """
        SELECT
            COUNT(*) AS joined_rows,
            ROUND(SUM(p.payment_value), 2) AS inflated_payment_gmv,
            ROUND(SUM(i.price + i.freight_value), 2) AS inflated_item_gmv
        FROM orders o
        JOIN order_items i ON o.order_id = i.order_id
        JOIN order_payments p ON o.order_id = p.order_id
        WHERE o.order_status = 'delivered'
        """
    ).fetchone()

    # 正确做法：先在各自明细表按 order_id 预聚合至“订单粒度”，再回连主表
    correct_orders, correct_payment_sum, correct_item_sum = con.execute(
        """
        WITH item_agg AS (
            SELECT
                order_id,
                SUM(price) AS item_price_total,
                SUM(freight_value) AS freight_total,
                COUNT(*) AS item_cnt
            FROM order_items
            GROUP BY order_id
        ),
        pay_agg AS (
            SELECT
                order_id,
                SUM(payment_value) AS payment_total,
                COUNT(*) AS pay_cnt
            FROM order_payments
            GROUP BY order_id
        )
        SELECT
            COUNT(*) AS delivered_orders,
            ROUND(SUM(COALESCE(p.payment_total, 0)), 2) AS true_payment_gmv,
            ROUND(SUM(COALESCE(i.item_price_total + i.freight_total, 0)), 2) AS true_item_gmv
        FROM orders o
        LEFT JOIN item_agg i ON o.order_id = i.order_id
        LEFT JOIN pay_agg p ON o.order_id = p.order_id
        WHERE o.order_status = 'delivered'
        """
    ).fetchone()

    payment_inflation_pct = round(
        (naive_payment_sum - correct_payment_sum) * 100.0 / correct_payment_sum, 2
    )
    item_inflation_pct = round(
        (naive_item_sum - correct_item_sum) * 100.0 / correct_item_sum, 2
    )

    # 顺便查一下“真实自然人” vs “订单级 customer_id”的差异（复购率计算必考坑）
    total_customer_ids, unique_customers = con.execute(
        "SELECT COUNT(DISTINCT customer_id), COUNT(DISTINCT customer_unique_id) FROM customers"
    ).fetchone()

    return {
        "delivered_orders": correct_orders,
        "naive_joined_rows": naive_rows,
        "naive_payment_gmv": naive_payment_sum,
        "true_payment_gmv": correct_payment_sum,
        "payment_inflation_pct": payment_inflation_pct,
        "naive_item_gmv": naive_item_sum,
        "true_item_gmv": correct_item_sum,
        "item_inflation_pct": item_inflation_pct,
        "total_customer_ids": total_customer_ids,
        "unique_customers": unique_customers,
        "repeat_buyer_gap": total_customer_ids - unique_customers,
    }


def audit_status_and_gmv_definitions(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """体检 4：订单状态分布、时间跨度与不同金额口径差异。"""
    date_min, date_max = con.execute(
        "SELECT MIN(order_purchase_timestamp), MAX(order_purchase_timestamp) FROM orders"
    ).fetchone()

    status_rows = con.execute(
        """
        WITH pay_agg AS (
            SELECT order_id, SUM(payment_value) AS pay_amt FROM order_payments GROUP BY order_id
        )
        SELECT
            o.order_status,
            COUNT(*) AS order_cnt,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS order_pct,
            ROUND(SUM(COALESCE(p.pay_amt, 0)), 2) AS pay_amt_brl
        FROM orders o
        LEFT JOIN pay_agg p ON o.order_id = p.order_id
        GROUP BY o.order_status
        ORDER BY order_cnt DESC
        """
    ).fetchall()

    # 对比全状态实付 GMV vs 已送达实付净额 vs 已送达纯商品价（不含运费）
    all_pay, delivered_pay, delivered_price_only, delivered_freight = con.execute(
        """
        WITH item_agg AS (
            SELECT order_id, SUM(price) AS item_price, SUM(freight_value) AS freight
            FROM order_items GROUP BY order_id
        ),
        pay_agg AS (
            SELECT order_id, SUM(payment_value) AS pay_amt
            FROM order_payments GROUP BY order_id
        )
        SELECT
            ROUND(SUM(COALESCE(p.pay_amt, 0)), 2) AS all_pay,
            ROUND(SUM(CASE WHEN o.order_status = 'delivered' THEN COALESCE(p.pay_amt, 0) ELSE 0 END), 2) AS delivered_pay,
            ROUND(SUM(CASE WHEN o.order_status = 'delivered' THEN COALESCE(i.item_price, 0) ELSE 0 END), 2) AS delivered_price_only,
            ROUND(SUM(CASE WHEN o.order_status = 'delivered' THEN COALESCE(i.freight, 0) ELSE 0 END), 2) AS delivered_freight
        FROM orders o
        LEFT JOIN item_agg i ON o.order_id = i.order_id
        LEFT JOIN pay_agg p ON o.order_id = p.order_id
        """
    ).fetchone()

    return {
        "date_min": str(date_min),
        "date_max": str(date_max),
        "status_rows": status_rows,
        "all_pay_brl": all_pay,
        "delivered_pay_brl": delivered_pay,
        "delivered_price_only_brl": delivered_price_only,
        "delivered_freight_brl": delivered_freight,
    }


def audit_alignment_and_fulfillment(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """体检 5：多源类目映射缺口 + 物流履约异常体检。"""
    # 找出商品表中有葡语类目、但翻译维表中完全缺失的“孤儿类目”
    unmapped_categories = con.execute(
        """
        SELECT
            p.product_category_name,
            COUNT(*) AS product_cnt
        FROM products p
        LEFT JOIN category_translation t
            ON p.product_category_name = t.product_category_name
        WHERE p.product_category_name IS NOT NULL
          AND TRIM(p.product_category_name) <> ''
          AND t.product_category_name_english IS NULL
        GROUP BY p.product_category_name
        ORDER BY product_cnt DESC
        """
    ).fetchall()

    # 物流履约健康与异常时间检测
    (
        delivered_total,
        missing_delivered_ts,
        delivered_before_carrier,
        carrier_before_purchase,
        late_delivered,
        avg_delivery_days,
    ) = con.execute(
        """
        SELECT
            COUNT(*) AS delivered_total,
            SUM(CASE WHEN order_delivered_customer_date IS NULL THEN 1 ELSE 0 END) AS missing_delivered_ts,
            SUM(CASE WHEN order_delivered_customer_date < order_delivered_carrier_date THEN 1 ELSE 0 END) AS delivered_before_carrier,
            SUM(CASE WHEN order_delivered_carrier_date < order_purchase_timestamp THEN 1 ELSE 0 END) AS carrier_before_purchase,
            SUM(CASE WHEN order_delivered_customer_date > order_estimated_delivery_date THEN 1 ELSE 0 END) AS late_delivered,
            ROUND(AVG(date_diff('hour', order_purchase_timestamp, order_delivered_customer_date) / 24.0), 2) AS avg_delivery_days
        FROM orders
        WHERE order_status = 'delivered'
        """
    ).fetchone()

    seller_cnt, review_avg = con.execute(
        """
        SELECT
            (SELECT COUNT(DISTINCT seller_id) FROM sellers),
            (SELECT ROUND(AVG(review_score), 3) FROM order_reviews)
        """
    ).fetchone()

    return {
        "unmapped_categories": unmapped_categories,
        "delivered_total": delivered_total,
        "missing_delivered_ts": missing_delivered_ts,
        "delivered_before_carrier": delivered_before_carrier,
        "carrier_before_purchase": carrier_before_purchase,
        "late_delivered": late_delivered,
        "late_rate_pct": round(late_delivered * 100.0 / delivered_total, 2),
        "avg_delivery_days": avg_delivery_days,
        "seller_cnt": seller_cnt,
        "review_avg": review_avg,
    }


def save_markdown_report(
    profiles: list[dict[str, Any]],
    nulls: list[dict[str, Any]],
    fanout: dict[str, Any],
    gmv: dict[str, Any],
    align: dict[str, Any],
) -> None:
    """将完整实测体检结果持久化为 Markdown 报告，供数仓建模与面试复盘引用。"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Day 1 真实电商数据集（Olist 9 表）自动化体检报告",
        "",
        f"> **时间跨度**：`{gmv['date_min']}` 至 `{gmv['date_max']}`  |  **B 端商家总数**：`{align['seller_cnt']:,}` 家  |  **全平台平均评分**：`{align['review_avg']} / 5.0`",
        "",
        "## 一、9 张原始表规模与主键粒度验证",
        "",
        "| 逻辑表名 | 行数 | 列数 | 预期主键 | 重复行数 | 唯一性 | 业务说明 |",
        "| :--- | ---: | ---: | :--- | ---: | :---: | :--- |",
    ]
    for p in profiles:
        flag = "通过" if p["is_unique"] else "存在重复"
        lines.append(
            f"| `{p['name']}` | {p['rows']:,} | {p['cols']} | `{p['pk']}` | {p['dup_rows']:,} | {flag} | {p['desc']} |"
        )

    lines.extend(
        [
            "",
            "## 二、核心字段缺失率排查",
            "",
            "| 表名 | 字段 | 业务含义 | 缺失行数 | 总行数 | 缺失率 |",
            "| :--- | :--- | :--- | ---: | ---: | ---: |",
        ]
    )
    for n in nulls:
        lines.append(
            f"| `{n['table']}` | `{n['column']}` | {n['label']} | {n['null_cnt']:,} | {n['total_cnt']:,} | {n['null_rate_pct']}% |"
        )

    lines.extend(
        [
            "",
            "## 三、高频面试真坑实测：1 对多 JOIN 扇出膨胀（Fan-out Bug）",
            "",
            "在 `order_status = 'delivered'` 条件下对比两种 SQL 写法：",
            "",
            "| 计算方式 | 关联后行数 | 实付总额（BRL） | 商品+运费总额（BRL） | 扇出膨胀误差 |",
            "| :--- | ---: | ---: | ---: | ---: |",
            f"| 错误写法（直接 `orders JOIN order_items JOIN order_payments`） | {fanout['naive_joined_rows']:,} | {fanout['naive_payment_gmv']:,.2f} | {fanout['naive_item_gmv']:,.2f} | 实付虚增 **+{fanout['payment_inflation_pct']}%** / 商品虚增 **+{fanout['item_inflation_pct']}%** |",
            f"| 正确写法（明细表先按 `order_id` 预聚合再回连主表） | {fanout['delivered_orders']:,} | {fanout['true_payment_gmv']:,.2f} | {fanout['true_item_gmv']:,.2f} | 基准真实口径 |",
            "",
            f"- **客户粒度陷阱**：`customers` 表中 `COUNT(DISTINCT customer_id) = {fanout['total_customer_ids']:,}`，而真实自然人 `COUNT(DISTINCT customer_unique_id) = {fanout['unique_customers']:,}`（差值 `{fanout['repeat_buyer_gap']:,}` 对应复购订单）。用错 ID 会导致复购率恒为 0%！",
            "",
            "## 四、订单状态分布与金额口径差异（单位：巴西雷亚尔 BRL）",
            "",
            f"- **全状态实付总额（广义 GMV）**：`{gmv['all_pay_brl']:,.2f} BRL`",
            f"- **已送达实付总额（有效成交额）**：`{gmv['delivered_pay_brl']:,.2f} BRL`",
            f"- **已送达纯商品额（不含运费）**：`{gmv['delivered_price_only_brl']:,.2f} BRL`（运费占比 `{round(gmv['delivered_freight_brl'] * 100.0 / (gmv['delivered_price_only_brl'] + gmv['delivered_freight_brl']), 2)}%`）",
            "",
            "| 订单状态 | 订单数 | 占比 | 实付金额（BRL） |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for status, cnt, pct, amt in gmv["status_rows"]:
        lines.append(f"| `{status}` | {cnt:,} | {pct}% | {amt:,.2f} |")

    unmapped_str = (
        "、".join([f"`{cat}`({cnt}件)" for cat, cnt in align["unmapped_categories"]])
        if align["unmapped_categories"]
        else "无"
    )
    lines.extend(
        [
            "",
            "## 五、多源对齐缺口与 B 端物流履约异常（为 Day 2/3/5 提供真实输入）",
            "",
            f"1. **翻译维表孤儿类目**：`products` 中存在但翻译维表缺失的类目为：{unmapped_str}（若直接 `INNER JOIN` 会直接丢数！需在 DWD 层兜底映射）。",
            "2. **外币口径待换算**：所有交易额均为 `BRL`，需通过 **Day 2 合规汇率爬虫** 拉取实时/参考汇率在 DWD 层统一输出 `amount_cny` / `amount_usd`。",
            f"3. **已送达订单履约异常统计**（样本 `{align['delivered_total']:,}` 单）：",
            f"   - 已标记 `delivered` 但缺签收时间：`{align['missing_delivered_ts']}` 单",
            f"   - 物流时间倒挂（签收早于交付物流）：`{align['delivered_before_carrier']}` 单",
            f"   - 交付物流早于下单时间：`{align['carrier_before_purchase']}` 单",
            f"   - **延迟送达订单数**：`{align['late_delivered']:,}` 单（**延迟率 `{align['late_rate_pct']}%`**，平均履约时长 **`{align['avg_delivery_days']}` 天**）——直接说明为什么电商 B 端商家流量扶持策略必须把「履约准时率」设为硬指标！",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    console = Console()
    console.rule("[bold cyan]CommerceOps-Agent · Day 1 Olist 真实数据集自动化体检[/bold cyan]")

    con = duckdb.connect(database=":memory:")
    register_raw_views(con, RAW_OLIST_DIR)

    profiles = audit_table_profiles(con)
    nulls = audit_key_null_rates(con)
    fanout = audit_fanout_trap(con)
    gmv = audit_status_and_gmv_definitions(con)
    align = audit_alignment_and_fulfillment(con)

    # 控制台美观展示核心表画像
    tbl = Table(title="1. 原始 9 表规模与主键唯一性检查")
    tbl.add_column("表名", style="cyan")
    tbl.add_column("行数", justify="right")
    tbl.add_column("列数", justify="right")
    tbl.add_column("预期主键")
    tbl.add_column("重复行", justify="right")
    tbl.add_column("状态", justify="center")
    for p in profiles:
        status_str = "[green]唯一[/green]" if p["is_unique"] else "[bold red]有重复![/bold red]"
        tbl.add_row(
            p["name"],
            f"{p['rows']:,}",
            str(p["cols"]),
            p["pk"],
            f"{p['dup_rows']:,}",
            status_str,
        )
    console.print(tbl)

    console.print(
        f"\n[bold yellow]2. 扇出膨胀实测（delivered 订单）：[/bold yellow]"
        f"直接三表 JOIN 导致实付 GMV 虚增 [bold red]+{fanout['payment_inflation_pct']}%[/bold red] "
        f"({fanout['naive_payment_gmv']:,.2f} vs 真实 {fanout['true_payment_gmv']:,.2f} BRL)，"
        f"商品+运费虚增 [bold red]+{fanout['item_inflation_pct']}%[/bold red]！"
    )
    console.print(
        f"[bold yellow]3. 客户粒度陷阱：[/bold yellow]"
        f"customer_id={fanout['total_customer_ids']:,} vs 真实自然人 customer_unique_id={fanout['unique_customers']:,} "
        f"（复购差值 {fanout['repeat_buyer_gap']:,}）"
    )
    console.print(
        f"[bold yellow]4. 履约体检：[/bold yellow]"
        f"延迟送达 {align['late_delivered']:,} 单（延迟率 [bold red]{align['late_rate_pct']}%[/bold red]），"
        f"平均履约 {align['avg_delivery_days']} 天，时间倒挂异常 {align['delivered_before_carrier'] + align['carrier_before_purchase']} 单。"
    )
    console.print(
        f"[bold yellow]5. 多源翻译缺口：[/bold yellow]未映射葡语类目 = {align['unmapped_categories']}"
    )

    save_markdown_report(profiles, nulls, fanout, gmv, align)
    console.print(f"\n[bold green]完整体检报告已保存至：{REPORT_PATH}[/bold green]")


if __name__ == "__main__":
    main()
