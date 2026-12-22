"""轻量双语语义知识检索引擎（纯 Python 标准库实现，零重型向量库依赖）。

设计灵感源自 agno-agi/dash 语义知识层架构：
- 加载 business_metrics.yaml（指标口径与防坑红线）、table_schemas.yaml（数仓表契约）、golden_sql.json（DuckDB 黄金 SQL）
- 使用“中英文词元 + 中文 2/3-gram + 电商领域同义概念归一化 + TF-IDF 余弦相似度 + 别名命中加权”
- 面向 Text-to-SQL（LLM 模式与离线规则模式）输出高相关、防幻觉的结构化知识上下文
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any

import yaml

KNOWLEDGE_DIR = Path(__file__).resolve().parent

# 中文高频泛化停用 2-gram（降低问答礼貌语/虚词噪声）
STOP_NGRAMS: frozenset[str] = frozenset(
    {
        "帮我", "请问", "一下", "什么", "哪些", "多少", "怎么", "怎样", "如何",
        "查询", "查看", "统计", "分析", "列出", "显示", "展示", "给我", "看看",
        "一下", "这个", "那个", "的是", "以及", "还有", "或者", "并且", "关于",
        "一下", "情况", "数据", "结果", "表里", "表中", "里面", "其中", "分别",
    }
)

# 电商数仓领域同义词归一化规则：(触发关键词/短语元组, 注入的统一语义概念标签)
DOMAIN_CONCEPT_RULES: list[tuple[tuple[str, ...], str]] = [
    (("gmv", "成交额", "销售额", "营收", "交易额", "总金额", "实付"), "_concept_gmv"),
    (("广义gmv", "下单总额", "下单gmv", "全状态", "gross"), "_concept_gross_gmv"),
    (("纯商品", "商品货值", "不含运费", "净货值", "item_price"), "_concept_item_price"),
    (("运费", "邮费", "物流成本", "freight"), "_concept_freight"),
    (("客单价", "笔单价", "aov", "平均订单金额", "单均"), "_concept_aov"),
    (("复购", "回头客", "老客", "重复购买", "repeat", "customer_unique_id"), "_concept_repeat"),
    (("准时", "延迟", "逾期", "履约", "配送", "送达", "时效", "物流", "on_time", "delivery", "late"), "_concept_fulfillment"),
    (("评分", "差评", "好评", "满意度", "口碑", "review", "星级"), "_concept_review"),
    (("商家", "卖家", "店铺", "b端", "merchant", "seller"), "_concept_merchant"),
    (("分层", "分级", "五档", "四象限", "tier", "标杆", "高潜", "扶持", "调价", "预警", "长尾", "冷启"), "_concept_tier"),
    (("s档", "s_头部标杆", "头部标杆", "s级"), "_concept_tier_s"),
    (("a档", "a_高潜待扶持", "高潜待扶持", "高潜商家", "待扶持", "潜力商家", "a级"), "_concept_tier_a"),
    (("b档", "b_价格虚高待调价", "价格虚高", "待调价", "溢价", "b级"), "_concept_tier_b"),
    (("c档", "c_履约风险预警", "履约风险", "风险预警", "整改", "c级"), "_concept_tier_c"),
    (("d档", "d_长尾冷启观察", "长尾冷启", "冷启动", "d级"), "_concept_tier_d"),
    (("价格力", "价格指数", "性价比", "中位价", "price_index"), "_concept_price_index"),
    (("潜力分", "综合分", "健康分", "growth_potential"), "_concept_growth_score"),
    (("类目", "品类", "商品分类", "category"), "_concept_category"),
    (("环比", "月度", "每月", "各月", "按月", "走势", "趋势", "lag", "mom", "purchase_month"), "_concept_monthly"),
    (("支付方式", "信用卡", "boleto", "代金券", "借记卡", "payment_type"), "_concept_payment"),
    (("订单状态", "取消", "canceled", "shipped", "status"), "_concept_order_status"),
    (("跨州", "同州", "异地发货", "同省"), "_concept_cross_state"),
    (("各州", "按州", "所在州", "地区", "区域", "圣保罗", "里约", "米纳斯", "state"), "_concept_state"),
    (("汇率", "双口径", "人民币", "雷亚尔", "cny", "brl", "gbp", "fx"), "_concept_fx"),
    (("爬虫", "爬取", "外部商品", "外部行情", "市场行情", "在库", "竞品", "crawled", "market_products"), "_concept_crawled"),
    (("帕累托", "累计占比", "前十", "top", "排行", "排名", "榜单", "rank"), "_concept_ranking"),
]

_EN_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_ZH_CHUNK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_bilingual(text: str) -> list[str]:
    """将中英混合文本切分为词元 + 中文 2/3-gram + 领域归一化概念标签。"""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = []

    # 1. 英文/数字/下划线标识符词元
    for tok in _EN_TOKEN_RE.findall(lowered):
        if len(tok) >= 2 or tok.isdigit():
            tokens.append(tok)
            if "_" in tok:
                for sub in tok.split("_"):
                    if len(sub) >= 2:
                        tokens.append(sub)

    # 2. 中文连续片段切分 2-gram 与 3-gram
    for chunk in _ZH_CHUNK_RE.findall(lowered):
        n = len(chunk)
        if n == 1:
            tokens.append(chunk)
            continue
        for i in range(n - 1):
            bg = chunk[i : i + 2]
            if bg not in STOP_NGRAMS:
                tokens.append(bg)
        for i in range(n - 2):
            tg = chunk[i : i + 3]
            tokens.append(tg)

    # 3. 轻量领域同义概念归一化（提升中文业务口语与专业术语间的召回对齐）
    for triggers, concept_tag in DOMAIN_CONCEPT_RULES:
        if any(tr in lowered for tr in triggers):
            tokens.append(concept_tag)

    return tokens


@dataclass
class RetrievedItem:
    """单条检索召回条目。"""

    item_type: str  # "metric" | "table" | "example"
    item_id: str
    score: float
    payload: dict[str, Any]


@dataclass
class RetrievalContext:
    """面向 Text-to-SQL 的结构化语义检索上下文。"""

    query: str
    global_rules: list[dict[str, Any]] = field(default_factory=list)
    global_constraints: list[str] = field(default_factory=list)
    metrics: list[RetrievedItem] = field(default_factory=list)
    tables: list[RetrievedItem] = field(default_factory=list)
    examples: list[RetrievedItem] = field(default_factory=list)


class _TfidfIndex:
    """纯 Python 标准库实现的轻量 TF-IDF 余弦相似度检索索引。"""

    def __init__(self) -> None:
        self._docs: list[dict[str, Any]] = []
        self._doc_vectors: list[dict[str, float]] = []
        self._doc_norms: list[float] = []
        self._idf: dict[str, float] = {}

    def build(self, docs: list[dict[str, Any]]) -> None:
        """基于文档列表构建倒排 IDF 与归一化 TF-IDF 向量。

        每篇 doc 需包含：
        - id: str
        - text: str（主检索文本）
        - aliases: list[str]（可选精确别名，命中时加权）
        - payload: dict[str, Any]
        """
        self._docs = docs
        n_docs = len(docs)
        if n_docs == 0:
            self._doc_vectors = []
            self._doc_norms = []
            self._idf = {}
            return

        tokenized_docs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for doc in docs:
            toks = tokenize_bilingual(doc["text"])
            counts = Counter(toks)
            tokenized_docs.append(counts)
            for term in counts:
                df[term] += 1

        self._idf = {
            term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
            for term, freq in df.items()
        }

        self._doc_vectors = []
        self._doc_norms = []
        for counts in tokenized_docs:
            vec: dict[str, float] = {}
            sq_sum = 0.0
            for term, cnt in counts.items():
                w = (1.0 + math.log(cnt)) * self._idf.get(term, 1.0)
                vec[term] = w
                sq_sum += w * w
            self._doc_vectors.append(vec)
            self._doc_norms.append(math.sqrt(sq_sum) if sq_sum > 0 else 1.0)

    def search(self, query: str, item_type: str, top_k: int = 3) -> list[RetrievedItem]:
        """按余弦相似度 + 精确别名命中加权返回 Top-K 文档。"""
        if not self._docs or top_k <= 0:
            return []

        q_tokens = tokenize_bilingual(query)
        q_counts = Counter(q_tokens)
        q_lower = query.lower()

        q_vec: dict[str, float] = {}
        q_sq = 0.0
        for term, cnt in q_counts.items():
            if term in self._idf:
                w = (1.0 + math.log(cnt)) * self._idf[term]
                q_vec[term] = w
                q_sq += w * w
        q_norm = math.sqrt(q_sq) if q_sq > 0 else 1.0

        scored: list[RetrievedItem] = []
        for doc, d_vec, d_norm in zip(self._docs, self._doc_vectors, self._doc_norms):
            dot = 0.0
            for term, qw in q_vec.items():
                dw = d_vec.get(term)
                if dw is not None:
                    dot += qw * dw
            cos_sim = dot / (q_norm * d_norm) if dot > 0 else 0.0

            # 精确别名/核心词命中加权（防止短问句因词数少导致得分偏低）
            alias_boost = 0.0
            for alias in doc.get("aliases", []):
                al = str(alias).strip().lower()
                if len(al) >= 2 and al in q_lower:
                    alias_boost = max(alias_boost, 0.22)
            # 强信号精确表名/枚举名命中加权
            for exact_key in doc.get("exact_keys", []):
                ek = str(exact_key).strip().lower()
                if len(ek) >= 3 and ek in q_lower:
                    alias_boost = max(alias_boost, 0.35)

            final_score = round(cos_sim + alias_boost, 4)
            scored.append(
                RetrievedItem(
                    item_type=item_type,
                    item_id=doc["id"],
                    score=final_score,
                    payload=doc["payload"],
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


class KnowledgeRetriever:
    """语义知识层统一检索器：管理指标口径、表契约和黄金 SQL 并构建 Prompt 上下文。"""

    def __init__(
        self,
        metrics_path: Path | str | None = None,
        schemas_path: Path | str | None = None,
        golden_sql_path: Path | str | None = None,
    ) -> None:
        self.metrics_path = Path(metrics_path) if metrics_path else KNOWLEDGE_DIR / "business_metrics.yaml"
        self.schemas_path = Path(schemas_path) if schemas_path else KNOWLEDGE_DIR / "table_schemas.yaml"
        self.golden_sql_path = Path(golden_sql_path) if golden_sql_path else KNOWLEDGE_DIR / "golden_sql.json"

        self.metrics_data: dict[str, Any] = {}
        self.schemas_data: dict[str, Any] = {}
        self.golden_examples: list[dict[str, Any]] = []
        self._table_map: dict[str, dict[str, Any]] = {}
        self._metric_map: dict[str, dict[str, Any]] = {}

        self._metric_index = _TfidfIndex()
        self._table_index = _TfidfIndex()
        self._example_index = _TfidfIndex()

        self._load_and_index()

    def _load_and_index(self) -> None:
        """加载 YAML / JSON 知识资产并建立三路 TF-IDF 索引。"""
        with self.metrics_path.open("r", encoding="utf-8") as f:
            self.metrics_data = yaml.safe_load(f) or {}
        with self.schemas_path.open("r", encoding="utf-8") as f:
            self.schemas_data = yaml.safe_load(f) or {}
        with self.golden_sql_path.open("r", encoding="utf-8") as f:
            self.golden_examples = json.load(f) or []

        # 1. 构建业务指标索引
        metric_docs: list[dict[str, Any]] = []
        for m in self.metrics_data.get("metrics", []):
            self._metric_map[m["id"]] = m
            aliases = m.get("aliases", [])
            text = " ".join(
                [
                    m.get("id", ""),
                    m.get("name", ""),
                    " ".join(aliases),
                    m.get("category", ""),
                    m.get("definition", ""),
                    m.get("formula", ""),
                    m.get("recommended_table", ""),
                    m.get("pitfalls", ""),
                ]
            )
            metric_docs.append(
                {
                    "id": m["id"],
                    "text": text,
                    "aliases": [m.get("name", ""), *aliases],
                    "exact_keys": [m["id"]],
                    "payload": m,
                }
            )
        self._metric_index.build(metric_docs)

        # 2. 构建数仓表 Schema 索引
        table_docs: list[dict[str, Any]] = []
        for t in self.schemas_data.get("tables", []):
            tname = t["table_name"]
            self._table_map[tname] = t
            col_desc = " ".join(f"{c['name']} {c.get('desc', '')}" for c in t.get("columns", []))
            text = " ".join(
                [
                    tname,
                    t.get("layer", ""),
                    t.get("grain", ""),
                    t.get("business_purpose", ""),
                    t.get("anti_fanout_rules", ""),
                    col_desc,
                ]
            )
            table_docs.append(
                {
                    "id": tname,
                    "text": text,
                    "aliases": [tname],
                    "exact_keys": [tname],
                    "payload": t,
                }
            )
        self._table_index.build(table_docs)

        # 3. 构建黄金 SQL 范例索引
        example_docs: list[dict[str, Any]] = []
        for ex in self.golden_examples:
            variants = ex.get("question_variants", [])
            tables = ex.get("tables", [])
            metrics = ex.get("metrics", [])
            metric_names = [self._metric_map[mid]["name"] for mid in metrics if mid in self._metric_map]
            text = " ".join(
                [
                    ex.get("question", ""),
                    " ".join(variants),
                    ex.get("intent", ""),
                    " ".join(tables),
                    " ".join(metrics),
                    " ".join(metric_names),
                    ex.get("expected_notes", ""),
                ]
            )
            example_docs.append(
                {
                    "id": ex["id"],
                    "text": text,
                    "aliases": [ex.get("question", ""), *variants],
                    "exact_keys": [*tables],
                    "payload": ex,
                }
            )
        self._example_index.build(example_docs)

    def retrieve_metrics(self, query: str, top_k: int = 4) -> list[RetrievedItem]:
        """根据自然语言问句召回 Top-K 相关业务指标口径。"""
        return self._metric_index.search(query, item_type="metric", top_k=top_k)

    def retrieve_tables(self, query: str, top_k: int = 4) -> list[RetrievedItem]:
        """根据自然语言问句召回 Top-K 相关数仓表 Schema。"""
        return self._table_index.search(query, item_type="table", top_k=top_k)

    def retrieve_examples(self, query: str, top_k: int = 3) -> list[RetrievedItem]:
        """根据自然语言问句召回 Top-K 相似黄金 SQL 范例。"""
        return self._example_index.search(query, item_type="example", top_k=top_k)

    def retrieve(
        self,
        query: str,
        top_k_metrics: int = 4,
        top_k_tables: int = 4,
        top_k_examples: int = 3,
    ) -> RetrievalContext:
        """联合召回指标、表 Schema 与黄金 SQL，并自动补齐黄金范例所依赖的缺失表 Schema。"""
        metrics = self.retrieve_metrics(query, top_k=top_k_metrics)
        tables = self.retrieve_tables(query, top_k=top_k_tables)
        examples = self.retrieve_examples(query, top_k=top_k_examples)

        # 图谱联动补齐：确保 Top 黄金范例用到的表均出现在 Schema 上下文中，避免 LLM 缺字段
        existing_tables = {item.item_id for item in tables}
        for ex in examples[:2]:
            for tname in ex.payload.get("tables", []):
                if tname not in existing_tables and tname in self._table_map:
                    tables.append(
                        RetrievedItem(
                            item_type="table",
                            item_id=tname,
                            score=round(max(0.1, ex.score * 0.8), 4),
                            payload=self._table_map[tname],
                        )
                    )
                    existing_tables.add(tname)

        return RetrievalContext(
            query=query,
            global_rules=self.metrics_data.get("global_rules", []),
            global_constraints=self.schemas_data.get("global_constraints", []),
            metrics=metrics,
            tables=tables,
            examples=examples,
        )

    def build_prompt_context(self, ctx: RetrievalContext) -> str:
        """将召回结果拼装为结构化、防幻觉的中文 Prompt 知识上下文。"""
        lines: list[str] = []

        # 1. 全局业务与防扇出红线
        lines.append("## 一、全局数仓红线与防坑约束")
        for rule in ctx.global_rules:
            lines.append(f"- **{rule['title']}**：{rule['detail'].strip()}")
        for constraint in ctx.global_constraints:
            lines.append(f"- {constraint}")

        # 2. 相关业务指标口径
        lines.append("\n## 二、召回的核心业务指标口径")
        for item in ctx.metrics:
            m = item.payload
            lines.append(
                f"- **{m['name']}** (`{m['id']}`, 单位: {m.get('unit', '-')})："
                f"{m['definition'].strip()}\n"
                f"  - 公式：`{m['formula']}` | 推荐表：`{m['recommended_table']}`\n"
                f"  - 注意事项：{m.get('pitfalls', '无')}"
            )

        # 3. 相关数据表 Schema 与字段说明
        lines.append("\n## 三、相关 DuckDB 数据表 Schema（严禁编造不存在的表或列名）")
        for item in ctx.tables:
            t = item.payload
            pk = ", ".join(t.get("primary_key", []))
            lines.append(
                f"### 表 `{t['table_name']}`（{t.get('layer', '')} 层 | 粒度：{t.get('grain', '')} | 主键：{pk}）"
            )
            lines.append(f"- 适用场景：{t.get('business_purpose', '')}")
            lines.append(f"- 防扇出/使用约束：{t.get('anti_fanout_rules', '')}")
            col_lines = [
                f"  - `{c['name']}` ({c['type']}): {c['desc']}"
                for c in t.get("columns", [])
            ]
            lines.extend(col_lines)

        # 4. 相似黄金 SQL 范例
        lines.append("\n## 四、相似 DuckDB 黄金 SQL 范例（Few-Shot 参考）")
        for idx, item in enumerate(ctx.examples, start=1):
            ex = item.payload
            lines.append(f"### 范例 {idx}（{ex['id']} | 意图：{ex.get('intent', '')}）")
            lines.append(f"- 问句：{ex['question']}")
            lines.append(f"- 口径说明：{ex.get('expected_notes', '')}")
            lines.append(f"```sql\n{ex['sql'].strip()}\n```")

        return "\n".join(lines)
