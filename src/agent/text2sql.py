"""自纠错 Text-to-SQL 引擎（支持在线 LLM 自纠错模式与离线语义规则模式）。

双模式架构：
1. `llm` 模式（配置 ARK_API_KEY 或 DASHSCOPE_API_KEY 时）：
   语义知识层召回（业务指标 + 表 Schema + 黄金 SQL） -> LLM 生成 SQL 与口径解释 ->
   `sql_guard` 只读白名单安全校验 -> DuckDB 只读执行 -> 报错自动携带异常信息进入最多 2 轮 Self-Correction。
2. `semantic_offline` 模式（未配置 Key 或显式指定离线模式时）：
   基于 `KnowledgeRetriever` 召回最匹配黄金 SQL + 轻量规则槽位替换（Top N / 年月 / 州代码 / 商家层级 / 中文类目） ->
   `sql_guard` 安全校验 -> DuckDB 只读执行，保证零 Key 下系统与看板依然流畅、准确、零编造。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from typing import Any

import duckdb

from src.agent.llm_client import UnifiedLLMClient
from src.agent.sql_guard import GuardResult, validate_and_sanitize_sql
from src.knowledge.retriever import KnowledgeRetriever, RetrievalContext

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WAREHOUSE_PATH = PROJECT_ROOT / "data" / "warehouse.duckdb"

# 巴西 27 个州缩写集合（严格用于精准提取）
BRAZIL_STATES: frozenset[str] = frozenset(
    {
        "SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "ES", "GO",
        "PE", "CE", "PA", "MT", "MA", "MS", "PB", "PI", "RN", "AL",
        "SE", "TO", "RO", "AM", "AC", "AP", "RR",
    }
)

# 常见巴西州中文别名 -> 标准两字母缩写
CN_STATE_ALIASES: dict[str, str] = {
    "圣保罗": "SP",
    "里约热内卢": "RJ",
    "里约": "RJ",
    "米纳斯吉拉斯": "MG",
    "米纳斯": "MG",
    "南里奥格兰德": "RS",
    "巴拉那": "PR",
    "圣卡塔琳娜": "SC",
    "巴伊亚": "BA",
    "巴西利亚": "DF",
    "联邦区": "DF",
    "圣灵州": "ES",
    "戈亚斯": "GO",
    "伯南布哥": "PE",
    "塞阿拉": "CE",
}

# B 端商家五档分层规则映射（按特征精准度排序）
MERCHANT_TIER_PATTERNS: list[tuple[tuple[str, ...], str]] = [
    (("s_头部标杆", "s档", "s级", "头部标杆", "标杆商家"), "S_头部标杆"),
    (("a_高潜待扶持", "a档", "a级", "高潜待扶持", "高潜商家", "待扶持"), "A_高潜待扶持"),
    (("b_价格虚高待调价", "b档", "b级", "价格虚高", "待调价"), "B_价格虚高待调价"),
    (("c_履约风险预警", "c档", "c级", "履约风险预警", "履约风险", "风险预警"), "C_履约风险预警"),
    (("d_长尾冷启观察", "d档", "d级", "长尾冷启", "冷启观察", "冷启动"), "D_长尾冷启观察"),
]

# 常见高频中文标准类目（供离线模式槽位精准匹配）
KNOWN_CN_CATEGORIES: tuple[str, ...] = (
    "家纺卫浴", "美妆个护", "运动户外", "家具家饰", "电脑配件", "居家日用",
    "钟表礼品", "手机通讯", "园艺工具", "汽车用品", "玩具潮玩", "创意精选",
    "香水香氛", "母婴用品", "消费电子", "文具办公", "箱包配饰", "宠物用品",
    "办公家具", "游戏主机", "旅行箱包", "建材五金", "家用电器", "乐器设备",
    "厨房小电", "家装建材", "综合图书", "食品生鲜", "客厅家具", "家居舒适",
    "影音设备", "酒水饮品", "综合百货", "空调制冷", "专业图书", "鞋靴服饰",
    "电脑整机", "大家电", "男装服饰", "女装服饰", "游戏电脑", "便携厨电",
)

# 中文数字转阿拉伯数字（用于识别“前五”“前三”“前十”等）
_CN_NUM_MAP: dict[str, int] = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    "十五": 15, "二十": 20, "三十": 30, "五十": 50,
}

_TOP_N_RE = re.compile(
    r"(?:top\s*|前\s*|取\s*)(\d{1,3})\s*(?:名|个|家|条|大|位|行|类目|商家|州|月|商品)?",
    re.IGNORECASE,
)
_CN_TOP_N_RE = re.compile(
    r"(?:前|取)(五十|三十|二十|十五|十|[一二两三四五六七八九])\s*(?:名|个|家|条|大|位|行|类目|商家|州|月|商品)?"
)
_MONTH_HYPHEN_RE = re.compile(r"(?<!\d)(201[6-9]|202\d)-(0?[1-9]|1[0-2])(?!\d)")
_MONTH_CN_RE = re.compile(r"(?<!\d)(201[6-9]|202\d)\s*年\s*(0?[1-9]|1[0-2])\s*月")
_YEAR_RE = re.compile(r"(?<!\d)(201[6-9]|202\d)(?!\d)")
_UPPER_STATE_RE = re.compile(r"(?<![A-Za-z_])([A-Z]{2})(?![A-Za-z_])")
_STATE_WITH_ZH_RE = re.compile(r"(?<![A-Za-z_])([A-Za-z]{2})\s*州")

SYSTEM_PROMPT = """你是一名资深电商数仓与商业分析 DuckDB SQL 专家。
请严格根据提供的【业务指标口径】、【DuckDB 数据表 Schema】与【黄金 SQL 范例】回答用户问题。

硬性纪律：
1. 严禁编造 Schema 中不存在的表名或列名；严禁直接 JOIN 原始 Olist ODS 明细表（防 +28.23% 扇出）。
2. 仅允许输出单条只读 DuckDB SQL（SELECT 或 WITH ... SELECT），严禁任何写操作、分号多语句或危险系统函数。
3. 自然人去重与复购率必须用 `customer_unique_id`（严禁用 `customer_id`）；履约时长/准时率必须限定 `is_fulfillment_time_valid = 1`。
4. 金额除法必须使用 `NULLIF(..., 0)` 防止除零，浮点结果合理 `ROUND`。
5. 请严格返回 JSON 对象（不要输出额外闲聊文字），格式如下：
{"sql": "单条 DuckDB 只读 SQL", "explanation": "用1-2句简体中文说明所选表与业务口径"}
"""


@dataclass
class Text2SQLResult:
    """Text-to-SQL 统一结构化返回对象。"""

    question: str
    mode: str  # "llm" | "semantic_offline"
    retrieved_metrics: list[dict[str, Any]] = field(default_factory=list)
    retrieved_examples: list[dict[str, Any]] = field(default_factory=list)
    generated_sql: str = ""
    guard_passed: bool = False
    attempts: int = 0
    error: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        """转换为可直接 JSON 序列化的字典结构。"""
        return asdict(self)


def _normalize_value(value: Any) -> Any:
    """将 DuckDB 返回字段值规范化为 JSON 安全的基础类型。"""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _parse_llm_sql_response(raw_text: str) -> tuple[str, str]:
    """从 LLM 输出中健壮解析 SQL 语句与口径解释。"""
    text = (raw_text or "").strip()
    if not text:
        return "", ""

    # 1. 尝试直接解析 JSON 或提取 JSON 代码块
    json_candidates: list[str] = [text]
    fenced_json = re.search(r"```json\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if fenced_json:
        json_candidates.insert(0, fenced_json.group(1).strip())
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        json_candidates.append(text[brace_start : brace_end + 1])

    for cand in json_candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "sql" in obj:
                return str(obj.get("sql", "")).strip(), str(obj.get("explanation", "")).strip()
        except Exception:
            continue

    # 2. 回退提取 ```sql ... ``` 代码块
    sql_block = re.search(r"```(?:sql|duckdb)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if sql_block:
        sql = sql_block.group(1).strip()
        explanation = re.sub(r"```(?:sql|duckdb)?\s*.*?\s*```", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        return sql, explanation

    # 3. 若整体本身就是 SQL，直接返回
    if re.match(r"^\s*(?:WITH|SELECT)\b", text, re.IGNORECASE):
        return text, ""

    return text, ""


def _extract_top_n(question: str) -> int | None:
    """从中文/英文问句中提取 Top N 参数（范围 1~200）。"""
    m = _TOP_N_RE.search(question)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 200:
            return val
    m_cn = _CN_TOP_N_RE.search(question)
    if m_cn:
        val = _CN_NUM_MAP.get(m_cn.group(1))
        if val is not None:
            return val
    return None


def _extract_month_or_year(question: str) -> tuple[str | None, str | None]:
    """提取问句中的具体月份（YYYY-MM）或年份（YYYY）。"""
    m1 = _MONTH_HYPHEN_RE.search(question)
    if m1:
        return f"{m1.group(1)}-{int(m1.group(2)):02d}", m1.group(1)
    m2 = _MONTH_CN_RE.search(question)
    if m2:
        return f"{m2.group(1)}-{int(m2.group(2)):02d}", m2.group(1)
    m3 = _YEAR_RE.search(question)
    if m3:
        return None, m3.group(1)
    return None, None


def _extract_states(question: str) -> list[str]:
    """提取问句中明确指定的巴西州缩写列表（保持出现顺序去重）。"""
    found: list[str] = []

    def _add(code: str) -> None:
        up = code.upper()
        if up in BRAZIL_STATES and up not in found:
            found.append(up)

    for alias, code in CN_STATE_ALIASES.items():
        if alias in question:
            _add(code)

    for m in _STATE_WITH_ZH_RE.finditer(question):
        _add(m.group(1))

    for m in _UPPER_STATE_RE.finditer(question):
        _add(m.group(1))

    return found


def _extract_merchant_tier(question: str) -> str | None:
    """提取问句中指定的 B 端商家五档分层标准枚举值。"""
    lowered = question.lower()
    for triggers, tier_enum in MERCHANT_TIER_PATTERNS:
        if any(tr in lowered for tr in triggers):
            return tier_enum
    return None


def _extract_cn_category(question: str) -> str | None:
    """提取问句中出现的标准中文商品类目名。"""
    for cat in KNOWN_CN_CATEGORIES:
        if cat in question:
            return cat
    return None


def _inject_where_in_simple_select(sql: str, condition: str) -> str:
    """向无复杂子句歧义的顶层 SELECT 中安全追加 WHERE / AND 条件。"""
    # 找到最外层（括号深度=0）的主查询起点（若含 WITH CTE，则定位主查询最外层 SELECT）
    n = len(sql)
    depth = 0
    in_sq = False
    top_tokens: list[tuple[int, int, str]] = []
    i = 0
    while i < n:
        ch = sql[i]
        if ch == "'":
            in_sq = not in_sq
            i += 1
            continue
        if in_sq:
            i += 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and (ch.isalpha() or ch == "_"):
            start = i
            while i < n and (sql[i].isalnum() or sql[i] == "_"):
                i += 1
            top_tokens.append((start, i, sql[start:i].upper()))
            continue
        i += 1

    # 定位主查询 SELECT 之后的顶层 WHERE / GROUP / ORDER / LIMIT
    select_idx = -1
    for idx, (_, _, word) in enumerate(top_tokens):
        if word == "SELECT":
            select_idx = idx
            break
    if select_idx == -1:
        return sql

    where_pos: int | None = None
    clause_end_pos: int | None = None
    for start, end, word in top_tokens[select_idx + 1 :]:
        if word == "WHERE" and where_pos is None:
            where_pos = end
        elif word in {"GROUP", "HAVING", "ORDER", "LIMIT"}:
            clause_end_pos = start
            break

    if where_pos is not None:
        insert_pos = clause_end_pos if clause_end_pos is not None else len(sql)
        return f"{sql[:insert_pos].rstrip()}\n  AND {condition}\n{sql[insert_pos:].lstrip()}"

    insert_pos = clause_end_pos if clause_end_pos is not None else len(sql)
    return f"{sql[:insert_pos].rstrip()}\nWHERE {condition}\n{sql[insert_pos:].lstrip()}"


def _apply_offline_slot_rules(
    question: str,
    example: dict[str, Any],
) -> tuple[str, list[str]]:
    """离线语义模式轻量规则槽位替换（Top N / 年月 / 州 / 商家层级 / 类目）。"""
    sql = str(example["sql"]).strip()
    hints = example.get("slot_hints", {})
    tables = set(example.get("tables", []))
    applied_notes: list[str] = []

    # 1. 商家五档分层替换
    if hints.get("tier_slot") and "ads_merchant_health" in tables:
        tier = _extract_merchant_tier(question)
        if tier:
            tier_re = re.compile(r"merchant_tier\s*=\s*'[^']+'")
            if tier_re.search(sql):
                sql = tier_re.sub(f"merchant_tier = '{tier}'", sql, count=1)
                # 若模板原为 B 档附带 price_index > 1.35，切到非 B 档时解除该额外阈值
                if tier != "B_价格虚高待调价":
                    sql = re.sub(r"\n?\s*AND\s+price_index\s*>\s*[\d.]+", "", sql, flags=re.IGNORECASE)
                applied_notes.append(f"商家分层={tier}")
            else:
                sql = _inject_where_in_simple_select(sql, f"merchant_tier = '{tier}'")
                applied_notes.append(f"商家分层={tier}")

    # 2. 具体月份 / 年份替换
    if hints.get("month_slot") or hints.get("year_slot"):
        month_val, year_val = _extract_month_or_year(question)
        has_lag = bool(re.search(r"\bLAG\s*\(", sql, re.IGNORECASE))
        if month_val:
            if has_lag:
                # 含 LAG 环比窗口函数时，先放开 CTE 算上月，再在最外层过滤目标单月
                sql = re.sub(r"purchase_month\s+LIKE\s+'20\d{2}%'", "1 = 1", sql, flags=re.IGNORECASE)
                sql = _inject_where_in_simple_select(sql, f"purchase_month = '{month_val}'")
            elif re.search(r"purchase_month\s+LIKE\s+'20\d{2}%'", sql, re.IGNORECASE):
                sql = re.sub(
                    r"purchase_month\s+LIKE\s+'20\d{2}%'",
                    f"purchase_month = '{month_val}'",
                    sql,
                    flags=re.IGNORECASE,
                )
            elif tables & {"ads_monthly_metrics", "dwd_order_wide", "dwd_order_item_wide"}:
                sql = _inject_where_in_simple_select(sql, f"purchase_month = '{month_val}'")
            applied_notes.append(f"月份={month_val}")
        elif year_val:
            if re.search(r"purchase_month\s+LIKE\s+'20\d{2}%'", sql, re.IGNORECASE):
                sql = re.sub(
                    r"purchase_month\s+LIKE\s+'20\d{2}%'",
                    f"purchase_month LIKE '{year_val}%'",
                    sql,
                    flags=re.IGNORECASE,
                )
                applied_notes.append(f"年份={year_val}")
            elif has_lag:
                sql = _inject_where_in_simple_select(sql, f"purchase_month LIKE '{year_val}%'")
                applied_notes.append(f"年份={year_val}")
            elif tables & {"ads_monthly_metrics", "dwd_order_wide", "dwd_order_item_wide"}:
                sql = _inject_where_in_simple_select(sql, f"purchase_month LIKE '{year_val}%'")
                applied_notes.append(f"年份={year_val}")

    # 3. 巴西州代码筛选替换
    if hints.get("state_slot"):
        states = _extract_states(question)
        if states:
            in_expr = ", ".join(f"'{s}'" for s in states)
            state_col = "seller_state" if "ads_merchant_health" in tables else "customer_state"
            cond = f"{state_col} = '{states[0]}'" if len(states) == 1 else f"{state_col} IN ({in_expr})"
            if re.search(r"customer_state\s+IN\s*\([^)]+\)", sql, re.IGNORECASE):
                sql = re.sub(
                    r"customer_state\s+IN\s*\([^)]+\)",
                    cond,
                    sql,
                    count=1,
                    flags=re.IGNORECASE,
                )
                applied_notes.append(f"州={','.join(states)}")
            elif not sql.lstrip().upper().startswith("WITH"):
                sql = _inject_where_in_simple_select(sql, cond)
                applied_notes.append(f"州={','.join(states)}")

    # 4. 中文商品类目筛选替换
    if hints.get("category_slot"):
        cat = _extract_cn_category(question)
        if cat:
            cat_col = "primary_category_cn" if "ads_merchant_health" in tables else "category_cn"
            if not sql.lstrip().upper().startswith("WITH"):
                sql = _inject_where_in_simple_select(sql, f"{cat_col} = '{cat}'")
                applied_notes.append(f"类目={cat}")

    # 5. Top N 限制替换
    if hints.get("limit_slot"):
        top_n = _extract_top_n(question)
        if top_n is not None:
            is_partition_rank = bool(re.search(r"\b(?:rk|cat_rk)\s*<=\s*\d+", sql))
            asks_per_group = any(k in question for k in ("每个", "各州", "各类目", "每类", "分组"))
            if is_partition_rank and asks_per_group:
                sql = re.sub(r"(\b(?:rk|cat_rk)\s*<=\s*)\d+", rf"\g<1>{top_n}", sql, count=1)
                outer_lim = min(200, max(30, top_n * 10))
                sql = re.sub(r"\bLIMIT\s+\d+\s*$", f"LIMIT {outer_lim}", sql, flags=re.IGNORECASE)
                applied_notes.append(f"分组Top {top_n}")
            elif re.search(r"\bLIMIT\s+\d+\s*$", sql, flags=re.IGNORECASE):
                sql = re.sub(r"\bLIMIT\s+\d+\s*$", f"LIMIT {top_n}", sql, flags=re.IGNORECASE)
                applied_notes.append(f"Top {top_n}")

    return sql, applied_notes


def _format_row_preview(row: dict[str, Any], max_cols: int = 5) -> str:
    """将单行结果格式化为简洁的 key=value 预览字符串。"""
    parts: list[str] = []
    for k, v in list(row.items())[:max_cols]:
        parts.append(f"{k}={v}")
    return "，".join(parts)


class Text2SQLAgent:
    """支持语义检索、安全只读校验、LLM 自纠错与离线规则降级的 Text-to-SQL Agent。"""

    def __init__(
        self,
        db_path: Path | str | None = None,
        retriever: KnowledgeRetriever | None = None,
        llm_client: UnifiedLLMClient | None = None,
        max_retries: int = 2,
        default_limit: int = 200,
        mode: str = "auto",
        conn: duckdb.DuckDBPyConnection | None = None,
    ) -> None:
        if mode not in {"auto", "llm", "semantic_offline"}:
            raise ValueError(f"不支持的运行模式：{mode!r}，仅允许 'auto' / 'llm' / 'semantic_offline'")
        self.db_path = Path(db_path) if db_path else DEFAULT_WAREHOUSE_PATH
        self.retriever = retriever or KnowledgeRetriever()
        self.llm_client = llm_client or UnifiedLLMClient()
        self.max_retries = max(0, max_retries)
        self.default_limit = default_limit
        self.mode = mode
        self._external_conn = conn

    def _resolve_mode(self, override_mode: str | None = None) -> str:
        """确定本次问询实际生效模式：'llm' 或 'semantic_offline'。"""
        selected = override_mode or self.mode
        if selected == "semantic_offline":
            return "semantic_offline"
        if selected == "llm":
            return "llm"
        return "llm" if self.llm_client.is_configured() else "semantic_offline"

    def _execute_readonly(self, sanitized_sql: str) -> tuple[list[str], list[dict[str, Any]]]:
        """以只读方式执行已通过 sql_guard 校验的 SQL 并返回标准化的 (columns, rows)。"""
        if self._external_conn is not None:
            cursor = self._external_conn.execute(sanitized_sql)
            cols = [desc[0] for desc in (cursor.description or [])]
            raw_rows = cursor.fetchall()
        else:
            if not self.db_path.exists():
                raise FileNotFoundError(
                    f"未找到本地 DuckDB 数仓文件：{self.db_path}，请先构建 warehouse.duckdb。"
                )
            con = duckdb.connect(str(self.db_path), read_only=True)
            try:
                cursor = con.execute(sanitized_sql)
                cols = [desc[0] for desc in (cursor.description or [])]
                raw_rows = cursor.fetchall()
            finally:
                con.close()

        rows: list[dict[str, Any]] = [
            {col: _normalize_value(val) for col, val in zip(cols, tup)}
            for tup in raw_rows
        ]
        return cols, rows

    @staticmethod
    def _pack_retrieval_metadata(
        ctx: RetrievalContext,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """提取可序列化的召回指标与黄金 SQL 摘要清单。"""
        metrics_meta = [
            {
                "id": item.item_id,
                "name": item.payload.get("name", ""),
                "score": item.score,
                "formula": item.payload.get("formula", ""),
                "recommended_table": item.payload.get("recommended_table", ""),
            }
            for item in ctx.metrics
        ]
        examples_meta = [
            {
                "id": item.item_id,
                "question": item.payload.get("question", ""),
                "intent": item.payload.get("intent", ""),
                "score": item.score,
                "tables": item.payload.get("tables", []),
            }
            for item in ctx.examples
        ]
        return metrics_meta, examples_meta

    @staticmethod
    def _build_summary(
        mode: str,
        explanation: str,
        rows: list[dict[str, Any]],
        slot_notes: list[str] | None = None,
    ) -> str:
        """基于真实执行结果生成零幻觉中文业务摘要。"""
        mode_label = "在线 LLM 自纠错模式" if mode == "llm" else "离线语义检索+槽位规则模式"
        parts: list[str] = [f"【{mode_label}】"]
        if explanation:
            parts.append(explanation.rstrip("。") + "。")
        if slot_notes:
            parts.append(f"已应用参数槽位：{', '.join(slot_notes)}。")

        row_count = len(rows)
        if row_count == 0:
            parts.append("查询已通过安全校验并执行成功，当前条件下返回 0 条记录。")
        else:
            parts.append(f"共返回 {row_count} 条真实数仓记录，首行结果：{_format_row_preview(rows[0])}。")
        return "".join(parts)

    def _run_llm_mode(
        self,
        question: str,
        ctx: RetrievalContext,
        metrics_meta: list[dict[str, Any]],
        examples_meta: list[dict[str, Any]],
    ) -> Text2SQLResult:
        """在线 LLM 模式：生成 SQL -> sql_guard 校验 -> DuckDB 执行 -> 最多 2 轮 Self-Correction。"""
        if not self.llm_client.is_configured():
            return Text2SQLResult(
                question=question,
                mode="llm",
                retrieved_metrics=metrics_meta,
                retrieved_examples=examples_meta,
                guard_passed=False,
                attempts=0,
                error="未配置有效 LLM API Key（ARK_API_KEY 或 DASHSCOPE_API_KEY），请改用 semantic_offline 模式或补充环境变量。",
                summary="在线 LLM 模式未就绪：未检测到有效 API Key。",
            )

        knowledge_context = self.retriever.build_prompt_context(ctx)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{knowledge_context}\n\n"
                    f"## 五、用户问题\n{question}\n\n"
                    f"请严格依据以上口径与 Schema 输出 JSON（包含 sql 与 explanation 字段）。"
                ),
            },
        ]

        last_sql = ""
        last_guard_passed = False
        last_error: str | None = None
        last_explanation = ""
        max_attempts = 1 + self.max_retries

        for attempt in range(1, max_attempts + 1):
            try:
                raw_reply = self.llm_client.chat(messages, temperature=0.0)
            except Exception as exc:
                last_error = f"LLM 接口调用失败：{exc}"
                return Text2SQLResult(
                    question=question,
                    mode="llm",
                    retrieved_metrics=metrics_meta,
                    retrieved_examples=examples_meta,
                    generated_sql=last_sql,
                    guard_passed=last_guard_passed,
                    attempts=attempt,
                    error=last_error,
                    summary=f"在线 LLM 调用异常（第 {attempt} 次尝试）：{exc}",
                )

            messages.append({"role": "assistant", "content": raw_reply})
            candidate_sql, explanation = _parse_llm_sql_response(raw_reply)
            last_sql = candidate_sql
            last_explanation = explanation

            guard: GuardResult = validate_and_sanitize_sql(
                candidate_sql,
                default_limit=self.default_limit,
            )
            last_guard_passed = guard.is_safe
            if not guard.is_safe:
                last_error = guard.reason
                if attempt < max_attempts:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"你上一次生成的 SQL 未通过只读安全守卫校验，原因：{guard.reason}。\n"
                                f"请重写为一条完全合法、只读的 DuckDB SELECT 或 WITH ... SELECT 查询，"
                                f"仍以 JSON 格式输出 {{\"sql\": \"...\", \"explanation\": \"...\"}}。"
                            ),
                        }
                    )
                    continue
                break

            last_sql = guard.sanitized_sql
            try:
                cols, rows = self._execute_readonly(guard.sanitized_sql)
                return Text2SQLResult(
                    question=question,
                    mode="llm",
                    retrieved_metrics=metrics_meta,
                    retrieved_examples=examples_meta,
                    generated_sql=guard.sanitized_sql,
                    guard_passed=True,
                    attempts=attempt,
                    error=None,
                    columns=cols,
                    rows=rows,
                    row_count=len(rows),
                    summary=self._build_summary("llm", last_explanation, rows),
                )
            except Exception as exc:
                last_error = f"DuckDB 执行报错：{exc}"
                if attempt < max_attempts:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"你上一次生成的 SQL 在 DuckDB 中执行报错：\n"
                                f"- 原 SQL：\n```sql\n{guard.sanitized_sql}\n```\n"
                                f"- 报错信息：{exc}\n\n"
                                f"请仔细核对前文提供的表名、列名和 DuckDB SQL 语法进行修正，"
                                f"并继续返回 JSON 格式 {{\"sql\": \"...\", \"explanation\": \"...\"}}。"
                            ),
                        }
                    )
                    continue
                break

        return Text2SQLResult(
            question=question,
            mode="llm",
            retrieved_metrics=metrics_meta,
            retrieved_examples=examples_meta,
            generated_sql=last_sql,
            guard_passed=last_guard_passed,
            attempts=max_attempts,
            error=last_error,
            summary=f"经过 {max_attempts} 次尝试（含 {self.max_retries} 轮自纠错）仍未成功执行：{last_error}",
        )

    def _run_offline_mode(
        self,
        question: str,
        ctx: RetrievalContext,
        metrics_meta: list[dict[str, Any]],
        examples_meta: list[dict[str, Any]],
    ) -> Text2SQLResult:
        """离线语义检索 + 轻量规则槽位替换模式（零 Key 稳定可用）。"""
        if not ctx.examples:
            return Text2SQLResult(
                question=question,
                mode="semantic_offline",
                retrieved_metrics=metrics_meta,
                retrieved_examples=examples_meta,
                guard_passed=False,
                attempts=0,
                error="知识库中未配置任何黄金 SQL 范例，无法执行离线语义查询。",
                summary="离线语义模式未召回可用 SQL 范例。",
            )

        top_example = ctx.examples[0].payload
        patched_sql, slot_notes = _apply_offline_slot_rules(question, top_example)
        base_sql = str(top_example["sql"]).strip()
        explanation = str(top_example.get("expected_notes", "")).strip()

        # 依次尝试：1) 槽位替换后的 SQL；2) 若替换导致报错则安全回退到未替换原模板 SQL
        candidates: list[tuple[str, list[str]]] = [(patched_sql, slot_notes)]
        if patched_sql != base_sql:
            candidates.append((base_sql, []))

        last_sql = patched_sql
        last_guard_passed = False
        last_error: str | None = None

        for attempt, (cand_sql, active_slots) in enumerate(candidates, start=1):
            guard = validate_and_sanitize_sql(cand_sql, default_limit=self.default_limit)
            last_guard_passed = guard.is_safe
            if not guard.is_safe:
                last_sql = cand_sql
                last_error = guard.reason
                continue

            last_sql = guard.sanitized_sql
            try:
                cols, rows = self._execute_readonly(guard.sanitized_sql)
                return Text2SQLResult(
                    question=question,
                    mode="semantic_offline",
                    retrieved_metrics=metrics_meta,
                    retrieved_examples=examples_meta,
                    generated_sql=guard.sanitized_sql,
                    guard_passed=True,
                    attempts=attempt,
                    error=None,
                    columns=cols,
                    rows=rows,
                    row_count=len(rows),
                    summary=self._build_summary(
                        "semantic_offline",
                        explanation,
                        rows,
                        slot_notes=active_slots,
                    ),
                )
            except Exception as exc:
                last_error = f"DuckDB 执行报错：{exc}"

        return Text2SQLResult(
            question=question,
            mode="semantic_offline",
            retrieved_metrics=metrics_meta,
            retrieved_examples=examples_meta,
            generated_sql=last_sql,
            guard_passed=last_guard_passed,
            attempts=len(candidates),
            error=last_error,
            summary=f"离线语义模式执行失败：{last_error}",
        )

    def ask(self, question: str, mode: str | None = None) -> Text2SQLResult:
        """接收中文自然语言业务问题，执行检索、生成、安全校验与只读查数。"""
        clean_q = (question or "").strip()
        if not clean_q:
            return Text2SQLResult(
                question="",
                mode=self._resolve_mode(mode),
                guard_passed=False,
                attempts=0,
                error="提问内容不能为空。",
                summary="请输入有效的电商经营或商家分析问题。",
            )

        ctx = self.retriever.retrieve(clean_q)
        metrics_meta, examples_meta = self._pack_retrieval_metadata(ctx)
        active_mode = self._resolve_mode(mode)

        if active_mode == "llm":
            return self._run_llm_mode(clean_q, ctx, metrics_meta, examples_meta)
        return self._run_offline_mode(clean_q, ctx, metrics_meta, examples_meta)
