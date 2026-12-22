"""严苛只读白名单 SQL 安全守卫（sql_guard）。

核心防护能力：
1. 词法级剥离单行/块注释（将注释替换为空格防拆词绕过），并拦截未闭合引号或未闭合块注释。
2. 白名单校验：仅放行 SELECT 或 WITH ... SELECT 查询。
3. 拦截全部写操作与 DuckDB 高危命令（DROP/DELETE/UPDATE/INSERT/ALTER/TRUNCATE/CREATE/REPLACE/COPY/ATTACH/DETACH/PRAGMA/EXPORT/CALL 等）。
4. 拦截 DuckDB 文件系统与环境变量探测表函数（read_csv/read_text/glob/getenv 等）。
5. 拦截多语句分号注入（准确豁免字符串字面量内的合法分号）。
6. 自动为最外层未带 LIMIT 的查询注入 LIMIT 200（可配置上限钳制）。
"""

from __future__ import annotations

from dataclasses import dataclass
import re

# 严禁出现的写操作、DDL/DCL 及 DuckDB 系统/导出危险关键字
FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "TRUNCATE",
    "CREATE",
    "REPLACE",
    "COPY",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "EXPORT",
    "CALL",
    "MERGE",
    "GRANT",
    "REVOKE",
    "SET",
    "RESET",
    "LOAD",
    "INSTALL",
    "IMPORT",
    "EXECUTE",
    "PREPARE",
    "VACUUM",
    "CHECKPOINT",
    "EXPLAIN",
)

FORBIDDEN_KEYWORD_RE = re.compile(
    r"\b(" + "|".join(FORBIDDEN_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

# 禁止在 Text-to-SQL 中直接读取宿主机本地文件或环境变量的 DuckDB 危险函数
FORBIDDEN_FUNCTIONS_RE = re.compile(
    r"\b("
    r"read_csv|read_csv_auto|read_parquet|read_json|read_json_auto|"
    r"read_ndjson|read_ndjson_auto|read_text|read_blob|write_csv|"
    r"glob|duckdb_secrets|getenv|current_setting|pg_read_file|http_get"
    r")\s*\(",
    re.IGNORECASE,
)

_MARKDOWN_FENCE_RE = re.compile(
    r"^\s*```(?:sql|duckdb)?\s*\n?(.*?)\n?\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)
_FIRST_TOKEN_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)")
_LIMIT_VALUE_RE = re.compile(r"\bLIMIT\s+(ALL|\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class GuardResult:
    """SQL 安全守卫校验结果。"""

    is_safe: bool
    sanitized_sql: str
    reason: str


def _strip_markdown_fences(sql: str) -> str:
    """去除 LLM 可能附带的 Markdown 代码块围栏。"""
    text = sql.strip()
    match = _MARKDOWN_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _lex_sql(sql: str) -> tuple[str, str, str | None]:
    """状态机词法扫描：剥离注释防绕过，并生成去字符串字面量后的骨架 SQL。

    返回:
        (no_comments_sql, skeleton_sql, lex_error)
        - no_comments_sql: 剥离所有 `--` 和 `/* ... */` 注释后的可执行 SQL（注释替换为空格防关键字拼接绕过）
        - skeleton_sql: 在 no_comments_sql 基础上把单引号字符串内容置空为 `''`，用于安全关键字/分号检测
        - lex_error: 若存在未闭合注释或未闭合引号，返回错误原因，否则为 None
    """
    n = len(sql)
    i = 0
    no_comments: list[str] = []
    skeleton: list[str] = []

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        # 1. 单行注释 -- ...
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            no_comments.append(" ")
            skeleton.append(" ")
            continue

        # 2. 块注释 /* ... */（兼容嵌套块注释，未闭合直接拦截）
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if sql[i] == "/" and i + 1 < n and sql[i + 1] == "*":
                    depth += 1
                    i += 2
                elif sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            if depth != 0:
                return "", "", "安全拦截：检测到未闭合的块注释 /* ... */，疑似注释注入绕过"
            # 替换为空格，确保 DR/**/OP 变成 DR OP 而非 DROP，也防止 SE/*x*/LECT 拼接执行
            no_comments.append(" ")
            skeleton.append(" ")
            continue

        # 3. 孤立的块注释结束符 */
        if ch == "*" and nxt == "/":
            return "", "", "安全拦截：检测到异常的孤立块注释结束符 */"

        # 4. 单引号字符串字面量 '...'（处理 '' 转义）
        if ch == "'":
            start = i
            i += 1
            closed = False
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return "", "", "安全拦截：检测到未闭合的单引号字符串字面量"
            no_comments.append(sql[start:i])
            skeleton.append("''")
            continue

        # 5. 双引号标识符 "..."（处理 "" 转义）
        if ch == '"':
            start = i
            i += 1
            closed = False
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return "", "", "安全拦截：检测到未闭合的双引号标识符"
            ident = sql[start:i]
            no_comments.append(ident)
            skeleton.append(ident)
            continue

        no_comments.append(ch)
        skeleton.append(ch)
        i += 1

    return "".join(no_comments), "".join(skeleton), None


def _extract_top_level_segments(skeleton_sql: str) -> list[tuple[int, int, str]]:
    """提取括号深度为 0 的最外层 SQL 文本片段及其起止索引。"""
    segments: list[tuple[int, int, str]] = []
    depth = 0
    seg_start: int | None = 0
    for idx, ch in enumerate(skeleton_sql):
        if ch == "(":
            if depth == 0 and seg_start is not None:
                segments.append((seg_start, idx, skeleton_sql[seg_start:idx]))
                seg_start = None
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            if depth == 0:
                seg_start = idx + 1
    if depth == 0 and seg_start is not None and seg_start <= len(skeleton_sql):
        segments.append((seg_start, len(skeleton_sql), skeleton_sql[seg_start:]))
    return segments


def _ensure_outer_limit(no_comments_sql: str, default_limit: int, max_limit: int) -> tuple[str, bool]:
    """确保最外层查询带有合理的 LIMIT（若缺失则注入 LIMIT default_limit，若超限则钳制）。

    返回:
        (final_sql, limit_injected_or_clamped)
    """
    # 在 no_comments_sql 上跟踪括号深度与引号，定位最外层是否已有 LIMIT
    n = len(no_comments_sql)
    i = 0
    depth = 0
    top_level_chars: list[str] = []
    top_level_map: list[int] = []

    while i < n:
        ch = no_comments_sql[i]
        if ch == "'":
            i += 1
            while i < n:
                if no_comments_sql[i] == "'":
                    if i + 1 < n and no_comments_sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            if depth == 0:
                top_level_chars.append(" ")
                top_level_map.append(i - 1)
            continue
        if ch == '"':
            i += 1
            while i < n:
                if no_comments_sql[i] == '"':
                    if i + 1 < n and no_comments_sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            if depth == 0:
                top_level_chars.append(" ")
                top_level_map.append(i - 1)
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            top_level_chars.append(ch)
            top_level_map.append(i)
        i += 1

    top_text = "".join(top_level_chars)
    matches = list(_LIMIT_VALUE_RE.finditer(top_text))
    if not matches:
        return f"{no_comments_sql.rstrip()}\nLIMIT {default_limit}", True

    # 检查最后一个最外层 LIMIT 数值是否合规（禁止 LIMIT ALL 或超过 max_limit）
    last_match = matches[-1]
    raw_val = last_match.group(1).upper()
    span_start_in_sql = top_level_map[last_match.start()]
    span_end_in_sql = top_level_map[last_match.end() - 1] + 1

    if raw_val == "ALL":
        patched = (
            no_comments_sql[:span_start_in_sql]
            + f"LIMIT {default_limit}"
            + no_comments_sql[span_end_in_sql:]
        )
        return patched, True

    limit_num = int(raw_val)
    if limit_num > max_limit:
        patched = (
            no_comments_sql[:span_start_in_sql]
            + f"LIMIT {max_limit}"
            + no_comments_sql[span_end_in_sql:]
        )
        return patched, True

    return no_comments_sql, False


def validate_and_sanitize_sql(
    sql: str,
    default_limit: int = 200,
    max_limit: int = 1000,
) -> GuardResult:
    """对输入 SQL 执行严苛只读白名单校验，并在通过后自动补齐外层 LIMIT。"""
    if not sql or not sql.strip():
        return GuardResult(is_safe=False, sanitized_sql="", reason="安全拦截：SQL 语句为空")

    cleaned_raw = _strip_markdown_fences(sql)
    no_comments_sql, skeleton_sql, lex_error = _lex_sql(cleaned_raw)
    if lex_error is not None:
        return GuardResult(is_safe=False, sanitized_sql="", reason=lex_error)

    no_comments_sql = no_comments_sql.strip()
    skeleton_sql = skeleton_sql.strip()
    if not no_comments_sql or not skeleton_sql:
        return GuardResult(is_safe=False, sanitized_sql="", reason="安全拦截：剥离注释后无有效 SQL 语句")

    # 1. 多语句分号注入拦截：仅允许末尾至多 1 个可选分号，其余任何分号全部拦截
    if skeleton_sql.endswith(";"):
        skeleton_body = skeleton_sql[:-1].rstrip()
        no_comments_body = no_comments_sql[:-1].rstrip()
    else:
        skeleton_body = skeleton_sql
        no_comments_body = no_comments_sql

    if ";" in skeleton_body:
        return GuardResult(
            is_safe=False,
            sanitized_sql="",
            reason="安全拦截：检测到多语句分号注入（仅允许单条只读查询）",
        )

    # 2. 括号平衡校验
    paren_balance = 0
    for ch in skeleton_body:
        if ch == "(":
            paren_balance += 1
        elif ch == ")":
            paren_balance -= 1
            if paren_balance < 0:
                return GuardResult(is_safe=False, sanitized_sql="", reason="安全拦截：SQL 括号不匹配")
    if paren_balance != 0:
        return GuardResult(is_safe=False, sanitized_sql="", reason="安全拦截：SQL 存在未闭合括号")

    # 3. 严苛白名单首词校验：仅允许 SELECT 或 WITH
    first_match = _FIRST_TOKEN_RE.match(skeleton_body)
    if not first_match:
        return GuardResult(is_safe=False, sanitized_sql="", reason="安全拦截：无法识别合法 SQL 起始关键字")

    first_token = first_match.group(1).upper()
    if first_token not in {"SELECT", "WITH"}:
        return GuardResult(
            is_safe=False,
            sanitized_sql="",
            reason=f"安全拦截：白名单仅允许 SELECT / WITH 只读查询，已拒绝起始关键字 {first_token}",
        )

    # 4. 危险关键字黑名单校验（拦截一切写操作、DDL/DCL 及 DuckDB 系统命令）
    kw_match = FORBIDDEN_KEYWORD_RE.search(skeleton_body)
    if kw_match:
        bad_kw = kw_match.group(1).upper()
        return GuardResult(
            is_safe=False,
            sanitized_sql="",
            reason=f"安全拦截：检测到禁止使用的危险关键字 {bad_kw}",
        )

    # 5. 危险文件读取/环境探测函数拦截
    fn_match = FORBIDDEN_FUNCTIONS_RE.search(skeleton_body)
    if fn_match:
        bad_fn = fn_match.group(1)
        return GuardResult(
            is_safe=False,
            sanitized_sql="",
            reason=f"安全拦截：禁止调用本地文件或敏感系统函数 {bad_fn}()",
        )

    # 6. 若为 WITH CTE，校验最外层主语句确实为 SELECT
    if first_token == "WITH":
        top_text = " ".join(seg for _, _, seg in _extract_top_level_segments(skeleton_body))
        if not re.search(r"\bSELECT\b", top_text, re.IGNORECASE):
            return GuardResult(
                is_safe=False,
                sanitized_sql="",
                reason="安全拦截：WITH 语句缺少最外层 SELECT 主查询",
            )

    # 7. 自动注入或钳制最外层 LIMIT
    sanitized, adjusted = _ensure_outer_limit(
        no_comments_body,
        default_limit=default_limit,
        max_limit=max_limit,
    )
    reason = (
        f"通过只读白名单校验（已自动规范最外层 LIMIT <= {max_limit} / 默认 {default_limit}）"
        if adjusted
        else "通过只读白名单校验"
    )
    return GuardResult(is_safe=True, sanitized_sql=sanitized, reason=reason)
