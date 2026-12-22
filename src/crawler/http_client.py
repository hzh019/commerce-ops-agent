"""弹性 HTTP 采集客户端：封装 UA 轮换、速率限制、代理池抽象、指数退避重试与异常分类。

对应目标岗位核心考点（太平洋爬虫 / 数据研发）：
- 反爬基础策略：随机 User-Agent 池、请求频率控制（最小间隔 + 随机抖动）、代理池接口抽象
- 稳定性工程：区分可重试状态码（429/5xx/超时）与不可重试状态码（404），执行指数退避重试
- 渲染引擎分层：默认轻量 HTTP 客户端提速，动态 JS 页面可扩展切换 Playwright 后端
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import random
import time
from typing import Protocol

import httpx

DEFAULT_USER_AGENTS: tuple[str, ...] = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:132.0) Gecko/20100101 Firefox/132.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edg/131.0.0.0 Safari/537.36",
)

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


@dataclass
class FetchMetrics:
    """采集请求级可观测指标（用于监控报告与异常排查）。"""

    total_requests: int = 0
    success_requests: int = 0
    retry_count: int = 0
    failed_requests: int = 0
    total_latency_ms: float = 0.0
    errors: list[str] = field(default_factory=list)


class ProxyPool:
    """轻量代理池抽象：支持从环境变量 CRAWLER_PROXIES（逗号分隔）加载，未配置时直连。"""

    def __init__(self, proxies: list[str] | None = None) -> None:
        if proxies is None:
            raw = os.getenv("CRAWLER_PROXIES", "").strip()
            proxies = [p.strip() for p in raw.split(",") if p.strip()]
        self._proxies: list[str] = proxies
        self._failed: set[str] = set()

    def pick(self) -> str | None:
        healthy = [p for p in self._proxies if p not in self._failed]
        return random.choice(healthy) if healthy else None

    def mark_failed(self, proxy: str | None) -> None:
        if proxy:
            self._failed.add(proxy)


class FetcherBackend(Protocol):
    """抓取后端协议：方便在静态 HTTP 与 Playwright 动态渲染间无痛切换。"""

    def get_text(self, url: str) -> str: ...


class ResilientHttpClient:
    """带反爬节流与指数退避重试的同步 HTTP 客户端。"""

    def __init__(
        self,
        min_interval_sec: float = 0.25,
        jitter_sec: float = 0.15,
        timeout_sec: float = 20.0,
        max_retries: int = 3,
        proxy_pool: ProxyPool | None = None,
    ) -> None:
        self.min_interval_sec = min_interval_sec
        self.jitter_sec = jitter_sec
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.proxy_pool = proxy_pool or ProxyPool()
        self.metrics = FetchMetrics()
        self._last_request_ts: float = 0.0
        # 按代理维度复用 httpx.Client 连接池，避免每次请求重复 TCP/TLS 握手
        self._sessions: dict[str | None, httpx.Client] = {}

    def _get_session(self, proxy: str | None) -> httpx.Client:
        if proxy not in self._sessions:
            self._sessions[proxy] = httpx.Client(
                timeout=self.timeout_sec,
                follow_redirects=True,
                proxy=proxy,
                limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
            )
        return self._sessions[proxy]

    def close(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()

    def _throttle(self) -> None:
        """频率控制：确保相邻请求不低于最小间隔，并叠加随机抖动避免机械特征。"""
        now = time.monotonic()
        elapsed = now - self._last_request_ts
        target_gap = self.min_interval_sec + random.uniform(0.0, self.jitter_sec)
        if self._last_request_ts > 0 and elapsed < target_gap:
            time.sleep(target_gap - elapsed)
        self._last_request_ts = time.monotonic()

    def _build_headers(self) -> dict[str, str]:
        return {
            "User-Agent": random.choice(DEFAULT_USER_AGENTS),
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Connection": "keep-alive",
        }

    def request(self, url: str) -> httpx.Response:
        """发起 GET 请求，对限流/临时故障执行指数退避重试。"""
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            proxy = self.proxy_pool.pick()
            self.metrics.total_requests += 1
            start = time.perf_counter()

            try:
                client = self._get_session(proxy)
                resp = client.get(url, headers=self._build_headers())

                latency_ms = (time.perf_counter() - start) * 1000
                self.metrics.total_latency_ms += latency_ms

                if resp.status_code == 200:
                    self.metrics.success_requests += 1
                    return resp

                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    self.metrics.retry_count += 1
                    backoff = (1.5 ** (attempt - 1)) + random.uniform(0.1, 0.4)
                    self.metrics.errors.append(
                        f"[{resp.status_code}] {url} -> 第 {attempt} 次重试（退避 {backoff:.2f}s）"
                    )
                    time.sleep(backoff)
                    continue

                # 不可重试错误（如 404/403）或重试耗尽
                self.metrics.failed_requests += 1
                msg = f"HTTP {resp.status_code} 抓取失败：{url}"
                self.metrics.errors.append(msg)
                resp.raise_for_status()

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                self.proxy_pool.mark_failed(proxy)
                if attempt < self.max_retries:
                    self.metrics.retry_count += 1
                    backoff = (1.5 ** (attempt - 1)) + random.uniform(0.1, 0.4)
                    self.metrics.errors.append(
                        f"[{type(exc).__name__}] {url} -> 第 {attempt} 次重试"
                    )
                    time.sleep(backoff)
                    continue
                self.metrics.failed_requests += 1
                self.metrics.errors.append(f"网络异常耗尽重试：{url} ({exc})")
                raise

        raise RuntimeError(f"请求失败且超过最大重试次数：{url} ({last_exc})")

    def get_text(self, url: str) -> str:
        return self.request(url).text

    def get_json(self, url: str) -> dict:
        return self.request(url).json()


class PlaywrightFetcher:
    """JS 动态渲染抓取后端（按需启用，展示静/动分层采集架构）。

    使用前提：`uv add playwright && uv run playwright install chromium`
    """

    def __init__(self, timeout_ms: int = 20_000) -> None:
        self.timeout_ms = timeout_ms

    def get_text(self, url: str) -> str:
        try:
            from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "未安装 playwright；静态页面请使用 ResilientHttpClient，动态页面请先安装 playwright。"
            ) from exc

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(user_agent=random.choice(DEFAULT_USER_AGENTS))
            page = context.new_page()
            page.goto(url, wait_until="networkidle", timeout=self.timeout_ms)
            html = page.content()
            browser.close()
            return html
