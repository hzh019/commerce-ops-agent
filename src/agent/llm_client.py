"""LLM 统一适配层（基于 OpenAI 兼容协议，支持火山方舟 ARK 与阿里百炼 DashScope）。

安全规范：
- 所有 API Key 仅通过环境变量或 `.env` 读取，严禁硬编码密钥。
- 提供 `is_configured()` 供 Text-to-SQL 自动判断是否启用在线 LLM 模式或降级到离线语义模式。
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 常见占位符集合，避免把示例配置误判为真实可用 Key
_PLACEHOLDER_KEYS: frozenset[str] = frozenset(
    {
        "",
        "your_api_key",
        "your-api-key",
        "changeme",
        "replace_me",
        "sk-xxx",
        "none",
        "null",
    }
)


@dataclass(frozen=True)
class LLMConfig:
    """单个 LLM 提供商的运行时配置。"""

    provider: str
    api_key: str
    base_url: str
    model: str
    timeout_sec: float = 45.0


def _is_valid_key(raw_key: str | None) -> bool:
    """判断 API Key 字符串是否为非空且非占位符。"""
    if not raw_key:
        return False
    cleaned = raw_key.strip()
    return cleaned.lower() not in _PLACEHOLDER_KEYS and len(cleaned) >= 6


def resolve_llm_config(
    provider: str | None = None,
    env_file: Path | str | None = None,
    load_env: bool = True,
) -> LLMConfig | None:
    """按环境变量优先级解析火山方舟（ARK）或阿里百炼（DashScope）配置。

    若主选 provider 未配置 Key，自动回退检查另一个 provider；均未配置则返回 None。
    """
    if load_env:
        target_env = Path(env_file) if env_file else PROJECT_ROOT / ".env"
        if target_env.exists():
            # override=False 保证单元测试 monkeypatch 或进程注入的环境变量优先
            load_dotenv(dotenv_path=target_env, override=False)

    preferred = (provider or os.getenv("LLM_PROVIDER") or "ark").strip().lower()
    order = ["ark", "dashscope"] if preferred != "dashscope" else ["dashscope", "ark"]

    for cand in order:
        if cand == "ark":
            key = os.getenv("ARK_API_KEY", "").strip()
            if _is_valid_key(key):
                return LLMConfig(
                    provider="ark",
                    api_key=key,
                    base_url=os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").strip(),
                    model=os.getenv("ARK_MODEL", "deepseek-v3-250324").strip(),
                )
        elif cand == "dashscope":
            key = os.getenv("DASHSCOPE_API_KEY", "").strip()
            if _is_valid_key(key):
                return LLMConfig(
                    provider="dashscope",
                    api_key=key,
                    base_url=os.getenv(
                        "DASHSCOPE_BASE_URL",
                        "https://dashscope.aliyuncs.com/compatible-mode/v1",
                    ).strip(),
                    model=os.getenv("DASHSCOPE_MODEL", "qwen-plus").strip(),
                )

    return None


class UnifiedLLMClient:
    """面向火山方舟与阿里百炼的统一 OpenAI SDK 客户端封装。"""

    def __init__(
        self,
        config: LLMConfig | None = None,
        provider: str | None = None,
        load_env: bool = True,
    ) -> None:
        self._config: LLMConfig | None = (
            config if config is not None else resolve_llm_config(provider=provider, load_env=load_env)
        )
        self._client: OpenAI | None = None

    def is_configured(self) -> bool:
        """是否已配置有效的 LLM API Key。"""
        return self._config is not None and _is_valid_key(self._config.api_key)

    @property
    def provider_name(self) -> str:
        """当前生效的模型提供商标识（未配置时返回 'none'）。"""
        return self._config.provider if self._config else "none"

    @property
    def model_name(self) -> str:
        """当前生效的模型名称（未配置时返回 'none'）。"""
        return self._config.model if self._config else "none"

    def _get_client(self) -> OpenAI:
        if not self.is_configured() or self._config is None:
            raise RuntimeError("未检测到有效的 ARK_API_KEY 或 DASHSCOPE_API_KEY，无法发起在线 LLM 调用。")
        if self._client is None:
            self._client = OpenAI(
                api_key=self._config.api_key,
                base_url=self._config.base_url,
                timeout=self._config.timeout_sec,
            )
        return self._client

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1200,
        **extra_kwargs: Any,
    ) -> str:
        """发送多轮对话请求并返回 assistant 文本响应。"""
        client = self._get_client()
        assert self._config is not None
        resp = client.chat.completions.create(
            model=self._config.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            **extra_kwargs,
        )
        content = resp.choices[0].message.content if resp.choices else ""
        return (content or "").strip()
