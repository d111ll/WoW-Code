from __future__ import annotations

import email.utils
import math
import random
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

MAX_STREAM_RETRIES = 3
DEFAULT_RETRY_BACKOFF_S: tuple[float, ...] = (1.0, 2.0, 4.0)
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504, 529})
MAX_RETRY_AFTER_S = 60.0


# 校验 LLM 接口 base_url 协议必须为 http/https 且包含有效主机，返回规范化 URL
def validate_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid LLM base_url: {base_url!r}")
    return cleaned


# 从 HTTP 响应头解析 Retry-After 秒数，拒绝 nan/inf，支持数字秒和 HTTP-date，并限制安全上限
def parse_retry_after(headers: Any) -> float | None:
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            dt = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        seconds = (dt - datetime.now(UTC)).total_seconds()
    if not math.isfinite(seconds):
        return None
    if seconds < 0:
        return 0.0
    return min(seconds, MAX_RETRY_AFTER_S)


# 根据重试轮次与有限 Retry-After 计算退避等待时间（带轻量抖动防止雪崩重试）
def compute_retry_delay(
    attempt: int,
    *,
    retry_after: float | None = None,
    backoff: tuple[float, ...] = DEFAULT_RETRY_BACKOFF_S,
    jitter_ratio: float = 0.1,
) -> float:
    if retry_after is not None and math.isfinite(retry_after):
        return min(max(retry_after, 0.0), MAX_RETRY_AFTER_S)
    if not backoff:
        return 0.0
    idx = min(max(attempt - 1, 0), len(backoff) - 1)
    base = backoff[idx]
    if base <= 0:
        return 0.0
    if jitter_ratio <= 0:
        return base
    return base * (1.0 + random.uniform(0.0, jitter_ratio))
