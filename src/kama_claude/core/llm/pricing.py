from __future__ import annotations

from dataclasses import dataclass

DEFAULT_CONTEXT_WINDOW = 200_000


@dataclass(frozen=True)
class ModelPricing:
    input_per_m: float
    output_per_m: float
    cache_read_per_m: float
    cache_create_per_m: float
    context_window: int = DEFAULT_CONTEXT_WINDOW


# 按前缀匹配（越具体放越前），覆盖常见 Anthropic / OpenAI / DeepSeek / Qwen / Gemini 模型
_MODEL_PRICING_PREFIXES: tuple[tuple[str, ModelPricing], ...] = (
    # Anthropic Claude
    ("claude-opus-4", ModelPricing(15.0, 75.0, 1.50, 18.75, 200_000)),
    ("claude-sonnet-4", ModelPricing(3.0, 15.0, 0.30, 3.75, 200_000)),
    ("claude-haiku-4", ModelPricing(0.80, 4.0, 0.08, 1.00, 200_000)),
    ("claude-3-5-sonnet", ModelPricing(3.0, 15.0, 0.30, 3.75, 200_000)),
    ("claude-3-5-haiku", ModelPricing(0.80, 4.0, 0.08, 1.00, 200_000)),
    # OpenAI
    ("gpt-5-mini", ModelPricing(0.25, 2.0, 0.025, 0.25, 200_000)),
    ("gpt-5", ModelPricing(1.25, 10.0, 0.125, 1.25, 200_000)),
    ("gpt-4.1-mini", ModelPricing(0.40, 1.60, 0.10, 0.40, 1_000_000)),
    ("gpt-4.1-nano", ModelPricing(0.10, 0.40, 0.025, 0.10, 1_000_000)),
    ("gpt-4.1", ModelPricing(2.0, 8.0, 0.50, 2.0, 1_000_000)),
    ("gpt-4o-mini", ModelPricing(0.15, 0.60, 0.075, 0.15, 128_000)),
    ("gpt-4o", ModelPricing(2.50, 10.0, 1.25, 2.50, 128_000)),
    ("o4-mini", ModelPricing(1.10, 4.40, 0.275, 1.10, 200_000)),
    ("o3-mini", ModelPricing(1.10, 4.40, 0.55, 1.10, 200_000)),
    ("o3", ModelPricing(2.0, 8.0, 0.50, 2.0, 200_000)),
    # DeepSeek
    ("deepseek-reasoner", ModelPricing(0.55, 2.19, 0.14, 0.55, 128_000)),
    ("deepseek-chat", ModelPricing(0.27, 1.10, 0.07, 0.27, 128_000)),
    # Qwen
    ("qwen3-coder", ModelPricing(0.40, 1.60, 0.10, 0.40, 256_000)),
    ("qwen-plus", ModelPricing(0.40, 1.20, 0.10, 0.40, 128_000)),
    ("qwen-turbo", ModelPricing(0.05, 0.20, 0.01, 0.05, 128_000)),
    # Gemini
    ("gemini-2.5-pro", ModelPricing(1.25, 10.0, 0.31, 1.25, 1_000_000)),
    ("gemini-2.5-flash", ModelPricing(0.15, 0.60, 0.0375, 0.15, 1_000_000)),
)


# 规范化模型名称，剥离 OpenRouter 等网关的 vendor/ 前缀
def _normalize_model(model: str) -> str:
    lowered = model.strip().lower()
    if "/" in lowered:
        lowered = lowered.rsplit("/", 1)[-1]
    return lowered


# 查找指定模型的定价与上下文窗口元数据；本地/未知模型返回 None
def get_model_pricing(model: str) -> ModelPricing | None:
    normalized = _normalize_model(model)
    for prefix, pricing in _MODEL_PRICING_PREFIXES:
        if normalized.startswith(prefix):
            return pricing
    return None


# 返回指定模型的上下文窗口 token 上限，未知模型回退 200_000
def context_window(model: str) -> int:
    pricing = get_model_pricing(model)
    return pricing.context_window if pricing is not None else DEFAULT_CONTEXT_WINDOW


# 根据输入、输出与缓存 token 估算单次 LLM 调用费用（美元）；未知/本地模型返回 0.0
def estimate_cost_usd(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_input_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
) -> float:
    pricing = get_model_pricing(model)
    if pricing is None:
        return 0.0
    cost = (
        max(0, input_tokens) * pricing.input_per_m
        + max(0, output_tokens) * pricing.output_per_m
        + max(0, cache_read_input_tokens) * pricing.cache_read_per_m
        + max(0, cache_creation_input_tokens) * pricing.cache_create_per_m
    ) / 1_000_000.0
    return round(cost, 8)


# 为指定主模型推导默认轻量快模型，供 rule_based/cost_budget 降级与 fast 别名使用
def default_fast_model(primary_model: str) -> str:
    normalized = _normalize_model(primary_model)
    if normalized.startswith("claude-"):
        return "claude-haiku-4-5-20251001"
    if normalized.startswith("gpt-5"):
        return "gpt-5-mini"
    if normalized.startswith("gpt-4.1"):
        return "gpt-4.1-mini"
    if normalized.startswith("gpt-4o"):
        return "gpt-4o-mini"
    if normalized.startswith("deepseek-reasoner"):
        return "deepseek-chat"
    if normalized.startswith("gemini-2.5-pro"):
        return "gemini-2.5-flash"
    return primary_model
