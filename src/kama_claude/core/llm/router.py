from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from kama_claude.core.bus.events import LlmModelSelectedEvent
from kama_claude.core.config import LlmConfig
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.base import LLMProvider
from kama_claude.core.llm.openai_provider import OpenAICompatibleProvider
from kama_claude.core.llm.pricing import default_fast_model
from kama_claude.core.llm.provider import AnthropicProvider
from kama_claude.core.llm.types import LlmResponse

_OPENAI_MODEL_PREFIXES = (
    "gpt-",
    "o1",
    "o3",
    "o4",
    "deepseek",
    "qwen",
    "glm-",
    "llama",
    "mistral",
    "mixtral",
    "gemini-",
    "openai/",
    "openrouter/",
    "moonshot",
    "kimi",
)

_READ_ONLY_TOOL_NAMES = frozenset(
    {
        "read_file",
        "list_dir",
        "grep_search",
        "glob_files",
        "task_list",
        "task_get",
        "agent_result",
    }
)


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


class BudgetExceededError(RuntimeError):
    # 当 cost_budget 路由模式下累计费用达到上限时抛出
    pass


@dataclass
class CostTracker:
    total_cost_usd: float = 0.0
    cost_by_run: dict[str, float] = field(default_factory=dict)

    # 累加指定 run 的费用支出并更新总额
    def record(self, run_id: str, cost_usd: float) -> None:
        if cost_usd <= 0:
            return
        self.total_cost_usd = round(self.total_cost_usd + cost_usd, 8)
        prev = self.cost_by_run.get(run_id, 0.0)
        self.cost_by_run[run_id] = round(prev + cost_usd, 8)


# 根据配置与模型名前缀自动判定应使用 anthropic 还是 openai 兼容后端
def resolve_provider_kind(config: LlmConfig, model: str) -> str:
    kind = config.provider.strip().lower()
    if kind in ("anthropic", "openai"):
        return kind
    lowered = model.strip().lower()
    if lowered.startswith(_OPENAI_MODEL_PREFIXES):
        return "openai"
    if config.base_url and "anthropic" not in config.base_url.lower():
        return "openai"
    return "anthropic"


# 解析逻辑模型别名（default / fast）或直接返回具体模型名
def resolve_model_name(config: LlmConfig, model_override: str | None) -> str:
    if not model_override:
        return config.default_model
    alias = model_override.strip()
    lowered = alias.lower()
    if lowered == "default":
        return config.default_model
    if lowered == "fast":
        return config.fast_model or default_fast_model(config.default_model)
    return alias


# 粗略统计消息列表的字符总量，供 rule_based 路由评估请求复杂度
def _messages_char_count(messages: list[dict[str, object]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    total += len(str(block.get("text") or block.get("content") or ""))
                else:
                    total += len(str(block))
    return total


# 构建单个具体模型对应的底层 LLMProvider（Anthropic 或 OpenAI 兼容）
def build_single_provider(
    config: LlmConfig,
    model: str,
    *,
    strategy: str = "static",
    emit_model_selected: bool = True,
) -> LLMProvider:
    kind = resolve_provider_kind(config, model)
    base_url = config.base_url or None
    if kind == "openai":
        return OpenAICompatibleProvider(
            model=model,
            base_url=base_url,
            strategy=strategy,
            emit_model_selected=emit_model_selected,
        )
    return AnthropicProvider(
        model=model,
        base_url=base_url,
        strategy=strategy,
        emit_model_selected=emit_model_selected,
    )


class ModelRouter:
    # 初始化多策略模型路由器，支持 static / rule_based / cost_budget 与共享费用追踪
    def __init__(
        self,
        *,
        strategy: str,
        primary_model: str,
        fast_model: str,
        provider_builder: Callable[[str], LLMProvider],
        max_cost_usd: float = 0.0,
        budget_downgrade_ratio: float = 0.70,
        cost_tracker: CostTracker | None = None,
        pinned_model: str | None = None,
    ) -> None:
        self._strategy = strategy
        self._primary_model = primary_model
        self._fast_model = fast_model or primary_model
        self._provider_builder = provider_builder
        self._max_cost_usd = max_cost_usd
        self._budget_downgrade_ratio = budget_downgrade_ratio
        self._tracker = cost_tracker if cost_tracker is not None else CostTracker()
        self._pinned_model = pinned_model
        self._providers: dict[str, LLMProvider] = {}

    # 返回当前累计费用（美元）
    @property
    def total_cost_usd(self) -> float:
        return self._tracker.total_cost_usd

    # 返回内部费用追踪器，便于子代理共享同一预算池
    @property
    def cost_tracker(self) -> CostTracker:
        return self._tracker

    # 创建绑定固定模型但共享成本预算池的子路由器（支持 default/fast 别名解析）
    def for_model(self, model: str) -> ModelRouter:
        cleaned = model.strip()
        lowered = cleaned.lower()
        if lowered == "default":
            resolved = self._primary_model
        elif lowered == "fast":
            resolved = self._fast_model
        else:
            resolved = cleaned or self._primary_model
        return ModelRouter(
            strategy="profile",
            primary_model=resolved,
            fast_model=resolved,
            provider_builder=self._provider_builder,
            max_cost_usd=self._max_cost_usd,
            budget_downgrade_ratio=self._budget_downgrade_ratio,
            cost_tracker=self._tracker,
            pinned_model=resolved,
        )

    # 按路由策略选定本次调用的模型；超出预算时抛出 BudgetExceededError
    def select_model(
        self,
        messages: list[dict[str, object]],
        tool_schemas: list[dict[str, object]],
        *,
        step: int = 0,
        system: str | None = None,
    ) -> str:
        if self._max_cost_usd > 0 and self._tracker.total_cost_usd >= self._max_cost_usd:
            raise BudgetExceededError(
                f"LLM cost budget exceeded: "
                f"${self._tracker.total_cost_usd:.4f} >= ${self._max_cost_usd:.4f}"
            )
        if self._pinned_model:
            return self._pinned_model
        if self._strategy == "static":
            return self._primary_model
        if self._strategy == "cost_budget":
            if (
                self._max_cost_usd > 0
                and self._tracker.total_cost_usd
                >= self._max_cost_usd * self._budget_downgrade_ratio
            ):
                return self._fast_model
            return self._primary_model
        if self._strategy == "rule_based":
            return self._select_rule_based(messages, tool_schemas, step=step, system=system)
        return self._primary_model

    # rule_based 策略：摘要压缩、轻量无工具问答与纯只读检索路由到快模型，编码/规划用主模型
    def _select_rule_based(
        self,
        messages: list[dict[str, object]],
        tool_schemas: list[dict[str, object]],
        *,
        step: int,
        system: str | None,
    ) -> str:
        sys_lower = (system or "").lower()
        if not tool_schemas:
            if "summar" in sys_lower or "compaction" in sys_lower:
                return self._fast_model
            if _messages_char_count(messages) < 4_000:
                return self._fast_model
            return self._primary_model
        tool_names = {str(t.get("name", "")) for t in tool_schemas}
        if tool_names and tool_names.issubset(_READ_ONLY_TOOL_NAMES):
            return self._fast_model
        return self._primary_model

    # 懒加载并缓存指定模型对应的底层 provider
    def _get_provider(self, model: str) -> LLMProvider:
        provider = self._providers.get(model)
        if provider is None:
            provider = self._provider_builder(model)
            self._providers[model] = provider
        return provider

    # 路由选择模型，发布 llm.model_selected，委托底层 provider 并累计本轮成本
    async def chat(
        self,
        messages: list[dict[str, object]],
        tool_schemas: list[dict[str, object]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        chosen = self.select_model(messages, tool_schemas, step=step, system=system)
        await bus.publish(
            LlmModelSelectedEvent(
                run_id=run_id,
                model=chosen,
                strategy=self._strategy,
                ts=_now(),
            )
        )
        provider = self._get_provider(chosen)
        response = await provider.chat(
            messages,
            tool_schemas,
            bus,
            run_id,
            step=step,
            system=system,
        )
        if response.usage is not None:
            self._tracker.record(run_id, response.usage.cost_usd)
        return response


# 统一工厂：根据 LlmConfig 创建直接 provider 或带策略的 ModelRouter
def create_provider(
    config: LlmConfig,
    *,
    model_override: str | None = None,
    cost_tracker: CostTracker | None = None,
) -> LLMProvider:
    if model_override:
        resolved = resolve_model_name(config, model_override)
        if config.max_cost_usd > 0 or cost_tracker is not None:
            return ModelRouter(
                strategy="profile",
                primary_model=resolved,
                fast_model=resolved,
                provider_builder=lambda m: build_single_provider(
                    config, m, emit_model_selected=False
                ),
                max_cost_usd=config.max_cost_usd,
                budget_downgrade_ratio=config.budget_downgrade_ratio,
                cost_tracker=cost_tracker,
                pinned_model=resolved,
            )
        return build_single_provider(config, resolved, strategy="profile")

    strategy = config.router.strip().lower()
    if strategy == "static" and config.max_cost_usd <= 0:
        return build_single_provider(config, config.default_model, strategy="static")

    fast_model = config.fast_model or default_fast_model(config.default_model)
    return ModelRouter(
        strategy=strategy,
        primary_model=config.default_model,
        fast_model=fast_model,
        provider_builder=lambda m: build_single_provider(
            config, m, emit_model_selected=False
        ),
        max_cost_usd=config.max_cost_usd,
        budget_downgrade_ratio=config.budget_downgrade_ratio,
        cost_tracker=cost_tracker,
    )
