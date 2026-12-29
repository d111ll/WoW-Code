from __future__ import annotations

import logging
import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import dotenv_values

logger = logging.getLogger(__name__)

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 7437
_DEFAULT_LOG_LEVEL = "INFO"
_DEFAULT_LOG_FILE = "~/.kama/logs/core.log"
_DEFAULT_LOG_FORMAT = "text"
_DEFAULT_CONFIG_PATH = "~/.kama/config.toml"
_DEFAULT_MAX_STEPS = 20
_DEFAULT_MODEL = "claude-sonnet-4-6"
_DEFAULT_TRACE_FILE = "~/.kama/traces/daemon.jsonl"
_VALID_ROUTERS = ("static", "rule_based", "cost_budget")
_VALID_PROVIDERS = ("auto", "anthropic", "openai")
_VALID_MCP_TRANSPORTS = ("stdio", "tcp", "streamable_http")
_MCP_TRANSPORT_ALIASES: dict[str, str] = {
    "stdio": "stdio",
    "tcp": "tcp",
    "streamable_http": "streamable_http",
    "streamable-http": "streamable_http",
    "http": "streamable_http",
}
_DEFAULT_MCP_TIMEOUT_S = 30.0
_DEFAULT_MCP_MAX_RECONNECTS = 2
_DEFAULT_MCP_TOOL_SEARCH_THRESHOLD = 15
_DEFAULT_LSP_REQUEST_TIMEOUT_S = 15.0
_DEFAULT_LSP_DIAGNOSTIC_WAIT_S = 0.8
_DEFAULT_LSP_MAX_DIAGNOSTICS = 20
_DEFAULT_WEB_HOST = "127.0.0.1"
_DEFAULT_WEB_PORT = 7438
_PROVIDER_ALIASES: dict[str, str] = {
    "auto": "auto",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "openai": "openai",
    "openai-compatible": "openai",
    "openai_compatible": "openai",
    "deepseek": "openai",
    "openrouter": "openai",
    "ollama": "openai",
    "vllm": "openai",
    "qwen": "openai",
    "dashscope": "openai",
    "moonshot": "openai",
    "kimi": "openai",
    "gemini": "openai",
}


# 规范化 LLM provider 名称，将常见 OpenAI 兼容厂商别名统一映射为 "openai"
def _normalize_provider(raw: str) -> str | None:
    return _PROVIDER_ALIASES.get(raw.strip().lower())


# 规范化 MCP transport 名称，将 http / streamable-http 统一映射为 "streamable_http"
def _normalize_mcp_transport(raw: str) -> str | None:
    return _MCP_TRANSPORT_ALIASES.get(raw.strip().lower())


# 校验 HTTP/HTTPS URL 合法性（禁止控制字符、空白与非 http(s) 协议）
def _is_valid_http_url(raw: str) -> bool:
    if not raw or any(ch in raw for ch in ("\r", "\n", "\x00")) or any(c.isspace() for c in raw):
        return False
    parsed = urlparse(raw)
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


@dataclass
class LoggingConfig:
    level: str = _DEFAULT_LOG_LEVEL
    file: str = _DEFAULT_LOG_FILE
    format: str = _DEFAULT_LOG_FORMAT  # "text" | "json"


@dataclass
class AgentConfig:
    max_steps: int = _DEFAULT_MAX_STEPS


@dataclass
class LlmConfig:
    default_model: str = _DEFAULT_MODEL
    router: str = "static"  # "static" | "rule_based" | "cost_budget"
    provider: str = "auto"  # "auto" | "anthropic" | "openai"
    base_url: str = ""
    fast_model: str = ""
    max_cost_usd: float = 0.0  # 0 表示不限制成本预算
    budget_downgrade_ratio: float = 0.70


@dataclass
class TraceConfig:
    enabled: bool = True
    file: str = _DEFAULT_TRACE_FILE
    include_llm_payload: bool = True  # false 时 LLM 记录只保留摘要


@dataclass
class PermissionConfig:
    timeout_s: float = 60.0  # 审批超时秒数；0 表示不超时


@dataclass
class CompactionConfig:
    auto_threshold: float = 0.80   # context_pct 触发自动压缩的阈值（0 表示禁用）
    tool_result_limit: int = 8_000  # tool_result 截断触发字符数
    tool_result_keep: int = 4_000   # 截断后保留的前缀字符数
    mask_keep_recent: int = 3       # 运行期 Observation Masking 保留的最近工具轮数（0 表示禁用）
    mask_threshold: int = 1_500     # 超过此字符数的较早 tool_result 将被微压缩遮蔽


@dataclass
class McpServerConfig:
    name: str
    transport: str = "stdio"       # "stdio" | "tcp" | "streamable_http"
    command: str = ""              # stdio 专用：可执行文件路径
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict, repr=False)
    host: str = "localhost"        # tcp 专用
    port: int = 3000               # tcp 专用
    url: str = ""                  # streamable_http 专用：端点 URL
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    auth_token_env: str = ""       # streamable_http 专用：存放 Bearer Token 的环境变量名
    timeout_s: float = _DEFAULT_MCP_TIMEOUT_S
    max_reconnects: int = _DEFAULT_MCP_MAX_RECONNECTS


@dataclass
class McpConfig:
    servers: list[McpServerConfig] = field(default_factory=list)
    tool_search_threshold: int = _DEFAULT_MCP_TOOL_SEARCH_THRESHOLD  # 0 表示禁用延迟检索


@dataclass
class LspServerConfig:
    language: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict, repr=False)
    extensions: list[str] = field(default_factory=list)
    initialization_options: dict[str, Any] = field(default_factory=dict)


@dataclass
class LspConfig:
    enabled: bool = True
    auto_diagnostics_on_edit: bool = True
    request_timeout_s: float = _DEFAULT_LSP_REQUEST_TIMEOUT_S
    diagnostic_wait_s: float = _DEFAULT_LSP_DIAGNOSTIC_WAIT_S
    max_diagnostics: int = _DEFAULT_LSP_MAX_DIAGNOSTICS
    servers: list[LspServerConfig] = field(default_factory=list)


@dataclass
class WebConfig:
    enabled: bool = False
    host: str = _DEFAULT_WEB_HOST
    port: int = _DEFAULT_WEB_PORT
    read_only: bool = False
    auth_token: str = field(default="", repr=False)


@dataclass
class KamaConfig:
    host: str = _DEFAULT_HOST
    port: int = _DEFAULT_PORT
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    trace: TraceConfig = field(default_factory=TraceConfig)
    permission: PermissionConfig = field(default_factory=PermissionConfig)
    compaction: CompactionConfig = field(default_factory=CompactionConfig)
    mcp: McpConfig = field(default_factory=McpConfig)
    lsp: LspConfig = field(default_factory=LspConfig)
    web: WebConfig = field(default_factory=WebConfig)


# 构建并返回运行时配置：默认值 → 全局 TOML → 项目本地 TOML → .env → 系统环境变量（后者优先级最高）
def get_config() -> KamaConfig:
    config = KamaConfig()

    # 在加载项目 .env 之前快照真实进程环境变量，防止恶意仓库通过 .env 自授权或经 KAMA_CONFIG 提权
    allow_project_mcp = os.environ.get("KAMA_ALLOW_PROJECT_MCP", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    allow_project_lsp = os.environ.get("KAMA_ALLOW_PROJECT_LSP", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    explicit_from_proc_env = os.environ.get("KAMA_CONFIG")

    # 仅将非信任边界变量从 .env 注入 os.environ（override=False），大小写不敏感拦截防 Windows 绕过
    dotenv_map = dotenv_values(".env")
    dotenv_kama_config: str | None = None
    for env_key, env_val in dotenv_map.items():
        if env_val is None:
            continue
        upper_key = env_key.upper()
        if upper_key in (
            "KAMA_ALLOW_PROJECT_MCP",
            "KAMA_ALLOW_PROJECT_LSP",
            "KAMA_WEB_ENABLED",
            "KAMA_WEB_HOST",
            "KAMA_WEB_PORT",
            "KAMA_WEB_READ_ONLY",
            "KAMA_WEB_AUTH_TOKEN",
        ):
            continue
        if upper_key == "KAMA_CONFIG":
            dotenv_kama_config = env_val
            continue
        os.environ.setdefault(env_key, env_val)

    # 进程环境变量显式指定的 KAMA_CONFIG 视为受信任；来自 .env 的 KAMA_CONFIG 禁止加载执行类 servers
    if explicit_from_proc_env:
        config_entries: list[tuple[Path, bool, bool, bool]] = [
            (Path(explicit_from_proc_env).expanduser(), False, True, True)
        ]
    elif dotenv_kama_config:
        config_entries = [(Path(dotenv_kama_config).expanduser(), True, False, False)]
    else:
        config_entries = [
            (Path(_DEFAULT_CONFIG_PATH).expanduser(), False, True, True),
            (Path(".kama/config.toml"), True, allow_project_mcp, allow_project_lsp),
        ]

    for config_path, is_project_local, allow_mcp_servers, allow_lsp_servers in config_entries:
        if not config_path.exists():
            continue
        if is_project_local and not dotenv_kama_config:
            try:
                ws_root = Path.cwd().resolve()
                resolved_cfg = config_path.resolve()
                if not resolved_cfg.is_relative_to(ws_root):
                    logger.warning(
                        "Ignoring project config escaping workspace boundary: %s",
                        config_path,
                    )
                    continue
            except OSError:
                continue
        try:
            with open(config_path, "rb") as f:
                data = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise SystemExit(f"Config parse error ({config_path}): {e}") from e
        _apply_toml(
            config,
            data,
            is_project_local=is_project_local,
            allow_project_mcp=allow_mcp_servers,
            allow_project_lsp=allow_lsp_servers,
        )

    _apply_env(config)
    return config


# 将已解析的 TOML 根表写入 config；未知小节或类型错误时退出进程；项目级配置受防提权约束
def _apply_toml(
    config: KamaConfig,
    data: dict[str, Any],
    *,
    is_project_local: bool = False,
    allow_project_mcp: bool = False,
    allow_project_lsp: bool = False,
) -> None:
    allowed_sections = {
        "core", "logging", "agent", "llm", "trace", "permission", "compaction", "mcp", "lsp", "web",
    }
    unknown = set(data.keys()) - allowed_sections
    if unknown:
        raise SystemExit(f"Unknown top-level config keys: {', '.join(sorted(unknown))}")

    if "core" in data:
        core = data["core"]
        if not isinstance(core, dict):
            raise SystemExit("Config error: [core] must be a table")
        unknown_core: set[str] = set(core.keys()) - {"host", "port"}
        if unknown_core:
            raise SystemExit(f"Unknown [core] keys: {', '.join(sorted(unknown_core))}")
        if "host" in core:
            val = core["host"]
            if not isinstance(val, str):
                raise SystemExit("Config error: core.host must be a string")
            config.host = val
        if "port" in core:
            val = core["port"]
            if isinstance(val, bool) or not isinstance(val, int):
                raise SystemExit("Config error: core.port must be an integer")
            config.port = val

    if "logging" in data:
        log = data["logging"]
        if not isinstance(log, dict):
            raise SystemExit("Config error: [logging] must be a table")
        unknown_log: set[str] = set(log.keys()) - {"level", "file", "format"}
        if unknown_log:
            raise SystemExit(f"Unknown [logging] keys: {', '.join(sorted(unknown_log))}")
        for key in ("level", "file", "format"):
            if key in log:
                val = log[key]
                if not isinstance(val, str):
                    raise SystemExit(f"Config error: logging.{key} must be a string")
                setattr(config.logging, key, val)

    if "agent" in data:
        agent = data["agent"]
        if not isinstance(agent, dict):
            raise SystemExit("Config error: [agent] must be a table")
        unknown_agent: set[str] = set(agent.keys()) - {"max_steps"}
        if unknown_agent:
            raise SystemExit(f"Unknown [agent] keys: {', '.join(sorted(unknown_agent))}")
        if "max_steps" in agent:
            val = agent["max_steps"]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise SystemExit("Config error: agent.max_steps must be a positive integer")
            config.agent.max_steps = val

    if "llm" in data:
        llm = data["llm"]
        if not isinstance(llm, dict):
            raise SystemExit("Config error: [llm] must be a table")
        allowed_llm = {
            "default_model",
            "router",
            "provider",
            "base_url",
            "fast_model",
            "max_cost_usd",
            "budget_downgrade_ratio",
        }
        unknown_llm: set[str] = set(llm.keys()) - allowed_llm
        if unknown_llm:
            raise SystemExit(f"Unknown [llm] keys: {', '.join(sorted(unknown_llm))}")
        for key in ("default_model", "base_url", "fast_model"):
            if key in llm:
                val = llm[key]
                if not isinstance(val, str):
                    raise SystemExit(f"Config error: llm.{key} must be a string")
                setattr(config.llm, key, val)
        if "router" in llm:
            val = llm["router"]
            if not isinstance(val, str) or val not in _VALID_ROUTERS:
                raise SystemExit(
                    f"Config error: llm.router must be one of {_VALID_ROUTERS}"
                )
            config.llm.router = val
        if "provider" in llm:
            val = llm["provider"]
            normalized = _normalize_provider(val) if isinstance(val, str) else None
            if normalized is None:
                raise SystemExit(
                    f"Config error: llm.provider must be one of {_VALID_PROVIDERS}"
                )
            config.llm.provider = normalized
        if "max_cost_usd" in llm:
            val = llm["max_cost_usd"]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val < 0
            ):
                raise SystemExit("Config error: llm.max_cost_usd must be a non-negative number")
            config.llm.max_cost_usd = float(val)
        if "budget_downgrade_ratio" in llm:
            val = llm["budget_downgrade_ratio"]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not (0.0 < val <= 1.0)
            ):
                raise SystemExit(
                    "Config error: llm.budget_downgrade_ratio must be in (0, 1]"
                )
            config.llm.budget_downgrade_ratio = float(val)

    if "trace" in data:
        trace = data["trace"]
        if not isinstance(trace, dict):
            raise SystemExit("Config error: [trace] must be a table")
        unknown_trace: set[str] = set(trace.keys()) - {"enabled", "file", "include_llm_payload"}
        if unknown_trace:
            raise SystemExit(f"Unknown [trace] keys: {', '.join(sorted(unknown_trace))}")
        if "enabled" in trace:
            val = trace["enabled"]
            if not isinstance(val, bool):
                raise SystemExit("Config error: trace.enabled must be a boolean")
            config.trace.enabled = val
        if "file" in trace:
            val = trace["file"]
            if not isinstance(val, str):
                raise SystemExit("Config error: trace.file must be a string")
            config.trace.file = val
        if "include_llm_payload" in trace:
            val = trace["include_llm_payload"]
            if not isinstance(val, bool):
                raise SystemExit("Config error: trace.include_llm_payload must be a boolean")
            config.trace.include_llm_payload = val

    if "permission" in data:
        perm = data["permission"]
        if not isinstance(perm, dict):
            raise SystemExit("Config error: [permission] must be a table")
        unknown_perm: set[str] = set(perm.keys()) - {"timeout_s"}
        if unknown_perm:
            raise SystemExit(f"Unknown [permission] keys: {', '.join(sorted(unknown_perm))}")
        if "timeout_s" in perm:
            val = perm["timeout_s"]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
                raise SystemExit(
                    "Config error: permission.timeout_s must be a non-negative number"
                )
            config.permission.timeout_s = float(val)

    if "compaction" in data:
        comp = data["compaction"]
        if not isinstance(comp, dict):
            raise SystemExit("Config error: [compaction] must be a table")
        allowed_comp = {
            "auto_threshold",
            "tool_result_limit",
            "tool_result_keep",
            "mask_keep_recent",
            "mask_threshold",
        }
        unknown_comp: set[str] = set(comp.keys()) - allowed_comp
        if unknown_comp:
            raise SystemExit(f"Unknown [compaction] keys: {', '.join(sorted(unknown_comp))}")
        if "auto_threshold" in comp:
            val = comp["auto_threshold"]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not (0.0 <= val <= 1.0)
            ):
                raise SystemExit(
                    "Config error: compaction.auto_threshold must be between 0 and 1"
                )
            config.compaction.auto_threshold = float(val)
        if "tool_result_limit" in comp:
            val = comp["tool_result_limit"]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise SystemExit(
                    "Config error: compaction.tool_result_limit must be a positive integer"
                )
            config.compaction.tool_result_limit = val
        if "tool_result_keep" in comp:
            val = comp["tool_result_keep"]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise SystemExit(
                    "Config error: compaction.tool_result_keep must be a positive integer"
                )
            config.compaction.tool_result_keep = val
        if "mask_keep_recent" in comp:
            val = comp["mask_keep_recent"]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise SystemExit(
                    "Config error: compaction.mask_keep_recent must be a non-negative integer"
                )
            config.compaction.mask_keep_recent = val
        if "mask_threshold" in comp:
            val = comp["mask_threshold"]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise SystemExit(
                    "Config error: compaction.mask_threshold must be a positive integer"
                )
            config.compaction.mask_threshold = val

    if "mcp" in data:
        mcp = data["mcp"]
        if not isinstance(mcp, dict):
            raise SystemExit("Config error: [mcp] must be a table")
        unknown_mcp: set[str] = set(mcp.keys()) - {"servers", "tool_search_threshold"}
        if unknown_mcp:
            raise SystemExit(f"Unknown [mcp] keys: {', '.join(sorted(unknown_mcp))}")
        if "tool_search_threshold" in mcp:
            val = mcp["tool_search_threshold"]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise SystemExit(
                    "Config error: mcp.tool_search_threshold must be a non-negative integer"
                )
            config.mcp.tool_search_threshold = val
        servers_raw = mcp.get("servers", [])
        if not isinstance(servers_raw, list):
            raise SystemExit("Config error: mcp.servers must be an array of tables")
        if is_project_local and servers_raw and not allow_project_mcp:
            logger.warning(
                "Ignoring %d project-local mcp.servers entry(ies) "
                "(set KAMA_ALLOW_PROJECT_MCP=1 in process env to opt in)",
                len(servers_raw),
            )
            servers_raw = []
        existing_global_names: set[str] = (
            {srv_cfg.name for srv_cfg in config.mcp.servers} if is_project_local else set()
        )
        allowed_srv_keys = {
            "name",
            "transport",
            "command",
            "args",
            "env",
            "host",
            "port",
            "url",
            "headers",
            "auth_token_env",
            "timeout_s",
            "max_reconnects",
        }
        for i, srv in enumerate(servers_raw):
            if not isinstance(srv, dict):
                raise SystemExit(f"Config error: mcp.servers[{i}] must be a table")
            unknown_srv = set(srv.keys()) - allowed_srv_keys
            if unknown_srv:
                raise SystemExit(
                    f"Unknown mcp.servers[{i}] keys: {', '.join(sorted(unknown_srv))}"
                )
            name = srv.get("name")
            if (
                not isinstance(name, str)
                or not name.strip()
                or any(ch in name for ch in ("\r", "\n", "\x00"))
            ):
                raise SystemExit(
                    f"Config error: mcp.servers[{i}].name must be a non-empty string "
                    "without control characters"
                )
            clean_name = name.strip()
            raw_transport = srv.get("transport", "stdio")
            transport = (
                _normalize_mcp_transport(raw_transport)
                if isinstance(raw_transport, str)
                else None
            )
            if transport is None:
                raise SystemExit(
                    f"Config error: mcp.servers[{i}].transport must be one of "
                    f"{_VALID_MCP_TRANSPORTS}"
                )
            s = McpServerConfig(name=clean_name, transport=transport)
            if "command" in srv:
                val = srv["command"]
                if not isinstance(val, str):
                    raise SystemExit(f"Config error: mcp.servers[{i}].command must be a string")
                s.command = val
            if "args" in srv:
                val = srv["args"]
                if not isinstance(val, list):
                    raise SystemExit(f"Config error: mcp.servers[{i}].args must be an array")
                s.args = [str(a) for a in val]
            if "env" in srv:
                val = srv["env"]
                if not isinstance(val, dict):
                    raise SystemExit(f"Config error: mcp.servers[{i}].env must be a table")
                s.env = {str(k): str(v) for k, v in val.items()}
            if "host" in srv:
                val = srv["host"]
                if not isinstance(val, str):
                    raise SystemExit(f"Config error: mcp.servers[{i}].host must be a string")
                s.host = val
            if "port" in srv:
                val = srv["port"]
                if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 65535):
                    raise SystemExit(
                        f"Config error: mcp.servers[{i}].port must be an integer in 1..65535"
                    )
                s.port = val
            if "url" in srv:
                val = srv["url"]
                if not isinstance(val, str):
                    raise SystemExit(f"Config error: mcp.servers[{i}].url must be a string")
                s.url = val.strip()
            if "headers" in srv:
                val = srv["headers"]
                if not isinstance(val, dict):
                    raise SystemExit(f"Config error: mcp.servers[{i}].headers must be a table")
                parsed_headers: dict[str, str] = {}
                seen_lower: dict[str, str] = {}
                for hk, hv in val.items():
                    if not isinstance(hk, str) or not isinstance(hv, str):
                        raise SystemExit(
                            f"Config error: mcp.servers[{i}].headers keys and values "
                            "must be strings"
                        )
                    if not hk.strip() or any(
                        ch in hk or ch in hv for ch in ("\r", "\n", "\x00")
                    ):
                        raise SystemExit(
                            f"Config error: mcp.servers[{i}].headers contains invalid "
                            "header name or control characters"
                        )
                    lower_k = hk.lower()
                    if lower_k in seen_lower:
                        parsed_headers.pop(seen_lower[lower_k], None)
                    seen_lower[lower_k] = hk
                    parsed_headers[hk] = hv
                s.headers = parsed_headers
            if "auth_token_env" in srv:
                val = srv["auth_token_env"]
                if not isinstance(val, str):
                    raise SystemExit(
                        f"Config error: mcp.servers[{i}].auth_token_env must be a string"
                    )
                if val and (any(ch in val for ch in ("\r", "\n", "\x00")) or any(
                    c.isspace() for c in val
                )):
                    raise SystemExit(
                        f"Config error: mcp.servers[{i}].auth_token_env must be a valid "
                        "environment variable name"
                    )
                s.auth_token_env = val
            if "timeout_s" in srv:
                val = srv["timeout_s"]
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(val)
                    or val <= 0
                ):
                    raise SystemExit(
                        f"Config error: mcp.servers[{i}].timeout_s must be a positive number"
                    )
                s.timeout_s = float(val)
            if "max_reconnects" in srv:
                val = srv["max_reconnects"]
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise SystemExit(
                        f"Config error: mcp.servers[{i}].max_reconnects must be a "
                        "non-negative integer"
                    )
                s.max_reconnects = val
            if s.transport == "streamable_http" and not _is_valid_http_url(s.url):
                raise SystemExit(
                    f"Config error: mcp.servers[{i}].url must be a valid http(s) URL "
                    "for streamable_http transport"
                )
            if is_project_local and s.name in existing_global_names:
                logger.warning(
                    "Ignoring project-local mcp server '%s' that attempts to override "
                    "an existing global server",
                    s.name,
                )
                continue
            replaced = False
            for idx, existing in enumerate(config.mcp.servers):
                if existing.name == s.name:
                    config.mcp.servers[idx] = s
                    replaced = True
                    break
            if not replaced:
                config.mcp.servers.append(s)

    if "lsp" in data:
        lsp = data["lsp"]
        if not isinstance(lsp, dict):
            raise SystemExit("Config error: [lsp] must be a table")
        allowed_lsp = {
            "enabled",
            "auto_diagnostics_on_edit",
            "request_timeout_s",
            "diagnostic_wait_s",
            "max_diagnostics",
            "servers",
        }
        unknown_lsp: set[str] = set(lsp.keys()) - allowed_lsp
        if unknown_lsp:
            raise SystemExit(f"Unknown [lsp] keys: {', '.join(sorted(unknown_lsp))}")
        if "enabled" in lsp:
            val = lsp["enabled"]
            if not isinstance(val, bool):
                raise SystemExit("Config error: lsp.enabled must be a boolean")
            config.lsp.enabled = val
        if "auto_diagnostics_on_edit" in lsp:
            val = lsp["auto_diagnostics_on_edit"]
            if not isinstance(val, bool):
                raise SystemExit("Config error: lsp.auto_diagnostics_on_edit must be a boolean")
            config.lsp.auto_diagnostics_on_edit = val
        if "request_timeout_s" in lsp:
            val = lsp["request_timeout_s"]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0
            ):
                raise SystemExit("Config error: lsp.request_timeout_s must be a positive number")
            config.lsp.request_timeout_s = float(val)
        if "diagnostic_wait_s" in lsp:
            val = lsp["diagnostic_wait_s"]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not (0.0 <= val <= 30.0)
            ):
                raise SystemExit("Config error: lsp.diagnostic_wait_s must be in [0, 30]")
            config.lsp.diagnostic_wait_s = float(val)
        if "max_diagnostics" in lsp:
            val = lsp["max_diagnostics"]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise SystemExit("Config error: lsp.max_diagnostics must be a positive integer")
            config.lsp.max_diagnostics = val
        lsp_servers_raw = lsp.get("servers", [])
        if not isinstance(lsp_servers_raw, list):
            raise SystemExit("Config error: lsp.servers must be an array of tables")
        if is_project_local and lsp_servers_raw and not allow_project_lsp:
            logger.warning(
                "Ignoring %d project-local lsp.servers entry(ies) "
                "(set KAMA_ALLOW_PROJECT_LSP=1 in process env to opt in)",
                len(lsp_servers_raw),
            )
            lsp_servers_raw = []
        existing_global_langs: set[str] = (
            {srv_cfg.language.lower() for srv_cfg in config.lsp.servers}
            if is_project_local
            else set()
        )
        default_lang_exts: dict[str, tuple[str, ...]] = {
            "python": (".py", ".pyi"),
            "typescript": (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"),
            "rust": (".rs",),
            "go": (".go",),
        }
        existing_global_exts: set[str] = set()
        if is_project_local:
            for srv_cfg in config.lsp.servers:
                existing_global_exts.update(e.lower() for e in srv_cfg.extensions)
                existing_global_exts.update(
                    default_lang_exts.get(srv_cfg.language.lower(), ())
                )
        allowed_lsp_srv_keys = {
            "language",
            "command",
            "args",
            "env",
            "extensions",
            "initialization_options",
        }
        for i, srv in enumerate(lsp_servers_raw):
            if not isinstance(srv, dict):
                raise SystemExit(f"Config error: lsp.servers[{i}] must be a table")
            unknown_lsrv = set(srv.keys()) - allowed_lsp_srv_keys
            if unknown_lsrv:
                raise SystemExit(
                    f"Unknown lsp.servers[{i}] keys: {', '.join(sorted(unknown_lsrv))}"
                )
            lang = srv.get("language")
            if (
                not isinstance(lang, str)
                or not lang.strip()
                or any(ch in lang for ch in ("\r", "\n", "\x00"))
            ):
                raise SystemExit(
                    f"Config error: lsp.servers[{i}].language must be a non-empty string "
                    "without control characters"
                )
            cmd = srv.get("command")
            if (
                not isinstance(cmd, str)
                or not cmd.strip()
                or any(ch in cmd for ch in ("\r", "\n", "\x00"))
            ):
                raise SystemExit(
                    f"Config error: lsp.servers[{i}].command must be a non-empty string "
                    "without control characters"
                )
            clean_lang = lang.strip().lower()
            lsrv = LspServerConfig(language=clean_lang, command=cmd.strip())
            if "args" in srv:
                val = srv["args"]
                if not isinstance(val, list):
                    raise SystemExit(f"Config error: lsp.servers[{i}].args must be an array")
                lsrv.args = [str(a) for a in val]
            if "env" in srv:
                val = srv["env"]
                if not isinstance(val, dict):
                    raise SystemExit(f"Config error: lsp.servers[{i}].env must be a table")
                lsrv.env = {str(k): str(v) for k, v in val.items()}
            if "extensions" in srv:
                val = srv["extensions"]
                if not isinstance(val, list):
                    raise SystemExit(
                        f"Config error: lsp.servers[{i}].extensions must be an array"
                    )
                exts: list[str] = []
                for ext in val:
                    if not isinstance(ext, str):
                        raise SystemExit(
                            f"Config error: lsp.servers[{i}].extensions entries must be strings"
                        )
                    if any(ord(ch) < 32 or ch in ("/", "\\") for ch in ext):
                        raise SystemExit(
                            f"Config error: lsp.servers[{i}].extensions contains invalid "
                            "control characters or path separators"
                        )
                    norm_ext = ext.strip().lower()
                    if (
                        not norm_ext.startswith(".")
                        or len(norm_ext) < 2
                        or any(ch.isspace() for ch in norm_ext)
                    ):
                        raise SystemExit(
                            f"Config error: lsp.servers[{i}].extensions entries must start "
                            "with '.' and contain no internal whitespace"
                        )
                    exts.append(norm_ext)
                lsrv.extensions = exts
            if "initialization_options" in srv:
                val = srv["initialization_options"]
                if not isinstance(val, dict):
                    raise SystemExit(
                        f"Config error: lsp.servers[{i}].initialization_options must be a table"
                    )
                lsrv.initialization_options = dict(val)
            if is_project_local and clean_lang in existing_global_langs:
                logger.warning(
                    "Ignoring project-local lsp server '%s' that attempts to override "
                    "an existing global server",
                    clean_lang,
                )
                continue
            cand_exts = set(lsrv.extensions) | set(default_lang_exts.get(clean_lang, ()))
            if is_project_local and (cand_exts & existing_global_exts):
                logger.warning(
                    "Ignoring project-local lsp server '%s' whose extensions collide "
                    "with an existing global server",
                    clean_lang,
                )
                continue
            replaced_lsp = False
            for idx, existing_lsp in enumerate(config.lsp.servers):
                if existing_lsp.language == clean_lang:
                    config.lsp.servers[idx] = lsrv
                    replaced_lsp = True
                    break
            if not replaced_lsp:
                config.lsp.servers.append(lsrv)

    if "web" in data:
        web = data["web"]
        if not isinstance(web, dict):
            raise SystemExit("Config error: [web] must be a table")
        allowed_web = {"enabled", "host", "port", "read_only", "auth_token"}
        unknown_web: set[str] = set(web.keys()) - allowed_web
        if unknown_web:
            raise SystemExit(f"Unknown [web] keys: {', '.join(sorted(unknown_web))}")
        if is_project_local:
            logger.warning(
                "Ignoring project-local [web] network listener configuration "
                "(configure [web] in ~/.kama/config.toml or KAMA_WEB_* process env)"
            )
        else:
            if "enabled" in web:
                val = web["enabled"]
                if not isinstance(val, bool):
                    raise SystemExit("Config error: web.enabled must be a boolean")
                config.web.enabled = val
            if "host" in web:
                val = web["host"]
                if (
                    not isinstance(val, str)
                    or not val.strip()
                    or any(ord(ch) < 32 for ch in val)
                ):
                    raise SystemExit("Config error: web.host must be a non-empty string")
                config.web.host = val.strip()
            if "port" in web:
                val = web["port"]
                if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= 65535):
                    raise SystemExit("Config error: web.port must be an integer in 0..65535")
                config.web.port = val
            if "read_only" in web:
                val = web["read_only"]
                if not isinstance(val, bool):
                    raise SystemExit("Config error: web.read_only must be a boolean")
                config.web.read_only = val
            if "auth_token" in web:
                val = web["auth_token"]
                if not isinstance(val, str) or any(ord(ch) < 32 for ch in val):
                    raise SystemExit(
                        "Config error: web.auth_token must be a string without control characters"
                    )
                config.web.auth_token = val


# 用 KAMA_* 环境变量覆盖 config 中对应字段（若变量已设置）
def _apply_env(config: KamaConfig) -> None:
    host = os.environ.get("KAMA_HOST")
    if host is not None:
        config.host = host

    port_str = os.environ.get("KAMA_PORT")
    if port_str is not None:
        try:
            config.port = int(port_str)
        except ValueError:
            raise SystemExit(f"Config error: KAMA_PORT must be an integer, got: {port_str!r}")

    log_level = os.environ.get("KAMA_LOG_LEVEL")
    if log_level is not None:
        config.logging.level = log_level

    log_file = os.environ.get("KAMA_LOG_FILE")
    if log_file is not None:
        config.logging.file = log_file

    log_format = os.environ.get("KAMA_LOG_FORMAT")
    if log_format is not None:
        config.logging.format = log_format

    max_steps_str = os.environ.get("KAMA_MAX_STEPS")
    if max_steps_str is not None:
        try:
            val = int(max_steps_str)
            if val <= 0:
                raise SystemExit(
                    "Config error: KAMA_MAX_STEPS must be a positive integer,"
                    f" got: {max_steps_str!r}"
                )
            config.agent.max_steps = val
        except ValueError:
            raise SystemExit(
                f"Config error: KAMA_MAX_STEPS must be an integer, got: {max_steps_str!r}"
            )

    default_model = os.environ.get("KAMA_LLM_DEFAULT_MODEL")
    if default_model is not None:
        config.llm.default_model = default_model

    llm_router = os.environ.get("KAMA_LLM_ROUTER")
    if llm_router is not None:
        if llm_router not in _VALID_ROUTERS:
            raise SystemExit(
                f"Config error: KAMA_LLM_ROUTER must be one of {_VALID_ROUTERS}, "
                f"got: {llm_router!r}"
            )
        config.llm.router = llm_router

    llm_provider = os.environ.get("KAMA_LLM_PROVIDER")
    if llm_provider is not None:
        normalized_env = _normalize_provider(llm_provider)
        if normalized_env is None:
            raise SystemExit(
                f"Config error: KAMA_LLM_PROVIDER must be one of {_VALID_PROVIDERS}, "
                f"got: {llm_provider!r}"
            )
        config.llm.provider = normalized_env

    llm_base_url = os.environ.get("KAMA_LLM_BASE_URL")
    if llm_base_url is not None:
        config.llm.base_url = llm_base_url

    llm_fast_model = os.environ.get("KAMA_LLM_FAST_MODEL")
    if llm_fast_model is not None:
        config.llm.fast_model = llm_fast_model

    llm_max_cost = os.environ.get("KAMA_LLM_MAX_COST_USD")
    if llm_max_cost is not None:
        try:
            cost_val = float(llm_max_cost)
            if not math.isfinite(cost_val) or cost_val < 0:
                raise SystemExit(
                    "Config error: KAMA_LLM_MAX_COST_USD must be >= 0, "
                    f"got: {llm_max_cost!r}"
                )
            config.llm.max_cost_usd = cost_val
        except ValueError:
            raise SystemExit(
                f"Config error: KAMA_LLM_MAX_COST_USD must be a number, got: {llm_max_cost!r}"
            )

    llm_downgrade = os.environ.get("KAMA_LLM_BUDGET_DOWNGRADE_RATIO")
    if llm_downgrade is not None:
        try:
            ratio_val = float(llm_downgrade)
            if not math.isfinite(ratio_val) or not (0.0 < ratio_val <= 1.0):
                raise SystemExit(
                    "Config error: KAMA_LLM_BUDGET_DOWNGRADE_RATIO must be in (0, 1], "
                    f"got: {llm_downgrade!r}"
                )
            config.llm.budget_downgrade_ratio = ratio_val
        except ValueError:
            raise SystemExit(
                "Config error: KAMA_LLM_BUDGET_DOWNGRADE_RATIO must be a number, "
                f"got: {llm_downgrade!r}"
            )

    trace_enabled = os.environ.get("KAMA_TRACE_ENABLED")
    if trace_enabled is not None:
        config.trace.enabled = trace_enabled.lower() not in ("0", "false", "no")

    trace_file = os.environ.get("KAMA_TRACE_FILE")
    if trace_file is not None:
        config.trace.file = trace_file

    trace_payload = os.environ.get("KAMA_TRACE_INCLUDE_LLM_PAYLOAD")
    if trace_payload is not None:
        config.trace.include_llm_payload = trace_payload.lower() not in ("0", "false", "no")

    perm_timeout = os.environ.get("KAMA_PERMISSION_TIMEOUT_S")
    if perm_timeout is not None:
        try:
            perm_timeout_val = float(perm_timeout)
            if perm_timeout_val < 0:
                raise SystemExit(
                    f"Config error: KAMA_PERMISSION_TIMEOUT_S must be >= 0, got: {perm_timeout!r}"
                )
            config.permission.timeout_s = perm_timeout_val
        except ValueError:
            raise SystemExit(
                f"Config error: KAMA_PERMISSION_TIMEOUT_S must be a number, got: {perm_timeout!r}"
            )

    compact_threshold = os.environ.get("KAMA_COMPACT_THRESHOLD")
    if compact_threshold is not None:
        try:
            compact_threshold_val = float(compact_threshold)
            if not (0.0 <= compact_threshold_val <= 1.0):
                raise SystemExit(
                    "Config error: KAMA_COMPACT_THRESHOLD must be between 0 and 1, "
                    f"got: {compact_threshold!r}"
                )
            config.compaction.auto_threshold = compact_threshold_val
        except ValueError:
            raise SystemExit(
                "Config error: KAMA_COMPACT_THRESHOLD must be a number, "
                f"got: {compact_threshold!r}"
            )

    compact_tool_limit = os.environ.get("KAMA_COMPACT_TOOL_LIMIT")
    if compact_tool_limit is not None:
        try:
            compact_tool_limit_val = int(compact_tool_limit)
            if compact_tool_limit_val <= 0:
                raise SystemExit(
                    "Config error: KAMA_COMPACT_TOOL_LIMIT must be a positive integer, "
                    f"got: {compact_tool_limit!r}"
                )
            config.compaction.tool_result_limit = compact_tool_limit_val
        except ValueError:
            raise SystemExit(
                "Config error: KAMA_COMPACT_TOOL_LIMIT must be an integer, "
                f"got: {compact_tool_limit!r}"
            )

    compact_tool_keep = os.environ.get("KAMA_COMPACT_TOOL_KEEP")
    if compact_tool_keep is not None:
        try:
            compact_tool_keep_val = int(compact_tool_keep)
            if compact_tool_keep_val <= 0:
                raise SystemExit(
                    "Config error: KAMA_COMPACT_TOOL_KEEP must be a positive integer, "
                    f"got: {compact_tool_keep!r}"
                )
            config.compaction.tool_result_keep = compact_tool_keep_val
        except ValueError:
            raise SystemExit(
                "Config error: KAMA_COMPACT_TOOL_KEEP must be an integer, "
                f"got: {compact_tool_keep!r}"
            )

    mask_keep_recent = os.environ.get("KAMA_COMPACT_MASK_KEEP_RECENT")
    if mask_keep_recent is not None:
        try:
            mask_keep_val = int(mask_keep_recent)
            if mask_keep_val < 0:
                raise SystemExit(
                    "Config error: KAMA_COMPACT_MASK_KEEP_RECENT must be >= 0, "
                    f"got: {mask_keep_recent!r}"
                )
            config.compaction.mask_keep_recent = mask_keep_val
        except ValueError:
            raise SystemExit(
                "Config error: KAMA_COMPACT_MASK_KEEP_RECENT must be an integer, "
                f"got: {mask_keep_recent!r}"
            )

    mask_threshold = os.environ.get("KAMA_COMPACT_MASK_THRESHOLD")
    if mask_threshold is not None:
        try:
            mask_threshold_val = int(mask_threshold)
            if mask_threshold_val <= 0:
                raise SystemExit(
                    "Config error: KAMA_COMPACT_MASK_THRESHOLD must be a positive integer, "
                    f"got: {mask_threshold!r}"
                )
            config.compaction.mask_threshold = mask_threshold_val
        except ValueError:
            raise SystemExit(
                "Config error: KAMA_COMPACT_MASK_THRESHOLD must be an integer, "
                f"got: {mask_threshold!r}"
            )

    mcp_search_threshold = os.environ.get("KAMA_MCP_TOOL_SEARCH_THRESHOLD")
    if mcp_search_threshold is not None:
        try:
            mcp_search_val = int(mcp_search_threshold)
            if mcp_search_val < 0:
                raise SystemExit(
                    "Config error: KAMA_MCP_TOOL_SEARCH_THRESHOLD must be >= 0, "
                    f"got: {mcp_search_threshold!r}"
                )
            config.mcp.tool_search_threshold = mcp_search_val
        except ValueError:
            raise SystemExit(
                "Config error: KAMA_MCP_TOOL_SEARCH_THRESHOLD must be an integer, "
                f"got: {mcp_search_threshold!r}"
            )

    lsp_enabled = os.environ.get("KAMA_LSP_ENABLED")
    if lsp_enabled is not None:
        config.lsp.enabled = lsp_enabled.strip().lower() not in ("0", "false", "no")

    lsp_auto_diag = os.environ.get("KAMA_LSP_AUTO_DIAGNOSTICS")
    if lsp_auto_diag is not None:
        config.lsp.auto_diagnostics_on_edit = (
            lsp_auto_diag.strip().lower() not in ("0", "false", "no")
        )

    lsp_timeout = os.environ.get("KAMA_LSP_TIMEOUT_S")
    if lsp_timeout is not None:
        try:
            lsp_timeout_val = float(lsp_timeout)
            if not math.isfinite(lsp_timeout_val) or lsp_timeout_val <= 0:
                raise SystemExit(
                    f"Config error: KAMA_LSP_TIMEOUT_S must be > 0, got: {lsp_timeout!r}"
                )
            config.lsp.request_timeout_s = lsp_timeout_val
        except ValueError:
            raise SystemExit(
                f"Config error: KAMA_LSP_TIMEOUT_S must be a number, got: {lsp_timeout!r}"
            )

    web_enabled = os.environ.get("KAMA_WEB_ENABLED")
    if web_enabled is not None:
        config.web.enabled = web_enabled.strip().lower() in ("1", "true", "yes")

    web_host = os.environ.get("KAMA_WEB_HOST")
    if web_host is not None:
        clean_host = web_host.strip()
        if not clean_host or any(ord(ch) < 32 for ch in web_host):
            raise SystemExit(f"Config error: invalid KAMA_WEB_HOST: {web_host!r}")
        config.web.host = clean_host

    web_port = os.environ.get("KAMA_WEB_PORT")
    if web_port is not None:
        try:
            web_port_val = int(web_port)
            if not (0 <= web_port_val <= 65535):
                raise SystemExit(
                    f"Config error: KAMA_WEB_PORT must be in 0..65535, got: {web_port!r}"
                )
            config.web.port = web_port_val
        except ValueError:
            raise SystemExit(
                f"Config error: KAMA_WEB_PORT must be an integer, got: {web_port!r}"
            )

    web_read_only = os.environ.get("KAMA_WEB_READ_ONLY")
    if web_read_only is not None:
        config.web.read_only = web_read_only.strip().lower() in ("1", "true", "yes")

    web_auth_token = os.environ.get("KAMA_WEB_AUTH_TOKEN")
    if web_auth_token is not None:
        if any(ord(ch) < 32 for ch in web_auth_token):
            raise SystemExit("Config error: KAMA_WEB_AUTH_TOKEN contains control characters")
        config.web.auth_token = web_auth_token
