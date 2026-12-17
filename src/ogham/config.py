import logging
import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Sensible batch defaults per provider. Each provider has different API limits:
#   OpenAI:  2,048 inputs / 300K tokens per request
#   Voyage:  1,000 inputs / 120K-1M tokens per request
#   Mistral: 16,384 total tokens per request (~32 typical memories)
#   Ollama:  no API limit, but CPU/memory bound locally
PROVIDER_BATCH_DEFAULTS: dict[str, int] = {
    "ollama": 10,
    "openai": 500,
    "mistral": 32,
    "voyage": 500,
    "gemini": 100,
}

# Default embedding dimensions per provider (used when EMBEDDING_DIM is not set).
PROVIDER_DEFAULT_DIMS: dict[str, int] = {
    "ollama": 512,
    "openai": 1024,
    "mistral": 1024,
    "voyage": 1024,
    "gemini": 512,
}


_log = logging.getLogger(__name__)

_GEMINI_GA_MODEL = "gemini-embedding-2"
_GEMINI_PREVIEW_MODEL = "gemini-embedding-2-preview"


def _find_env_files() -> tuple[str, ...]:
    """Find env files: project .env first, then ~/.ogham/config.env as fallback."""
    files = []
    # Project-level .env (highest priority)
    if Path(".env").exists():
        files.append(".env")
    # Global fallback
    global_env = Path.home() / ".ogham" / "config.env"
    if global_env.exists():
        files.append(str(global_env))
    return tuple(files) if files else (".env",)


def _export_env_files(files: tuple[str, ...]) -> None:
    """Copy env-file values into os.environ so direct readers can see them.

    pydantic-settings parses env files into the Settings object only -- it never
    touches os.environ. The ingestion adapters (Telegram, Slack, GitHub, Beads)
    read their credentials straight from os.environ, so a token placed in
    ~/.ogham/config.env (where the docs say to put it) was invisible to them and
    the adapter reported the credential as unset.

    Uses setdefault so a real environment variable always wins, matching
    pydantic-settings' own precedence. Files are applied in order, so the first
    file listed takes priority over later fallbacks.
    """
    for path in files:
        if not Path(path).exists():
            continue
        for key, value in dotenv_values(path).items():
            if value is not None:
                os.environ.setdefault(key, value)


_ENV_FILES = _find_env_files()
_export_env_files(_ENV_FILES)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_backend: str = "supabase"
    database_url: str | None = None

    supabase_url: str = ""
    supabase_key: str = ""

    embedding_provider: str = "ollama"
    embedding_dim: int | None = None

    ollama_url: str = "http://localhost:11434"
    ollama_embed_model: str = "embeddinggemma"

    openai_api_key: str | None = None
    mistral_api_key: str | None = None
    voyage_api_key: str | None = None
    gemini_api_key: str | None = None

    mistral_embed_model: str = "mistral-embed"
    voyage_embed_model: str = "voyage-4-lite"
    gemini_embed_model: str = "gemini-embedding-2"

    onnx_model_path: str = ""

    default_match_threshold: float = 0.7
    default_match_count: int = 10

    default_profile: str = "default"

    ollama_timeout: int = 60
    embedding_batch_size: int | None = None

    # Persistent SQLite embedding cache at ~/.cache/ogham/embeddings.db by
    # default. 100K entries covers normal daily use (~300 MB at 768 dim).
    # For a full 500q LongMemEval clean-re-run (~260K memories), bump to
    # 500000 via EMBEDDING_CACHE_MAX_SIZE so the second run is cache-hit.
    embedding_cache_max_size: int = 100000
    embedding_cache_dir: str | None = None

    # Temporal LLM fallback: model for resolving complex date expressions.
    # Empty = parsedatetime only (no LLM calls). Set to an Ollama model name
    # (e.g. "llama3.2") for local LLM, or "gpt-4o-mini" for OpenAI, or any
    # litellm-compatible model string. Requires litellm installed.
    temporal_llm_model: str = ""

    rerank_enabled: bool = False
    rerank_model: str = "flashrank"  # "flashrank" or "bge"
    rerank_alpha: float = 0.55

    # Gap-analysis (task #262). stale_days mirrors wiki_lint._DEFAULT_STABLE_DAYS.
    gap_stale_days: int = 90
    gap_confidence_floor: float = 0.5
    # Empty = reuse the wiki/recompute synthesis provider+model for prose narration.
    gap_synthesis_provider: str = ""
    gap_synthesis_model: str = ""

    # Wiki Tier 1 (v0.12.1) -- prepend top-K matching topic_summaries to
    # the MCP `hybrid_search` tool's results as a context-injection layer.
    # Default True since v0.12.1: the injection happens at the tool layer
    # (tools/memory.py::hybrid_search), not in service.search_memories_enriched,
    # so benchmarks calling the service directly never see preamble
    # pollution. MCP clients (Claude / Cursor / OpenCode) get the
    # synthesized topic context as preamble before raw memories.
    wiki_injection_enabled: bool = True
    wiki_injection_top_k: int = 3
    wiki_injection_min_similarity: float = 0.4

    # Hard cap on source-memory count for compile_wiki. Mega-rollup tags
    # (e.g. "type:gotcha", "project:foo") accumulate hundreds of memories
    # over time; synthesizing all of them into one ~1500-word page produces
    # very large LLM outputs that fail JSON escaping reliability and saturate
    # context budgets without producing a coherent page. Surfaced 2026-04-29
    # by Hotfix C: project:ogham (687 mem, 1.4M char prompt) consistently
    # failed even on Gemini 2.5 Pro. Above this cap, compile_wiki refuses
    # by default; pass `force_oversize=True` to override for one-off intent.
    # 0 disables the check.
    compile_max_sources: int = 100

    # Locale for wiki-layer prompt templates and user-facing messages.
    # Two-letter language code matching a file under src/ogham/data/languages/
    # (en, de, fr, ja, ...). Falls back to English when a key is missing
    # in the requested locale, so partial localisations don't break the
    # compile pipeline.
    locale: str = "en"

    bare_postgrest: bool = False

    enable_http_health: bool = False
    health_port: int = 8080
    # Bind address for the health endpoint. None = follow OGHAM_HOST
    # (127.0.0.1 by default). Set HEALTH_HOST=0.0.0.0 for probes from
    # outside the host or container (public #103).
    health_host: str | None = None

    server_transport: str = Field(default="stdio", validation_alias="OGHAM_TRANSPORT")
    server_host: str = Field(default="127.0.0.1", validation_alias="OGHAM_HOST")
    server_port: int = Field(default=8742, validation_alias="OGHAM_PORT")

    recall_enabled: bool = Field(default=True, validation_alias="OGHAM_RECALL_ENABLED")
    inscribe_enabled: bool = Field(default=True, validation_alias="OGHAM_INSCRIBE_ENABLED")

    # TBU-288: Edit/Write/MultiEdit hook captures are bare "Edit: <path>"
    # breadcrumbs with no content. Off by default; opt in with this switch.
    hooks_capture_file_edits: bool = Field(
        default=False, validation_alias="OGHAM_HOOKS_CAPTURE_FILE_EDITS"
    )

    @field_validator("database_backend")
    @classmethod
    def check_database_backend(cls, v: str) -> str:
        if v == "gateway":
            # TBU-315: the client for the managed gateway was removed in
            # v0.22. Name the reason rather than the bare allowed set.
            raise ValueError(
                "database_backend 'gateway' was removed in v0.22: the managed "
                "gateway is no longer running. Use 'postgres' or 'supabase' "
                "with your own database."
            )
        allowed = {"supabase", "postgres"}
        if v not in allowed:
            raise ValueError(f"database_backend must be one of {allowed}, got {v!r}")
        return v

    @field_validator("embedding_provider")
    @classmethod
    def check_provider(cls, v: str) -> str:
        allowed = {"ollama", "openai", "mistral", "voyage", "gemini", "onnx"}
        if v not in allowed:
            raise ValueError(f"embedding_provider must be one of {allowed}, got {v!r}")
        return v

    @field_validator("gemini_embed_model")
    @classmethod
    def retire_gemini_preview(cls, v: str) -> str:
        # Google retired the Preview on 2026-11-06. Requests naming it are
        # redirected to the GA model for now (same schema, same embedding
        # space, so no re-index), but Google warns the old name may stop
        # working. Rewrite it here rather than send it.
        if v == _GEMINI_PREVIEW_MODEL:
            _log.warning(
                "GEMINI_EMBED_MODEL=%s was retired by Google on 2026-11-06; using %s "
                "(same embedding space, no re-embed needed). Update your config.",
                _GEMINI_PREVIEW_MODEL,
                _GEMINI_GA_MODEL,
            )
            return _GEMINI_GA_MODEL
        return v

    @field_validator("server_transport")
    @classmethod
    def check_transport(cls, v: str) -> str:
        # Mirrors FastMCP's supported transports. "http" is FastMCP's alias for
        # "streamable-http". SSE is retained for existing deployments but is the
        # deprecated MCP transport -- see server.main().
        allowed = {"stdio", "sse", "http", "streamable-http"}
        if v not in allowed:
            raise ValueError(f"server_transport must be one of {allowed}, got {v!r}")
        return v

    @model_validator(mode="after")
    def validate_config(self) -> "Settings":
        """Set provider-aware defaults.

        Backend credential validation happens at backend/client initialization
        time so modules can inspect default settings without requiring a fully
        configured runtime environment.
        """
        if self.embedding_dim is None:
            self.embedding_dim = PROVIDER_DEFAULT_DIMS.get(self.embedding_provider, 1024)
        if self.embedding_batch_size is None:
            self.embedding_batch_size = PROVIDER_BATCH_DEFAULTS.get(self.embedding_provider, 50)
        return self


def _lazy_settings():
    """Lazy proxy so 'ogham init' can run before config exists."""
    _instance = None

    class _Proxy:
        def __getattr__(self, name):
            nonlocal _instance
            if _instance is None:
                _instance = Settings()
            return getattr(_instance, name)

        def _reset(self):
            """Discard cached instance so next access re-reads env vars."""
            nonlocal _instance
            _instance = None

        def _force(self):
            """Force a fresh Settings instance from current env vars."""
            nonlocal _instance
            _instance = Settings()

    return _Proxy()


settings = _lazy_settings()
