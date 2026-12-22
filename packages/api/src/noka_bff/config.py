"""BFF configuration via environment variables (pydantic-settings)."""

from common.chat_prompt import DEFAULT_SYSTEM_PROMPT
from common.s4 import DEFAULT_S4_ENDPOINT
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_OGX_BASE_URL = "http://ogx:8321"
DEFAULT_RESPONSES_PATH = "/v1/responses"
DEFAULT_VECTOR_STORE_NAME = "noc-corpus"
DEFAULT_CORS_ORIGINS = "http://localhost:5173"
# CPU-path default (llama-server Service); the GPU path overrides this at
# deploy time with the vLLM/KServe predictor health URL.
DEFAULT_MODEL_HEALTH_URL = "http://llama-server:8080/health"
# The in-cluster S4 service (same endpoint the chart's noka.s4Env feeds
# the jobs); its root answers the health probe.
DEFAULT_S4_HEALTH_URL = DEFAULT_S4_ENDPOINT
DEFAULT_GUARDRAILS_BASE_URL = "http://guardrails:8000"
DEFAULT_GUARDRAILS_CONFIG_ID = "noka"
# Model name sent in /v1/checks bodies (must be non-empty — see
# guardrails_client). The chart overrides it from serving.modelId; the
# guardrails config names the same default (pinned by test_guardrails_config).
DEFAULT_GUARDRAILS_CHECK_MODEL = "gpt-oss-20b"
# Degraded retry for empty completions: retry with the file_search tools
# omitted and the top retrieved passages injected into the prompt, so the
# model can only answer from context. "" keeps the identical-request retry.
FALLBACK_MODE_TOOLS_DISABLED = "tools_disabled"
EMPTY_COMPLETION_FALLBACK_MODES = ("", FALLBACK_MODE_TOOLS_DISABLED)


class Settings(BaseSettings):
    """Environment-driven settings; field names map 1:1 to env var names."""

    model_config = SettingsConfigDict(extra="ignore")

    ogx_base_url: str = DEFAULT_OGX_BASE_URL
    ogx_responses_path: str = DEFAULT_RESPONSES_PATH
    ogx_model: str = ""
    # The seed job creates the store by name; OGX assigns the id (vs_<uuid4>),
    # so the BFF resolves it by name. An explicit id overrides.
    ogx_vector_store_name: str = DEFAULT_VECTOR_STORE_NAME
    ogx_vector_store_id: str = ""
    ogx_api_key: str = ""
    # OGX derives the completion cap as budget minus prompt tokens, and
    # file-search results inflate RAG prompts past 11k tokens — so this must
    # exceed the largest expected prompt. The CPU demo path (8k ctx) should
    # override lower via OGX_MAX_OUTPUT_TOKENS.
    ogx_max_output_tokens: int = 32768
    # OpenAI Responses `reasoning.effort` forwarded to OGX ("low"/"medium"/
    # "high"; empty omits the field). The tuned model defaults to HIGH
    # effort and can burn the output budget on thinking; "medium" bounds
    # reasoning while keeping answers complete. Clear to "" if the vLLM
    # analysis-text leak into output_text recurs.
    ogx_reasoning_effort: str = ""
    # OpenAI Responses `text.verbosity` forwarded to OGX ("low"/"medium"/
    # "high"; empty omits the field and keeps the model default). "high"
    # makes the tuned gpt-oss write fuller answers without touching the
    # output-token cap.
    ogx_verbosity: str = ""
    # Optional sampling temperature forwarded to OGX /v1/responses (None omits the field
    # so the serving engine's own default applies).
    ogx_temperature: float | None = None

    @field_validator("ogx_temperature", mode="before")
    @classmethod
    def _empty_temperature_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    # Per-call cap on file_search results forwarded to OGX as the tool's
    # max_num_results (None omits the field so OGX's default window applies).
    # BM25 vocabulary dominance can push secondary-domain runbooks below
    # that default window; a larger window admits them into the context.
    max_file_search_results: int | None = None

    @field_validator("max_file_search_results", mode="before")
    @classmethod
    def _empty_results_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    # Pre-generation retrieval gate: when set, the chat flow searches the
    # vector store with the user's message first and answers "not
    # documented" when the top chunk's normalized relevance falls below
    # this floor (None disables the gate). Calibrated 2026-12-16 against
    # the live corpus: off-corpus questions top out ~0.66 while answerable
    # ones start ~0.85, so a floor of 0.75 separates them.
    min_relevance: float | None = None

    @field_validator("min_relevance", mode="before")
    @classmethod
    def _empty_min_relevance_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("min_relevance")
    @classmethod
    def _min_relevance_in_unit_interval(cls, value: object) -> object:
        if value is not None and not 0.0 < value < 1.0:
            raise ValueError("must be a fraction in (0, 1)")
        return value

    # Degraded second chance for failed or refusal-shaped attempts: when a
    # generation fails mid-stream (the served checkpoint intermittently
    # emits tool calls with empty arguments, crashing OGX's tool executor)
    # or completes without visible answer text (the tuned model can exhaust
    # its file_search budget, ramble to the output-token cap, and end with
    # no answer), "tools_disabled" retries once with the tools omitted and
    # the top retrieved passages injected into the prompt — no tools in the
    # request means the tool executor cannot crash again.
    # "" retries the identical request (pre-fallback behavior) — pointless
    # against both modes, kept as the explicit opt-out.
    empty_completion_fallback: str = ""

    @field_validator("empty_completion_fallback")
    @classmethod
    def _known_empty_completion_fallback(cls, value: str) -> str:
        if value not in EMPTY_COMPLETION_FALLBACK_MODES:
            raise ValueError(f"must be one of {EMPTY_COMPLETION_FALLBACK_MODES}")
        return value

    # How long a name-resolved vector-store id stays cached. A re-seed
    # recreates the store under a new vs_<uuid>; without expiry (or a 404
    # invalidation on /search) the BFF would serve the stale id until a
    # restart.
    ogx_vector_store_ttl_seconds: float = 300.0
    model_timeout_seconds: float = 60.0
    # Per-request cap on built-in file_search calls forwarded to OGX as
    # max_tool_calls. Default 1 keeps the production behavior; the eval and
    # production overlays can raise it — models that ask for more searches
    # get their extra calls executed instead of skipped (skipped calls left
    # intermittent degraded evidence in the 2026-12-10 RAG eval leg).
    max_file_search_calls: int = 1
    chat_system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # Services-status probes (GET /api/status); an empty URL skips the probe.
    model_health_url: str = DEFAULT_MODEL_HEALTH_URL
    s4_health_url: str = DEFAULT_S4_HEALTH_URL
    mlflow_base_url: str = ""
    # When enabled, chat requests carry the OGX `guardrails` flag (without it
    # OGX moderates nothing) and the BFF serves the /moderations adapter over
    # the guardrails /v1/checks API.
    guardrails_enabled: bool = False
    # Only set on the private run-owned BFF protected by its NetworkPolicy.
    eval_evidence_enabled: bool = False
    guardrails_base_url: str = DEFAULT_GUARDRAILS_BASE_URL
    guardrails_config_id: str = DEFAULT_GUARDRAILS_CONFIG_ID
    # Chart sets this from serving.modelId's short name; the packaged default
    # matches the guardrails config's main model.
    guardrails_check_model: str = DEFAULT_GUARDRAILS_CHECK_MODEL
    status_timeout_seconds: float = 3.0
    # Probes skip TLS verification by default: cluster-internal endpoints
    # (e.g. the RHOAI MLflow at https://...:8443) serve self-signed
    # certificates and the probe only checks reachability. Set
    # STATUS_TLS_VERIFY=true when every probe URL presents a trusted CA.
    status_tls_verify: bool = False
    cors_origins: str = DEFAULT_CORS_ORIGINS
    # When true the BFF scopes chat sessions to the user identity the
    # oauth-proxy sidecar injects (X-Forwarded-User, trusted only from the
    # sidecar's loopback hop). False keeps the shared anonymous demo path.
    auth_enabled: bool = False
    max_sessions: int = 100
    max_history_messages: int = 20

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def vector_store_configured(self) -> bool:
        """True when the vector store is set by explicit id or by name."""
        return bool(self.ogx_vector_store_id or self.ogx_vector_store_name)
