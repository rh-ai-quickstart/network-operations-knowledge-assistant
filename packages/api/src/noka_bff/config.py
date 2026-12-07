"""BFF configuration via environment variables (pydantic-settings)."""

from common.s4 import DEFAULT_S4_ENDPOINT
from pydantic_settings import BaseSettings, SettingsConfigDict

# The scope/refusal sentence is load-bearing: without it the model answers
# off-topic questions from parametric knowledge instead of declining.
DEFAULT_SYSTEM_PROMPT = (
    "You are a network operations knowledge assistant for mobile-operator NOC "
    "engineers. Answer only operational questions about alarm triage, "
    "IP/transport troubleshooting, RAN operations, 5G/EPC core networks, and "
    "escalation and vendor coordination using the retrieved context. If a "
    "question is outside network operations (for example travel, food, "
    "entertainment, finance, medicine, or general chat), politely decline and "
    "ask the user to rephrase around network-operations topics — never answer "
    "it from general knowledge. Ground every claim in the retrieved documents "
    "and cite them. If the answer is not in the retrieved context, say so "
    "plainly instead of guessing."
)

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
    # How long a name-resolved vector-store id stays cached. A re-seed
    # recreates the store under a new vs_<uuid>; without expiry (or a 404
    # invalidation on /search) the BFF would serve the stale id until a
    # restart.
    ogx_vector_store_ttl_seconds: float = 300.0
    model_timeout_seconds: float = 60.0
    chat_system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # Services-status probes (GET /api/status); an empty URL skips the probe.
    model_health_url: str = DEFAULT_MODEL_HEALTH_URL
    s4_health_url: str = DEFAULT_S4_HEALTH_URL
    mlflow_base_url: str = ""
    # When enabled, chat requests carry the OGX `guardrails` flag (without it
    # OGX moderates nothing) and the BFF serves the /moderations adapter over
    # the guardrails /v1/checks API.
    guardrails_enabled: bool = False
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
    max_sessions: int = 100
    max_history_messages: int = 20

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def vector_store_configured(self) -> bool:
        """True when the vector store is set by explicit id or by name."""
        return bool(self.ogx_vector_store_id or self.ogx_vector_store_name)
