"""BFF configuration via environment variables (pydantic-settings)."""

from pydantic_settings import BaseSettings, SettingsConfigDict

# APPENG-7111: the scope sentence is load-bearing — without an explicit
# refusal instruction a 20B model answers off-topic questions (e.g. "best
# hotel in NYC") from parametric knowledge instead of declining.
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
# CPU-path default (llama.cpp llama-server Service); the GPU path overrides
# this with the vLLM/KServe predictor health URL at deploy time.
DEFAULT_MODEL_HEALTH_URL = "http://llama-server:8080/health"
DEFAULT_S4_HEALTH_URL = "http://s4:7480"
DEFAULT_GUARDRAILS_BASE_URL = "http://guardrails:8000"
DEFAULT_GUARDRAILS_CONFIG_ID = "noka"
# Model name sent in /v1/checks requests (see guardrails_client). Packaged
# default: openai/gpt-oss-20b's short name — the chart overrides it with
# GUARDRAILS_CHECK_MODEL derived from serving.modelId, and
# chart/files/guardrails/config.yaml names the same default (pinned
# together by test_guardrails_config.py).
DEFAULT_GUARDRAILS_CHECK_MODEL = "gpt-oss-20b"


class Settings(BaseSettings):
    """Environment-driven settings; field names map 1:1 to env var names."""

    model_config = SettingsConfigDict(extra="ignore")

    ogx_base_url: str = DEFAULT_OGX_BASE_URL
    ogx_responses_path: str = DEFAULT_RESPONSES_PATH
    ogx_model: str = ""
    # The seed job creates the OGX vector store by name; OGX assigns the id
    # (vs_<uuid4>), so the BFF resolves it by name. An explicit id overrides.
    ogx_vector_store_name: str = DEFAULT_VECTOR_STORE_NAME
    ogx_vector_store_id: str = ""
    ogx_api_key: str = ""
    # Per-request token budget (see ogx_client._request_body). OGX derives
    # the completion cap as budget minus prompt tokens, and file-search
    # results inflate RAG prompts past 11k tokens — so this must exceed the
    # largest expected prompt with margin (gpt-oss-20b context: 131072).
    # The CPU demo path (llama-server, 8k ctx) should override this lower
    # via OGX_MAX_OUTPUT_TOKENS.
    ogx_max_output_tokens: int = 32768
    model_timeout_seconds: float = 60.0
    chat_system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # Services-status probes (GET /api/status). Empty mlflow_base_url skips
    # the probe (status "unknown"); empty model/s4 URLs would too.
    model_health_url: str = DEFAULT_MODEL_HEALTH_URL
    s4_health_url: str = DEFAULT_S4_HEALTH_URL
    mlflow_base_url: str = ""
    # NeMo Guardrails chat moderation (APPENG-7101). When enabled, chat
    # requests carry the OGX `guardrails` flag (without it OGX moderates
    # nothing even with a moderation endpoint configured) and the BFF
    # serves the OpenAI-shaped /moderations adapter over the guardrails
    # /v1/checks API.
    guardrails_enabled: bool = False
    guardrails_base_url: str = DEFAULT_GUARDRAILS_BASE_URL
    guardrails_config_id: str = DEFAULT_GUARDRAILS_CONFIG_ID
    # Follows serving.modelId's short name when deployed by the chart
    # (bff.yaml GUARDRAILS_CHECK_MODEL); the packaged default matches the
    # guardrails config's main model.
    guardrails_check_model: str = DEFAULT_GUARDRAILS_CHECK_MODEL
    status_timeout_seconds: float = 3.0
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
