"""Docs chunks for tests, copied word for word from data/chunks.jsonl.

Each text, url and heading_path is exactly what the ingest step produced from
the LiteLLM docs, so the tests contain no LiteLLM facts that were made up.
To refresh one, search data/chunks.jsonl for its url.
"""

from __future__ import annotations

DOC_CHUNKS: list[dict] = [
    {
        "id": "adding_provider/generic_guardrail_api#retries",
        "url": "https://docs.litellm.ai/docs/adding_provider/generic_guardrail_api#retries-num_retries",
        "title": "[BETA] Generic Guardrail API - Integrate Without a PR",
        "heading_path": ["[BETA] Generic Guardrail API - Integrate Without a PR",
                         "LiteLLM Configuration", "Retries: num_retries"],
        "text": "- `num_retries` is the number of extra attempts after the first one. "
                "Unset or `0` sends each check once, which is the default. The most allowed is `5`.",
        "source_path": "docs/adding_provider/generic_guardrail_api.md",
    },
    {
        "id": "proxy/caching_redis#connect",
        "url": "https://docs.litellm.ai/docs/proxy/caching_redis#connect-the-proxy-to-redis",
        "title": "Redis and Valkey Cache",
        "heading_path": ["Redis and Valkey Cache", "Connect the proxy to Redis"],
        "text": "Set either `REDIS_URL` or the `REDIS_HOST` in your os environment, to enable caching.",
        "source_path": "docs/proxy/caching_redis.md",
    },
    {
        "id": "providers/gnani#proxy",
        "url": "https://docs.litellm.ai/docs/providers/gnani#litellm-proxy-usage",
        "title": "Gnani",
        "heading_path": ["Gnani", "LiteLLM Proxy Usage"],
        "text": "Save this as `config.yaml`, set `GNANI_API_KEY` and `LITELLM_MASTER_KEY`, "
                "and start the proxy with `litellm --config config.yaml`.",
        "source_path": "docs/providers/gnani.md",
    },
    {
        "id": "mcp_oauth_passthrough#how-it-works",
        "url": "https://docs.litellm.ai/docs/mcp_oauth_passthrough#how-it-works-1",
        "title": "MCP OAuth Passthrough",
        "heading_path": ["MCP OAuth Passthrough", "oauth_delegate", "How It Works"],
        "text": "- The caller admits with a LiteLLM credential in `x-litellm-api-key`.",
        "source_path": "docs/mcp_oauth_passthrough.md",
    },
    {
        "id": "audio_transcription#fallbacks",
        "url": "https://docs.litellm.ai/docs/audio_transcription#fallbacks",
        "title": "/audio/transcriptions",
        "heading_path": ["/audio/transcriptions", "Fallbacks"],
        "text": "You can configure fallbacks for audio transcription to automatically retry "
                "with different models if the primary model fails.",
        "source_path": "docs/audio_transcription.md",
    },
]

RETRIES, REDIS, GNANI, MCP_AUTH, FALLBACKS = DOC_CHUNKS
