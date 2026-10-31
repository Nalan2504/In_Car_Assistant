# Decisions

<!-- Template:
## Decision: <title> (Week _)
- Options:
- What I measured:
- Result:
- Choice and why:
-->

## Decision: Anthropic only, provider-neutral interface (Week 1)
- Options: (a) two providers now (Anthropic + OpenAI/Gemini); (b) Anthropic only, keep the interface neutral and add a second adapter later.
- What I measured: nothing yet (decision taken on cost and setup effort: one key, one SDK).
- Result: n/a
- Choice and why: (b). One key to manage; the `generate` / `generate_structured` interface hides the SDK, so a second adapter later is a new file, not a rewrite. Week 1 "same request on two providers" and Week 2 provider fallback are deferred in PROGRESS.md. Revisit before the week 4 README, because "provider-agnostic" is a claim on the CV.

## Decision: The wrapper does not send `temperature` to Claude (Week 1)
- Options: (a) expose `temperature` and forward it; (b) leave sampling parameters out of the interface.
- What I measured: read the current Claude API docs. On API version 2026-10-21 and later, a request that sends `temperature`, `top_p` or `top_k` returns a 400 on every model, even at the default value. The current Python SDK no longer accepts them.
- Result: forwarding `temperature` would crash every call on the current SDK.
- Choice and why: (b). Determinism for tool use comes from structured outputs and validation instead. If a second provider that still supports temperature is added, it goes in that adapter's own options, not in the shared interface.

## Decision: Providers are Gemini + NVIDIA (free tiers); Anthropic optional (Week 1) — supersedes "Anthropic only"
- Options: (a) Anthropic only; (b) Gemini + NVIDIA free tiers; (c) Anthropic + one free provider.
- What I measured: read vendor docs and inspected the installed SDKs. `google-genai` 2.34 exposes `models.generate_content` with `response_json_schema`. NVIDIA's hosted endpoint is OpenAI-compatible (`https://integrate.api.nvidia.com/v1`), so the `openai` SDK works. Free-tier numbers are not published as a fixed table (Gemini: see live quota in AI Studio; NVIDIA: build.nvidia.com), so rate limits will be measured, not assumed.
- Result: two real providers cost nothing and satisfy "same request on two providers" and the Week 2 fallback.
- Choice and why: (b). Zero cost while learning, and the free tiers' tight rate limits are a realistic test for the retry/backoff work in Week 2. Anthropic's SDK stays installed so a third adapter is cheap.
- Consequence: `temperature` is still left out of the shared interface (Claude rejects it); revisit per adapter later.

## Decision: Default models per provider (Week 1)
- Options: the 46 Gemini and 85 NVIDIA models that the list endpoints returned.
- What I measured (2026-10-31, one tiny call each, 25-40 s timeout): `gemini-3.5-flash-lite` 1.2 s ok; `gemini-flash-lite-latest` 1.3 s ok; `gemini-3.5-flash` 9.9 s and stopped at MAX_TOKENS (thinking used the budget); `gemini-2.5-flash-lite` 404 "no longer available to new users". NVIDIA `nvidia/nemotron-3.5-bolt-e4b` 0.3 s ok; `nemotron-3.5-lightning-30b-a3b` returned content=None, finish=length (reasoning model); `openai/gpt-oss-20b`, `google/gemma-4-31b-it`, `deepseek-ai/deepseek-v4.1-flash`, `mistralai/mistral-large-4-1t-a52b` timed out at 40 s (the first gpt-oss-20b call took 804 s); 7 other listed models returned 404 and one returned 410.
- Result: a model being listed does not mean it is usable; reasoning models spend the token budget on thinking; large free-tier models can queue for minutes.
- Choice and why: Gemini `gemini-3.5-flash-lite`, NVIDIA `nvidia/nemotron-3.5-bolt-e4b`, both configurable by env var. Both are fast and non-reasoning. Adapters count thinking tokens as output tokens and always set an explicit timeout. Revisit when tool calling (Week 2) needs a stronger model.
