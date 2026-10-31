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
