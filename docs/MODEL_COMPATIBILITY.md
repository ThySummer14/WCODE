# Model Compatibility Guide

This document describes provider routing and model-specific handling in the Rust API layer. The implementation source of truth is:

- `rust/crates/api/src/providers/presets.rs`
- `rust/crates/api/src/providers/mod.rs`
- `rust/crates/api/src/providers/openai_compat.rs`

## Overview

`claw` normalizes internal Claude-style messages into one of three provider API formats:

| API format | Wire endpoint | Typical provider presets |
|---|---|---|
| `anthropic` | `/v1/messages` | Anthropic |
| `openai_chat` | `/v1/chat/completions` | OpenAI-compatible, xAI, DashScope, DeepSeek, MiniMax, Moonshot AI |
| `openai_responses` | `/v1/responses` | Custom OpenAI Responses |

The routing rule is provider-prefix first, credential-sniffing second. Prefer explicit model prefixes when multiple credentials are present.

## Built-in Provider Presets

| Provider id | Display name | API format | Auth env | Base URL env | Default base URL | Routing prefixes |
|---|---|---|---|---|---|---|
| `anthropic` | Anthropic | `anthropic` | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | `claude` |
| `openai` | OpenAI-compatible | `openai_chat` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` | `https://api.openai.com/v1` | `openai/`, `gpt-`, `o1`, `o3`, `o4` |
| `xai` | xAI | `openai_chat` | `XAI_API_KEY` | `XAI_BASE_URL` | `https://api.x.ai/v1` | `xai/`, `grok` |
| `dashscope` | Alibaba DashScope | `openai_chat` | `DASHSCOPE_API_KEY` | `DASHSCOPE_BASE_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen/`, `qwen-`, `kimi/`, `kimi-` |
| `deepseek` | DeepSeek | `openai_chat` | `DEEPSEEK_API_KEY` | `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | `deepseek/`, `deepseek-` |
| `minimax` | MiniMax | `openai_chat` | `MINIMAX_API_KEY` | `MINIMAX_BASE_URL` | `https://api.minimaxi.com/v1` | `minimax/`, `minimax-` |
| `moonshot` | Moonshot AI | `openai_chat` | `MOONSHOT_API_KEY` | `MOONSHOT_BASE_URL` | `https://api.moonshot.cn/v1` | `moonshot/`, `moonshot-` |
| `custom-openai-responses` | Custom OpenAI Responses | `openai_responses` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` | `https://api.openai.com/v1` | `openai-responses/`, `responses/` |

Provider prefixes are routing hints only. Prefixes such as `openai/`, `deepseek/`, `minimax/`, `moonshot/`, `responses/`, and `openai-responses/` are stripped before the model id is sent to the provider.

## Model-specific Handling

### Kimi Models (`is_error` Exclusion)

**Affected models:** model ids whose canonical, prefix-stripped name starts with `kimi-`.

**Behavior:** `is_error` is excluded from tool result messages.

**Rationale:** Kimi-compatible endpoints reject the extra `is_error` field in OpenAI-style tool result messages.

**Routing note:** bare `kimi-*` and `kimi/` names currently route through DashScope. Use an explicit `moonshot/` prefix when you want the Moonshot AI endpoint for a Moonshot model id.

### Reasoning Models (Tuning Parameter Stripping)

**Affected models:**

- OpenAI-style reasoning: `o1*`, `o3*`, `o4*`
- xAI reasoning: `grok-3-mini`
- Qwen reasoning: `qwen-qwq*`, `qwq*`
- Any canonical model name containing `thinking`

**Behavior:** these request fields are stripped:

- `temperature`
- `top_p`
- `frequency_penalty`
- `presence_penalty`

**Exception:** `reasoning_effort` is preserved when explicitly set.

### GPT-5-style Models (`max_completion_tokens`)

**Affected models:** canonical model ids starting with `gpt-5`.

**Behavior:** requests use `max_completion_tokens` instead of legacy `max_tokens`.

### Responses API Models

**Affected models:** model ids starting with `responses/` or `openai-responses/`.

**Behavior:** requests are sent to `/v1/responses`, with top-level `instructions`, `input`, `tools`, and Responses-style streaming normalization.

**When to use:** choose this route when the target provider/model expects the OpenAI Responses API rather than Chat Completions. Use the normal `openai/` or `gpt-*` routes for `/v1/chat/completions`.

## Streaming Invariants

The OpenAI-compatible stream normalizer emits Anthropic-style stream events. Current invariants:

- no overlapping thinking/text/tool content blocks
- the current content block is stopped before another block type starts
- split tool-use arguments are emitted before tool-use stop
- duplicate terminal events are harmless
- final usage is emitted once via `message_delta`
- provider request ids are preserved when returned in response headers

## CLI Provider Commands

Inspect built-in provider presets without reading or printing secret values:

```bash
claw providers
claw provider show deepseek --output-format json
```

Activate provider routing by writing the selected model to `.claw/settings.local.json`:

```bash
claw provider activate deepseek --model deepseek/deepseek-chat
```

Run a static provider check without network calls or file writes:

```bash
claw provider test deepseek --model deepseek/deepseek-chat
```

Use `--dry-run` to validate the same provider/model/env-var plan without changing files. Activation writes only the `model` key; credential and base URL values remain environment-managed and are never printed.

## Adding a Provider or Model

1. Add or update a `ProviderPreset` in `presets.rs`.
2. Ensure the preset has a complete closure: id, display name, API format, auth env, base URL env, default base URL, aliases, and prefixes.
3. Add model-specific logic only when the provider requires it.
4. Add or update tests:
   - `cargo test -p api providers::presets`
   - `cargo test -p api providers::openai_compat`
   - `cargo test -p api --test openai_compat_integration`
5. Update `USAGE.md` and this guide.

## Testing

```bash
cd rust
cargo test -p api providers::presets
cargo test -p api providers::openai_compat
cargo test -p api --test openai_compat_integration
cargo clippy -p api --all-targets -- -D warnings
```

*Last updated: 2026-04-26*
