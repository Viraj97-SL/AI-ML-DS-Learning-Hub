# Anthropic: Claude 3.x / 4.x → Claude 5

> **Sources:** Anthropic [models overview](https://platform.claude.com/docs/en/about-claude/models/overview), [model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) and [adaptive thinking](https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking), read December 2026.

---

## The Claude 5 Family (December 2026)

| Model | API ID | Price per MTok (in / out) | Use it for |
|-------|--------|---------------------------|------------|
| Claude Fable 5.2 | `claude-fable-5-2` | $8 / $40 | Hardest problems; long autonomous work |
| Claude Opus 5.6 | `claude-opus-5-6` | $4 / $20 | Anthropic's suggested starting point for most workloads |
| Claude Sonnet 5.6 | `claude-sonnet-5-6` | $2 / $10 | High-volume production work |
| Claude Haiku 5.5 | `claude-haiku-5-5` | from $0.10 / $0.50 | Classification, extraction, sub-agents |

All four: 1M-token context, 128K maximum output.

## What Replaces What

| Old ID | Status | Move to |
|--------|--------|---------|
| `claude-3-5-sonnet-*` | Retired 28 Oct 2025 | `claude-sonnet-5-6` |
| `claude-3-7-sonnet-*`, `claude-3-5-haiku-*` | Retired 19 Feb 2026 | `claude-sonnet-5-6` / `claude-haiku-5-5` |
| `claude-sonnet-4-*` (4.0), `claude-opus-4-*` (4.0) | Retired 15 Jun 2026 | `claude-sonnet-5-6` / `claude-opus-5-6` |
| `claude-opus-4-1-*` | Retired 5 Aug 2026 | `claude-opus-5-6` |
| `claude-sonnet-4-5-*` | Retired 30 Nov 2026 | `claude-sonnet-5-6` |
| `claude-opus-4-5-*` | Deprecated; retires **22 Jan 2027** | `claude-opus-5-6` |
| `claude-sonnet-4-6`, `claude-opus-4-6`, `claude-haiku-4-5` | Still active | Migrate when convenient |

Requests to a retired ID fail — they are not silently redirected.

---

## The Five Things That Break

### 1. Thinking budgets are gone — thinking is adaptive

```python
# Before (Claude 3.7 / 4.x) — returns HTTP 400 on Claude 5
thinking={"type": "enabled", "budget_tokens": 8000}

# After
response = client.messages.create(
    model="claude-opus-5-6",
    max_tokens=16000,
    thinking={"type": "adaptive"},
    output_config={"effort": "high"},
    messages=[{"role": "user", "content": "..."}],
)
```

- Effort levels: `low`, `medium`, `high`, `xhigh`, `max`.
- On Fable, Opus 5.5+ and Sonnet 5.5+, thinking is **always on**. `thinking={"type": "disabled"}` returns 400 on Fable 5.x, Opus 5.6 and Sonnet 5.6 — use `effort: "low"` when you want speed.

### 2. `content[0].text` is no longer safe

The first content block may be a thinking block. Select by type:

```python
answer = "".join(block.text for block in response.content if block.type == "text")
```

### 3. Thinking text is omitted by default

Claude 5 models return thinking blocks with an empty `thinking` field unless you ask for a summary:

```python
thinking={"type": "adaptive", "display": "summarized"}
```

You are billed for the full thinking either way. Read `response.usage.output_tokens_details.thinking_tokens` to see how much.

### 4. `max_tokens` covers thinking **and** the answer

A `max_tokens=500` that was fine on Claude 3.5 can now stop mid-thought and return no text. Give generous headroom (several thousand tokens) and check `response.stop_reason == "max_tokens"`.

### 5. Sampling parameters and prefill are rejected

- Non-default `temperature`, `top_p`, `top_k` are rejected on Claude Opus 4.7 and later. Remove them; steer with instructions and effort instead.
- Prefilling the assistant turn is rejected on Claude 4.6 and later. Use structured outputs or state the required format in the prompt.

---

## A Safe Wrapper

```python
import anthropic

client = anthropic.Anthropic()


def ask_claude(prompt: str, *, model: str = "claude-sonnet-5-6",
               effort: str = "medium", max_tokens: int = 8000) -> str:
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "max_tokens":
        raise RuntimeError("Output truncated — raise max_tokens or lower effort")
    return "".join(b.text for b in response.content if b.type == "text")
```

## Prompt Changes Worth Making

- **Tone down emphasis.** Claude 5 models follow instructions closely; "CRITICAL / MUST / NEVER" written for older models now causes over-application.
- **Say why.** One sentence of reasoning behind a rule generalises better than the bare rule.
- **Re-test tool descriptions.** Vague descriptions matter more when the model decides for itself how hard to think.

## Checklist

- [ ] No retired model IDs in code, config, notebooks or price tables
- [ ] No `budget_tokens`; thinking is `adaptive` with an explicit effort
- [ ] No `content[0].text`
- [ ] No `temperature` / `top_p` / `top_k`, no assistant prefill
- [ ] `max_tokens` reviewed; truncation handled
- [ ] Price tables updated (Sonnet is $2 / $10, not $3 / $15)
- [ ] Golden-set regression run recorded ([lab 21](../../05_Hands_On_Labs/notebooks/21_model_migration_regression_eval.ipynb))

Go deeper: [Adaptive Thinking and Effort notebook](../../03_AI_Engineer/advanced/08_adaptive_thinking_and_effort.ipynb) · [Claude Fable 5 digest](../paper_digests/claude_fable_5.md)

---

## Navigation

| Previous | Home | Next |
|----------|------|------|
| [← OpenAI guide](openai_gpt4o_to_gpt6.md) | [🏠 11_Recent_Topics](../README.md) | [Gemini guide →](gemini_to_gemini4.md) |
