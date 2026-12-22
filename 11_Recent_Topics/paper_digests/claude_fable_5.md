<div align="center">

# 📄 Paper Digest: Claude Fable 5

**Anthropic · June 9, 2026 · Frontier reasoning model**

</div>

---

> **December 2026 update:** Fable 5 has been succeeded twice. The current model is **Claude Fable 5.2** (`claude-fable-5-2`, released 9 Nov 2026, $8 / $40 per million tokens — 20% cheaper than Fable 5). The rest of the family is now **Opus 5.6**, **Sonnet 5.6** and **Haiku 5.5**, all with a 1M-token context window and 128K max output. The original June 2026 digest is kept below for context; the sections marked *(updated)* reflect the current API. See [Stack Watch](../stack_watch.md) for the full table.

## One-Line Summary
Anthropic's newest and most capable model, state-of-the-art on nearly all reasoning benchmarks as of its June 2026 release.

## Why It Matters

The model frontier has converged: GPT-5.5, Gemini 3.1 Pro, and Claude Opus 4.8 are all extraordinary by any historical standard, but the gaps between them on everyday tasks are marginal. Fable 5 re-opens a clear gap on the tasks that matter most for AI engineers: multi-step reasoning, coding at scale, and complex analysis. It arrives just weeks after Claude Opus 4.8 claimed the #1 coding spot (88.6% on SWE-bench Verified), suggesting Anthropic is on an accelerated release cadence.

## Key Capabilities

| Capability | Detail |
|-----------|--------|
| **Reasoning** | State-of-the-art on standard reasoning benchmarks |
| **Coding** | Builds on Opus 4.8's SWE-bench lead; writes and debugs end-to-end |
| **Extended thinking** | Configurable thinking budget for harder problems |
| **Context window** | 200K tokens (standard Claude context) |
| **Multimodal** | Vision, document understanding |
| **Tool use** | Full function calling + computer use |

## Model Family Context (December 2026, *updated*)

| Model | API ID | Price (in / out per MTok) | Best Use |
|-------|--------|---------------------------|---------|
| **Claude Fable 5.2** | `claude-fable-5-2` | $8 / $40 | Demanding reasoning and long-horizon agentic work |
| **Claude Opus 5.6** | `claude-opus-5-6` | $4 / $20 | Anthropic's recommended default: long-running agentic coding and knowledge work |
| **Claude Sonnet 5.6** | `claude-sonnet-5-6` | $2 / $10 | Best combination of speed and intelligence |
| **Claude Haiku 5.5** | `claude-haiku-5-5` | from $0.10 / $0.50 | High-volume, latency-sensitive tasks |

Anthropic's own guidance: start with Opus 5.6 for most workloads, and move up to Fable 5.2 when your evals on Opus 5.6 at higher effort still fall short. Source: [models overview](https://platform.claude.com/docs/en/about-claude/models/overview).

## Model Family Context (June 2026, original)

| Model | Tier | Best Use |
|-------|------|---------|
| **Claude Fable 5** | Frontier | Hardest reasoning, research-grade tasks |
| **Claude Opus 4.8** | High | Production coding agents, complex analysis |
| **Claude Sonnet 4.6** | Mid | Everyday reasoning, most production workloads |
| **Claude Haiku 4.5** | Efficient | High-volume worker agents, classification |

## Practical Guidance for AI Engineers

**When to use Fable 5:**
- Research agents that need to synthesize across long documents with many dependencies
- Code generation for novel architectures where Opus 4.8 struggles to hold context
- Multi-agent orchestration tasks where the planner needs frontier reasoning
- Evaluations that catch regressions introduced by cheaper models

**When NOT to use Fable 5:**
- Standard RAG pipelines where Sonnet 4.6 already hits quality targets
- High-volume classification or extraction (use Haiku 4.5 or Gemini 3.1 Flash-Lite)
- Cost-sensitive demos where the frontier premium is hard to justify

## Thinking and Effort *(updated — the June version of this section was wrong for current models)*

Fable-class models use **adaptive thinking**, and it is always on: Claude decides per request whether to think and for how long. There is no token budget to set.

- `thinking={"type": "enabled", "budget_tokens": ...}` returns a **400 error** on every Fable model. Use `{"type": "adaptive"}` or leave the field out.
- `thinking={"type": "disabled"}` also returns a 400 error on Fable — you cannot turn thinking off.
- Control depth with **effort** (`low`, `medium`, `high`, `xhigh`, `max`). Fable 5.2 defaults to `high`.
- `max_tokens` covers thinking and text **together**, so leave headroom at high effort.
- Thinking text is omitted from responses by default; the response can still start with a thinking block, so never index `content[0]`.
- Non-default `temperature` / `top_p` / `top_k` are rejected.

```python
import anthropic

client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-fable-5-2",
    max_tokens=16000,
    thinking={"type": "adaptive"},
    output_config={"effort": "high"},   # lower this before you downgrade the model
    messages=[{"role": "user", "content": "Find the bug in this scheduling logic: ..."}],
)

# Take the text blocks; do not assume the first block is text.
answer = "".join(block.text for block in response.content if block.type == "text")
print(answer)
print(response.usage.output_tokens)  # includes thinking tokens
```

Source: [adaptive thinking](https://platform.claude.com/docs/en/build-with-claude/thinking/adaptive) · [effort](https://platform.claude.com/docs/en/build-with-claude/effort)

## Competitive Landscape (June 2026, original — see [Stack Watch](../stack_watch.md) for December 2026)

| Model | Reasoning | Coding | Multimodal | Cost |
|-------|-----------|--------|-----------|------|
| Claude Fable 5 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | $$$$ |
| Claude Opus 4.8 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | $$$ |
| GPT-5.5 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | $$$ |
| Gemini 3.1 Pro | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | $$$ |
| o3 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | $$$$ |

## Further Reading

- [Anthropic model documentation](https://platform.claude.com/docs/en/about-claude/models/overview)
- [Claude 4.x release series](https://www.anthropic.com/news)
- [SWE-bench Verified leaderboard](https://www.swebench.com)
- Related: [03_AI_Engineer/advanced/07_reasoning_models.ipynb](../../03_AI_Engineer/advanced/07_reasoning_models.ipynb)
