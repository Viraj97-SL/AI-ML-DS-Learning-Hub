<div align="center">

# 🗓️ Timeline: August – December 2026

### What Actually Happened, Dated and Sourced

[![Updated](https://img.shields.io/badge/Updated-December%202026-red?style=for-the-badge)](.)

</div>

> **How this page is built**: every row is a dated event taken from a vendor page, a standards body, a conference blog or an arXiv listing — not from round-up articles. If an event could not be confirmed against a primary source it is not here. For what each change means for your code, follow the links in the last column.

---

## At a Glance

| Month | The one thing to remember |
|-------|---------------------------|
| **August** | A2A joins MCP under one foundation — the agent-protocol question is settled |
| **September** | Claude 5.5 generation arrives; pricing drops a tier |
| **October** | OpenAI announces the end of `gpt-4o`; `o3-mini` and `gpt-3.5-turbo` shut down |
| **November** | Claude Fable 5.2 ships 20% cheaper; a wave of agent-memory and benchmark-validity papers |
| **December** | EU AI Act milestones, NeurIPS 2026 awards, `o3` shuts down, Claude 5.6 generation |

---

## Just Before the Window (context you need)

| Date | Event | Why it matters | More |
|------|-------|----------------|------|
| 24 Jul 2026 | EU **Digital Omnibus on AI** published; in force 27 Jul | Moves the AI Act's high-risk deadlines to Dec 2027 / Aug 2028 | [Trend Tracker](2025_2026_trends.md#regulation-watch-eu-ai-act-december-2026) |
| 28 Jul 2026 | **MCP specification `2026-07-28`** released | Stateless protocol core; the largest change since MCP launched | [MCP digest](paper_digests/mcp.md) |

---

## August 2026

| Date | Event | Why it matters | More |
|------|-------|----------------|------|
| 2 Aug | EU AI Act: general application date for the remaining provisions | Transparency duties start to bite; high-risk duties do **not** (they were deferred) | [Trend Tracker](2025_2026_trends.md#regulation-watch-eu-ai-act-december-2026) |
| 5 Aug | Anthropic retires **Claude Opus 4.1** | Requests to the old ID fail from this date | [Claude migration guide](migration_guides/claude_4x_to_5x.md) |
| 27 Aug | **A2A accepted into the Agentic AI Foundation** (Linux Foundation) as a Growth Stage project | MCP and A2A now share one governance home | [A2A digest](paper_digests/a2a_protocol.md) |

## September 2026

| Date | Event | Why it matters | More |
|------|-------|----------------|------|
| 1 Sep | **Claude Fable 5.1** released | Second Fable release in three months | [Fable digest](paper_digests/claude_fable_5.md) |
| 8 Sep | *SWE-Bench Pro Verified* posted to arXiv | Hardened successor benchmark after SWE-bench Verified saturated | [Benchmark digest](paper_digests/benchmark_saturation_2026.md) |
| 22 Sep | **Claude Opus 5.5** released at $4 / $20 per MTok | Cheaper than the $5 / $25 Opus tier it replaced | [Stack Watch](stack_watch.md) |
| 28 Sep | **Claude Sonnet 5.5** released | — | [Stack Watch](stack_watch.md) |
| 30 Sep | Anthropic announces retirement of **Claude Sonnet 4.5** | Sixty days' notice — the standard deprecation window | [Claude migration guide](migration_guides/claude_4x_to_5x.md) |

## October 2026

| Date | Event | Why it matters | More |
|------|-------|----------------|------|
| 7 Oct | **Claude Haiku 5.5** released, from $0.10 / $0.50 per MTok | A 1M-token-context model at small-model prices | [Stack Watch](stack_watch.md) |
| 14 Oct | OpenAI announces deprecation of **`gpt-4o` and `gpt-4o-mini`** (shutdown 14 Jan 2027) | The most-copied model IDs in tutorials get an end date | [OpenAI migration guide](migration_guides/openai_gpt4o_to_gpt6.md) |
| 23 Oct | OpenAI shutdown date for **`gpt-3.5-turbo`** and **`o3-mini`** | The original "cheap default" and the original "cheap reasoner" are gone | [OpenAI migration guide](migration_guides/openai_gpt4o_to_gpt6.md) |
| 23 Oct | *Agentic Memory Management Is the Next Frontier of Information Retrieval* posted | Frames agent memory as an IR problem | [Agent memory digest](paper_digests/agent_memory_2026.md) |

## November 2026

| Date | Event | Why it matters | More |
|------|-------|----------------|------|
| 3 Nov | *Construct Validity of Coding Benchmarks for LLM-based Agentic Coding Tools* posted | Nine benchmarks audited for what they actually measure | [Benchmark digest](paper_digests/benchmark_saturation_2026.md) |
| 9 Nov | **Claude Fable 5.2** released at $8 / $40 per MTok | 20% cheaper than Fable 5 and 5.1 | [Fable digest](paper_digests/claude_fable_5.md) |
| 10 Nov | *Agent Benchmarks Stop Ranking Before They Run Out of Tasks* and *Don't Just Trust Your Memory* posted | Saturation is a measurement problem; memory can make agents worse | [Benchmark digest](paper_digests/benchmark_saturation_2026.md) · [Memory digest](paper_digests/agent_memory_2026.md) |
| 23 Nov | Anthropic announces retirement of **Claude Opus 4.5** (22 Jan 2027) | — | [Claude migration guide](migration_guides/claude_4x_to_5x.md) |
| 24 Nov | *Leto: Utility-Centric Agent Memory* posted | Judge memory by whether it improves the response, not by fidelity | [Memory digest](paper_digests/agent_memory_2026.md) |
| 30 Nov | **Claude Sonnet 4.5 retired** | — | [Claude migration guide](migration_guides/claude_4x_to_5x.md) |

## December 2026

| Date | Event | Why it matters | More |
|------|-------|----------------|------|
| 2 Dec | EU AI Act: content-marking deadline for generative systems already on the market; new prohibitions apply | First post-Omnibus compliance dates | [Trend Tracker](2025_2026_trends.md#regulation-watch-eu-ai-act-december-2026) |
| 8 Dec | **NeurIPS 2026 Best Paper Awards** announced | Nemotron-Cascade among the winners | [Nemotron-Cascade digest](paper_digests/nemotron_cascade.md) |
| 11 Dec | OpenAI shutdown date for **`o3`** | The last o-series model; reasoning now lives inside the GPT-6 family | [OpenAI migration guide](migration_guides/openai_gpt4o_to_gpt6.md) |
| 15 Dec | Google: **`gemini-4-argon`** deprecated, requests route to `gemini-4-carbon` | Even current-generation IDs get retired within months | [Gemini migration guide](migration_guides/gemini_to_gemini4.md) |
| 18 Dec | *IMPRINT* (conversational memory retrieval) and a visual-document-retrieval survey chapter posted | Rare-token exact matching beats dense retrieval for personal recall | [Memory digest](paper_digests/agent_memory_2026.md) · [ColPali digest](paper_digests/colpali.md) |
| 21 Dec | **Claude Opus 5.6** and **Claude Sonnet 5.6** released | Current Anthropic defaults | [Stack Watch](stack_watch.md) |

## Coming Up

| Date | Event | Action |
|------|-------|--------|
| 31 Dec 2026 | Promotional pricing on `gemini-3.8-flash` and `gemini-3.6-flash` ends; list price doubles from 1 Jan 2027 | Re-check any cost estimate that uses these models |
| 12 Jan 2027 | Gemini 4 cache writes priced at 1.25× the base input rate | Re-check caching economics |
| **14 Jan 2027** | **`gpt-4o` and `gpt-4o-mini` shut down** | Migrate now — see the [OpenAI guide](migration_guides/openai_gpt4o_to_gpt6.md) |
| 22 Jan 2027 | Claude Opus 4.5 retires | Move to `claude-opus-5-6` |
| 2 Aug 2027 | EU AI Act: GPAI models placed on the market before Aug 2025 must comply | — |
| 2 Dec 2027 | EU AI Act: Annex III high-risk obligations apply | — |

---

## Three Patterns Worth Noticing

1. **Release cadence is now measured in weeks.** Anthropic alone shipped seven models between September and December. Treat a model ID as a dependency with a shelf life, not as a constant.
2. **Prices fell while capability rose.** Opus dropped from $5 / $25 to $4 / $20; Fable from $10 / $50 to $8 / $40; small models with 1M-token context cost $0.10 per million input tokens. Cost models built in mid-2026 are already too pessimistic.
3. **The research conversation moved from "can agents do it?" to "can we trust the measurement?"** The most-discussed autumn papers were about benchmark validity and about memory that degrades agents — not about new architectures.

---

## Sources

- Anthropic: [models overview](https://platform.claude.com/docs/en/about-claude/models/overview) · [model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations)
- OpenAI: [deprecations](https://developers.openai.com/api/docs/deprecations)
- Google: [Gemini models](https://ai.google.dev/gemini-api/docs/models)
- Protocols: [MCP 2026-07-28](https://blog.modelcontextprotocol.io/posts/2026-07-28/) · [A2A specification](https://a2a-protocol.org/latest/specification/)
- Regulation: [EU AI Act implementation timeline](https://artificialintelligenceact.eu/implementation-timeline/)
- Research: [NeurIPS 2026 awards](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/) and the arXiv listings linked from each digest

Claude release dates are derived from Anthropic's published retirement commitments (each model's "not sooner than" date is one year after release).

---

## Navigation

| Previous | Home | Next |
|----------|------|------|
| [← Stack Watch](stack_watch.md) | [🏠 11_Recent_Topics](README.md) | [Migration Guides →](migration_guides/README.md) |
