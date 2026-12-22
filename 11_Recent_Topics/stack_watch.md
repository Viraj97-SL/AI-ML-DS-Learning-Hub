<div align="center">

# 🛠️ Stack Watch: 2025–2026

### Infrastructure and Tooling Movements That Matter

[![Updated](https://img.shields.io/badge/Updated-December%202026-red?style=for-the-badge)](.)

</div>

> **How to read this**: if you're about to build something that depends on a tool or API in this section, check the version and any breaking changes listed. Versions and prices are pinned to what the vendor pages and PyPI showed on **22 December 2026**. Rows marked *(reported)* come from secondary coverage rather than a vendor page — confirm before you depend on them.

---

## What Changed Since June 2026 (Read This First)

| Change | Why it matters for you |
|--------|------------------------|
| **Every major lab shipped a new generation** — Claude 5 family, GPT-6 family, Gemini 4 family | The model names in most tutorials (including older notebooks in this repo) are one or two generations old |
| **1M-token context is now the default tier** across Anthropic, OpenAI and Google flagships | "Stuff it in the context" is viable far more often; retrieval is now a cost/latency decision, not a hard limit |
| **Reasoning is always on** — no separate "reasoning model" line | You steer an *effort* level instead of picking `o3` vs `gpt-4o`, or setting a thinking token budget |
| **Sampling knobs are going away** — `temperature` / `top_p` are rejected or ignored on current reasoning-first models | Code that sets `temperature=0` for determinism needs rewriting; use structured outputs and evals instead |
| **Old model IDs are being shut down** — `gpt-4o` and `gpt-4o-mini` stop on 14 Jan 2027 | See the [migration table](#model-id-migration-table-what-to-change-in-your-code) below |
| **MCP went stateless** (spec `2026-07-28`) and **A2A reached 1.0** and joined MCP under the Agentic AI Foundation | The two agent protocols are now stable, co-governed standards |
| **LangGraph and LangChain are 1.x**; `create_react_agent` is deprecated for `create_agent` | Agent tutorials written against 0.2-era LangGraph need updating |
| **EU AI Act high-risk deadlines moved** to Dec 2027 / Aug 2028 | Compliance timelines in older material are wrong — see the [Trend Tracker](2025_2026_trends.md#regulation-watch-eu-ai-act-december-2026) |

---

## LLM Model Landscape (December 2026)

> Prices are USD per 1M tokens (input / output) at standard rates, from each vendor's own models and pricing pages on 22 Dec 2026. Batch and cached-input discounts are not shown.

### Frontier

| Model | Provider | API ID | Price (in / out) | Context | Best For |
|-------|---------|--------|------------------|---------|----------|
| **Claude Fable 5.2** | Anthropic | `claude-fable-5-2` | $8 / $40 | 1M | Demanding reasoning, long-horizon agentic work |
| **GPT-6.3 Astra** | OpenAI | `gpt-6.3-astra` | $8 / $40 | 1.05M | OpenAI's flagship |
| **Gemini 4 Carbon** | Google | `gemini-4-carbon` | $4 / $20 | 1M | Google's flagship; long-context multimodal |

### Production Workhorse (Best Cost/Performance)

| Model | Provider | API ID | Price (in / out) | Context | Best For |
|-------|---------|--------|------------------|---------|----------|
| **Claude Opus 5.6** | Anthropic | `claude-opus-5-6` | $4 / $20 | 1M | Anthropic's recommended starting point; agentic coding and knowledge work |
| **Claude Sonnet 5.6** | Anthropic | `claude-sonnet-5-6` | $2 / $10 | 1M | Best speed/intelligence balance |
| **GPT-6.2 Sol** | OpenAI | `gpt-6.2-sol` | $2 / $10 | 1.05M | Balance of intelligence and cost |
| **Gemini 4 Neon** | Google | `gemini-4-neon` | $3 / $15 | 1M | Mid-tier Gemini 4 |
| **Gemini Helium / 4 Hydrogen** | Google | `gemini-helium`, `gemini-4-hydrogen` | $1.50 / $7.50 | 1M (Helium) | Lower-cost Gemini 4-generation models |

### Efficient / High-Volume

| Model | Provider | API ID | Price (in / out) | Context | Best For |
|-------|---------|--------|------------------|---------|----------|
| **Claude Haiku 5.5** | Anthropic | `claude-haiku-5-5` | from $0.10 / $0.50 | 1M | Classification, extraction, routing, worker agents |
| **GPT-6 Luna** | OpenAI | `gpt-6-luna` | $0.10 / $0.50 | 1.05M | Cost-sensitive, high-volume tasks |
| **GPT-6.1 Terra** | OpenAI | `gpt-6.1-terra` | $1 / $5 | 1.05M | Fast, efficient general model |
| **Gemini 3.8 Flash** | Google | `gemini-3.8-flash` | $0.75 / $3.75 until 31 Dec 2026, then $1.50 / $7.50 | — | Stable Gemini 3 workhorse |
| **Gemini 3.5 Flash-Lite** | Google | `gemini-3.5-flash-lite` | $0.30 / $2.50 | — | Lowest-cost stable Gemini |

**Sources (check these, not blog round-ups):** [Anthropic models overview](https://platform.claude.com/docs/en/about-claude/models/overview) · [OpenAI models](https://developers.openai.com/api/docs/models) · [Gemini models](https://ai.google.dev/gemini-api/docs/models)

### Open Weight / Self-Hosted

> Third-party leaderboards disagreed on the top open-weight model in December 2026, and several "open" models ship custom licenses. Treat this table as a shortlist to evaluate, and read the model card before you commit.

| Model family | Provider | Notes |
|--------------|---------|-------|
| **DeepSeek V4.x** | DeepSeek | *(reported)* MIT-licensed; commonly picked for agentic coding |
| **Qwen 3.x / Qwen 4** | Alibaba | *(reported)* Apache 2.0 mid-size models are the usual single-GPU pick |
| **Gemma 4** | Google | *(reported)* Usual choice for local and edge hardware |
| **gpt-oss** | OpenAI | *(reported)* Apache 2.0 open-weight reasoning models |
| **Nemotron-Cascade** | NVIDIA | 14B reasoning model trained with cascaded RL; NeurIPS 2026 Best Paper — see [digest](paper_digests/nemotron_cascade.md) |
| **Kimi K3.x** | Moonshot AI | *(reported)* Tops some indexes; custom license — check terms |
| **Mistral Small 4** | Mistral | *(reported)* Apache 2.0, EU-resident option |
| **Llama 4** | Meta | Still widely deployed; Llama license |

**Model routing strategy** (cost-aware, December 2026):
1. Route simple / high-volume tasks → Haiku 5.5, GPT-6 Luna, or Gemini 3.5 Flash-Lite
2. Route standard reasoning → Sonnet 5.6, GPT-6.2 Sol, or Gemini 4 Neon
3. Route long-running agentic coding and knowledge work → Opus 5.6
4. Route the hardest reasoning, or anything your evals show the tier below failing → Fable 5.2, GPT-6.3 Astra, or Gemini 4 Carbon
5. Route sensitive data on-prem → an open-weight model you have evaluated yourself
6. **Turn effort down before you turn the model down** — on current models, a lower effort level is often cheaper and faster than switching tiers

---

## Model ID Migration Table (What to Change in Your Code)

> Step-by-step versions of this table, with before/after code, live in the [Migration Guides](migration_guides/README.md). For the dates behind each change see the [Aug – Dec 2026 timeline](timeline_2026_h2.md).

> If a tutorial, notebook or hackathon starter in this repo (or anywhere else) uses an ID in the left column, this is what the vendor's own deprecation page says.

### OpenAI

| Old ID | Status (22 Dec 2026) | Vendor-named replacement |
|--------|----------------------|--------------------------|
| `gpt-4o`, `gpt-4o-mini` | Deprecated — **shuts down 14 Jan 2027** | `gpt-6-luna` |
| `gpt-3.5-turbo` | Shutdown date 23 Oct 2026 (passed) | `gpt-5.6-terra` named at the time; today use `gpt-6.1-terra` or `gpt-6-luna` |
| `o3-mini` | Shutdown date 23 Oct 2026 (passed) | `gpt-5.6-sol` named at the time; today use `gpt-6.2-sol` |
| `o3` | Shutdown date 11 Dec 2026 (passed) | `gpt-6.2-sol` |
| `text-embedding-3-small`, `text-embedding-3-large` | Still current | — |

Source: [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations)

**GPT-6 gotchas when migrating Chat Completions code:**
- Reasoning is on by default (`gpt-6-luna` defaults to `medium`). Remove `temperature`, `top_p` and `logprobs` unless you set `reasoning_effort="none"`.
- `gpt-6.2-sol` rejects `reasoning_effort="none"`, and tool calling on GPT-6.2 models requires the **Responses API**, not Chat Completions.
- `gpt-6-luna` supports function calling in Chat Completions only with `reasoning_effort="none"`.
- New code should target the Responses API.

### Anthropic

| Old ID | Status (22 Dec 2026) | Vendor-named replacement |
|--------|----------------------|--------------------------|
| `claude-3-5-sonnet-*`, `claude-3-7-sonnet-*`, `claude-3-haiku-*`, `claude-3-5-haiku-*` | Retired | `claude-sonnet-5-6` / `claude-haiku-5-5` |
| `claude-sonnet-4-5` | Retired 30 Nov 2026 | `claude-sonnet-5-6` |
| `claude-opus-4-1` | Retired 5 Aug 2026 | `claude-opus-5-6` |
| `claude-opus-4-5` | Deprecated — retires 22 Jan 2027 | `claude-opus-5-6` |
| `claude-sonnet-4-6`, `claude-opus-4-6`, `claude-haiku-4-5` | Still active, but two generations old | `claude-sonnet-5-6`, `claude-opus-5-6`, `claude-haiku-5-5` |

Source: [Anthropic model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations)

**Claude 5 gotchas when migrating Messages API code:**
- **Don't read `response.content[0].text`.** Thinking is adaptive and on by default, so the first content block may be a thinking block. Loop over the blocks and take the ones with `type == "text"`.
- `thinking={"type": "enabled", "budget_tokens": ...}` returns a 400 error. Use `thinking={"type": "adaptive"}` (or omit it) and steer depth with `output_config={"effort": ...}`.
- Non-default `temperature` / `top_p` / `top_k` are rejected on Claude 4.7 and later. Omit them.
- `max_tokens` now covers thinking **and** answer text together. Tutorial values like `max_tokens=500` can truncate answers — leave headroom.
- Assistant-message prefill is rejected on Claude 4.6 and later. Use structured outputs instead.

### Google

| Old ID | Status (22 Dec 2026) | Routes to |
|--------|----------------------|-----------|
| `gemini-2.5-pro` | Deprecated | `gemini-3.8-flash` |
| `gemini-2.5-flash` | Deprecated | `gemini-3.5-flash-lite` |
| `gemini-4-argon` | Deprecated from 15 Dec 2026 | `gemini-4-carbon` |
| `gemini-1.5-*` | Two generations behind the deprecated 2.5 line — replace | `gemini-3.8-flash` or a Gemini 4 model |

Source: [Gemini models](https://ai.google.dev/gemini-api/docs/models). The current Python SDK is `google-genai` (`from google import genai`); the older `google-generativeai` package used in pre-2026 tutorials is the legacy SDK.

---

## Agent Protocols (2026)

| Protocol | Current version | What changed in 2026 |
|----------|-----------------|----------------------|
| **MCP** (Model Context Protocol) | Spec `2026-07-28` | Stateless core: the `initialize` handshake and `Mcp-Session-Id` header are gone; optional `server/discover`; Tasks and MCP Apps are now versioned extensions; Roots, Sampling and Logging deprecated with a 12-month window — see [digest](paper_digests/mcp.md) |
| **A2A** (Agent2Agent) | `1.0.0` | Stable 1.0; accepted into the Linux Foundation's Agentic AI Foundation (Aug 2026), alongside MCP — see [digest](paper_digests/a2a_protocol.md) |

**Rule of thumb is unchanged**: MCP connects an agent to tools and data; A2A connects an agent to other agents.

---

## Agent Frameworks (December 2026)

> Versions are the latest on PyPI on 22 Dec 2026. Everything below shipped a 1.0 or later during 2025–2026 — the "0.x and breaking weekly" era is over for the main frameworks.

| Framework | PyPI package @ version | Key Feature | Hackathon Fit |
|-----------|------------------------|-------------|--------------|
| **LangGraph** | `langgraph` 1.3.5 | Stateful agent graphs; checkpointers; durable execution. Stability-focused 1.x | ⭐⭐⭐⭐⭐ |
| **LangChain** | `langchain` 1.7.1 | `create_agent` is now the standard high-level agent (replaces LangGraph's deprecated `create_react_agent`) | ⭐⭐⭐⭐ |
| **Claude Agent SDK** | `claude-agent-sdk` 0.2.202 | The agent loop behind Claude Code as a library: tools, subagents, hooks, MCP | ⭐⭐⭐⭐ |
| **OpenAI Agents SDK** | `openai-agents` 0.29.0 | Lightweight agents, handoffs, guardrails, tracing | ⭐⭐⭐⭐ |
| **Google ADK** | `google-adk` 2.17.1 | Agent Development Kit; native A2A support | ⭐⭐⭐⭐ |
| **Microsoft Agent Framework** | `agent-framework` 1.29.0 | Successor to AutoGen and Semantic Kernel — new Microsoft-stack projects should start here, not on AutoGen v0.4 | ⭐⭐⭐⭐ |
| **Pydantic AI** | `pydantic-ai` 2.83.0 | Type-safe agents; excellent for structured outputs | ⭐⭐⭐⭐ |
| **CrewAI** | `crewai` 1.15.54 | Role-based multi-agent; easy to prototype; less flexible | ⭐⭐⭐⭐ |
| **Strands Agents** | `strands-agents` 1.70.0 | Tool-first, AWS-native agents; simple API | ⭐⭐⭐⭐ |
| **MCP Python SDK** | `mcp` 2.4.0 | Reference SDK; speaks spec `2026-07-28` | ⭐⭐⭐⭐⭐ |
| **Magentic-One** | — | Orchestrator + 4 specialist agents; now mainly a reference architecture ([digest](paper_digests/magentic_one.md)) | ⭐⭐⭐ |
| **browser-use** | — | LLM-controlled browser automation | ⭐⭐⭐⭐ |
| **LiveKit Agents** | — | Real-time voice + video agent SDK | ⭐⭐⭐⭐ |

**Recommendation**: Use **LangGraph + MongoDB checkpointer** as the base for stateful agent ideas. If you are committed to one model vendor, that vendor's own SDK (Claude Agent SDK, OpenAI Agents SDK, Google ADK) is now the shortest path to a working agent. Expose tools over **MCP** either way so you can swap frameworks later.

---

## AI Coding Tools (2025–2026)

> AI-assisted development is a primary workflow for AI/ML engineers and an expected skill in job descriptions. This market reshuffled heavily in late 2026 (acquisitions, renames and at least one shutdown were reported), so confirm a tool's current name and pricing on its own site.

| Tool | Key Feature | Notes |
|------|------------|-------|
| **Claude Code (Anthropic)** | Agentic coding in the terminal, desktop app, web and IDE extensions | Subagents, hooks, skills, plugins, MCP servers |
| **OpenAI Codex** | CLI and cloud coding agent | Tracks the newest GPT-6 models |
| **Cursor** | AI-first IDE; Tab completion + parallel background agents | *(reported)* Each agent works in its own worktree and ends in a PR |
| **GitHub Copilot** | IDE assistant plus a cloud coding agent you assign issues to | *(reported)* Moved to usage-based billing in June 2026 |
| **Devin** | Autonomous cloud software-engineering agent | Best for long-horizon, well-scoped tasks |
| **Aider** | Terminal pair programmer; works with any LLM backend | Open source, highly configurable |

**What the skill actually is now**: not "prompting an autocomplete" but *running agents* — writing a clear brief, giving the agent a way to verify its own work (tests, a build, a linter), reviewing diffs, and managing context across long sessions. "Vibe coding" (building mostly through natural-language prompting) remains fine for prototypes and still needs careful review for production.

---

## MongoDB Atlas (2024–2026)

| Feature | Status | Relevance |
|---------|--------|-----------|
| Vector Search GA | 🟢 Production | Core for all RAG ideas |
| Hybrid Search (`$rankFusion`) | 🟢 Production | Dense + sparse fusion in one query |
| Atlas Stream Processing | 🟢 Production | Replaces self-managed Kafka for many use cases |
| Time-Series Collections | 🟢 Production | Sensor data, AIS, market prices — no TTL hacks needed |
| ColPali-Compatible Dense Vectors | 🟢 Production | 128-dim to 4096-dim; works with nomic-embed-text, Voyage |
| Change Streams | 🟢 Production | Real-time event bus for multi-agent coordination |
| GridFS | 🟢 Production | Large artifacts (PDFs, DICOMs, video frames) |
| LangGraph MongoDB Checkpointer | 🟢 Production | Official package: `langgraph-checkpoint-mongodb` |
| Atlas Search (Lucene-based) | 🟢 Production | Full-text search, fuzzy, autocomplete |

**Key tip for hackathons**: Use an M10 cluster. Free M0 has rate limits that will kill a demo. Budget a few dollars for the cluster, it's worth it.

---

## AWS (2024–2026)

| Service | Update | Relevance |
|---------|--------|-----------|
| **Bedrock — Claude 5 family** | Fable 5.2, Opus 5.6, Sonnet 5.6, Haiku 5.5 available; global inference IDs look like `global.anthropic.claude-opus-5-6` | Primary reasoning models for all ideas |
| **Bedrock — Nova models** | Nov 2024 onward | Cost-efficient alternatives for high-volume steps |
| **Strands Agents** | 1.x (`strands-agents`) | Tool-first agent framework from AWS; simpler than LangGraph for AWS-native stacks |
| **AgentCore** | 2025 onward | Managed agent runtime; handles scaling, state and policy. *(reported)* re:Invent 2026 added per-agent cost visibility and third-party guardrails |
| **Bedrock Knowledge Bases** | 🟢 Production | Managed RAG with MongoDB Atlas connector |
| **Bedrock Guardrails** | 🟢 Production | Content filtering, PII detection — use for healthcare/legal ideas |
| **Lambda + EventBridge** | 🟢 Production | Sleep-time consolidation, scheduled agent triggers |
| **Step Functions** | 🟢 Production | Complex multi-step workflows with retry and compensation |

**Key tip**: Bedrock sets its own model lifecycle dates, which can differ from Anthropic's. Check the Bedrock model table for the region you deploy in, and always configure a fallback region.

---

## Retrieval Stack (2024–2026)

| Tool | Version / date | Key Feature | Status |
|------|----------------|-------------|--------|
| **Qwen3-Embedding** (0.6B / 4B / 8B) | 2025 ([arXiv:2506.05176](https://arxiv.org/abs/2506.05176)) | Open-weight embeddings + matching reranker; *(reported)* top open model on retrieval leaderboards in late 2026 | 🟢 Production |
| **BGE-M3** | 2024 | Dense + sparse + multi-vector from one model; the default for multilingual hybrid search | 🟢 Production |
| **Voyage AI** (`voyage-3-large`, `rerank-2.5`) | 2025 | Strong closed embeddings; instruction-following reranker | 🟢 Production |
| **OpenAI `text-embedding-3-*`** | 2024 | Still OpenAI's current embedding models | 🟢 Production |
| **ColPali / ColQwen** | 2024–2026 | Page-level late-interaction visual retrieval; no OCR. Storage cost is the main issue — pooling and compression are active research | 🟢 Production |
| **MongoDB Atlas `$rankFusion`** | 2024 | Hybrid dense + sparse in a single aggregation | 🟢 Production |
| **Qdrant** | client 1.21 | Strong filtering + payload indexing | 🟢 Production |
| **Weaviate** | *(reported)* 1.38 | Multi-modal; disk-based index and built-in MCP server | 🟢 Production |
| **pgvector** | 0.8.x | Postgres extension; the default if you already run Postgres. *(reported)* 0.8.2 was a security release for parallel HNSW builds — stay current | 🟢 Production |
| **RAGAS** | 0.4.4 | RAG evaluation (faithfulness, relevance, context recall) | 🟢 Production |
| **DeepEval** | 4.3.7 | LLM output evaluation suite | 🟢 Production |

**The 2026 retrieval question is "should I retrieve at all?"** With 1M-token context and cheap cached input, small corpora can simply be loaded. Retrieval still wins on cost at volume, freshness, access control and corpora that exceed the window — and *agentic* retrieval (the model decides when and what to search) has largely replaced fixed single-shot pipelines. See [Search-R1](paper_digests/search_r1.md).

---

## LLMOps Tooling (2024–2026)

| Tool | Use Case | Free Tier |
|------|---------|-----------|
| **Langfuse** (5.x) | Open-source tracing, evals, prompt management; OTLP ingest | Yes (self-host) |
| **LangSmith** | Trace LLM calls; debug agent loops; deepest LangChain/LangGraph integration | Yes (limited) |
| **Arize Phoenix** | LLM observability built on OpenTelemetry / OpenInference | Yes (self-host) |
| **Braintrust** | Eval-first platform: datasets, scorers, experiments | Yes (limited) |
| **MLflow 3** | Experiment tracking plus GenAI tracing and evaluation | Yes (open source) |
| **DSPy** (3.x) | Programmatic prompt optimization instead of hand-tuning | Yes (open source) |
| **Helicone** | Proxy-based logging; latency tracking; cost per request | Yes |
| **Guardrails AI** | Schema validation, content filtering | Yes |
| **Instructor / Outlines** | Structured output reliability; grammar-constrained generation | Yes (open source) |
| **RAGAS / DeepEval** | RAG and LLM output evaluation | Yes (open source) |

**Trend**: traces are converging on **OpenTelemetry**. Pick tooling that ingests OTLP so you are not locked into one vendor's SDK.

---

## Fine-Tuning and Serving Tooling (2024–2026)

| Tool | Key Feature | When to Use |
|------|------------|------------|
| **Unsloth** (2026.12) | Fast, low-VRAM LoRA fine-tuning; GRPO support | Any LoRA fine-tuning job |
| **Transformers 5 + TRL** | The standard training stack (Transformers 5.x is a major-version jump — check migration notes for 4.x code) | General fine-tuning |
| **Axolotl** | YAML-configured fine-tuning | Reproducible fine-tuning configs |
| **GRPO / Cascade RL** | RL fine-tuning for reasoning; Cascade RL trains one domain at a time ([digest](paper_digests/nemotron_cascade.md)) | Reasoning-style fine-tuning |
| **DPO** | Direct Preference Optimization; simpler than RLHF | When you have preference data |
| **QLoRA / DoRA** | 4-bit quantized LoRA; weight-decomposed LoRA | Large model fine-tuning with limited GPU |
| **vLLM** (0.35) | High-throughput OpenAI-compatible inference server | Serving open-weight models |
| **KServe / Ray Serve** | Kubernetes-native and Python-native model serving | Multi-model production serving |

---

## Core Python Data Stack (December 2026)

> The classical stack moved too. If you learned pandas before 2026, the first row matters.

| Library | PyPI version | What to know |
|---------|--------------|--------------|
| **pandas** | 3.1.2 | pandas 3 made **Copy-on-Write the default** and added a dedicated string dtype. Chained assignment (`df[mask]["col"] = x`) no longer modifies the original — use `df.loc[mask, "col"] = x` |
| **NumPy** | 2.5.5 | NumPy 2 is the baseline everywhere |
| **scikit-learn** | 1.10.0 | — |
| **Polars** | 2.2.0 | Now past 2.0; the standard fast DataFrame alternative |
| **PyTorch** | 2.16.0 | — |
| **Transformers** | 5.27.1 | Major version 5 |
| **uv** | — | The default way to manage Python versions, environments and dependencies for new projects |

---

## Navigation

| Previous | Home | Next |
|----------|------|------|
| [← Trends](2025_2026_trends.md) | [🏠 README](../README.md) | [Paper Digests →](paper_digests/) |
