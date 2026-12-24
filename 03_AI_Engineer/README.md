# AI Engineer Learning Track

> **"Build intelligent products that millions of people use every day."**

AI Engineers build AI-powered applications and systems using Large Language Models (LLMs) and other foundation models. This is the fastest-growing engineering specialty of 2024–2026, and the barrier to entry is lower than you might think.

---

> **Model IDs (updated 22 December 2026):** Examples in this track use current model IDs — Claude 5 (`claude-sonnet-5-6`, `claude-haiku-5-5`, …) and GPT-6 (`gpt-6-luna`, `gpt-6.1-terra`). OpenAI Chat Completions calls pass `reasoning_effort='none'` so that `temperature` and tool calling keep behaving the way the lessons describe. The OpenAI changes follow OpenAI's published migration guidance but **were not executed against the live API** — if a cell fails, start with the [migration guides](../11_Recent_Topics/migration_guides/README.md) and please open an issue.

---

## Track Overview

```
PHASE 1: LLM Foundations (1-2 months)
    Python → LLM APIs → Prompt Engineering → RAG Basics
         ↓
PHASE 2: Core AI Engineering (2-3 months)
    RAG Systems → LangChain → Agents → Vector Databases
         ↓
PHASE 3: Advanced AI Systems (3-5 months)
    Fine-tuning → Multi-agent → Evals → Production AI
         ↓
PHASE 4: Expert (Ongoing)
    Alignment → Research → Open Source Contributions
```

---

## Prerequisites

- [ ] Python proficiency (functions, classes, async/await basics)
- [ ] Basic understanding of REST APIs
- [ ] Git basics (clone, commit, push)
- [ ] API key from OpenAI or Anthropic (free tier is fine)

> **Good news:** This is the most accessible of the three tracks for Python developers. You can build real AI apps within your first week!

---

## What Makes AI Engineering Different

| Traditional Software | AI Engineering |
|---------------------|---------------|
| Deterministic output | Probabilistic / non-deterministic output |
| Unit testable | Requires custom evaluation frameworks |
| Bug = code error | Bug = prompt issue, model hallucination, context problem |
| Deploy once, stable | Models drift, need continuous evaluation |
| Clear correctness | "Good enough" is often the standard |

---

## Skills You Will Build

| Category | Skills |
|----------|--------|
| LLM APIs | OpenAI, Anthropic Claude, Google Gemini, Mistral, open-source |
| Frameworks | LangChain / LangGraph 1.x, LlamaIndex, CrewAI, vendor agent SDKs (Claude Agent SDK, OpenAI Agents SDK, Google ADK) |
| Vector Databases | Chroma, Pinecone, Weaviate, Qdrant, pgvector |
| Embeddings | OpenAI Embeddings, SentenceTransformers |
| Prompt Engineering | Zero-shot, few-shot, CoT, ReAct, meta-prompting |
| RAG | Naive RAG → Advanced RAG → GraphRAG |
| Agents | Tool use, function calling, agent frameworks |
| Fine-tuning | LoRA, QLoRA, DPO, RLHF basics |
| Evaluation | RAGAS, DeepEval, LangSmith, custom evals |
| Deployment | FastAPI, Modal, Hugging Face Spaces, Streamlit |
| Observability | LangSmith, Arize Phoenix, Helicone |
| Responsible AI | Bias detection, Fairness metrics, Explainability (XAI), Guardrails, Constitutional AI |

---

## Beginner Phase — LLM Foundations

**Goal:** Call LLM APIs confidently, understand prompt engineering, and build your first AI app.

**Duration:** 1-2 months (8-12 hrs/week)

| Week | Topic | Resource | Project |
|------|-------|----------|---------|
| 1 | LLM fundamentals & APIs (OpenAI, Claude, Gemini) | [LLM APIs Guide](beginner/01_llm_apis.ipynb) | Call 3 different LLM APIs |
| 2-3 | Prompt Engineering fundamentals | [Prompt Eng Guide](beginner/02_prompt_engineering.ipynb) | Improve a bad prompt |
| 4 | Chatbot with memory | [Chatbot Guide](beginner/03_chatbot_with_memory.ipynb) | Multi-turn chatbot |
| 5-6 | Basic RAG pipeline | [RAG Basics](beginner/04_basic_rag.ipynb) | Q&A over your own docs |
| 7-8 | Deploy AI App (Streamlit + cloud) | [Deployment Guide](beginner/05_deploy_ai_app.ipynb) | Streamlit app + deploy |

**[→ Start Beginner Phase](beginner/)**

---

## Intermediate Phase — Core AI Engineering

**Goal:** Build production-quality RAG systems, understand agents, and deploy AI features.

**Duration:** 2-3 months (10-15 hrs/week)

| Week | Topic | Resource | Project |
|------|-------|----------|---------|
| 1-2 | LangChain deep dive | [LangChain Guide](intermediate/02_langchain_deep_dive.ipynb) | Build a chain |
| 3-4 | Advanced RAG techniques | [Advanced RAG](intermediate/01_advanced_rag.ipynb) | Hybrid search + reranking |
| 5-6 | Vector databases | [Vector DB Guide](intermediate/03_vector_databases.ipynb) | Build semantic search |
| 7-8 | AI Agents | [Agents Guide](intermediate/04_ai_agents.ipynb) | Build tool-using agent |
| 9-10 | Function calling & tool use | [Tool Use Guide](intermediate/05_function_calling.ipynb) | Agent with 5+ tools |
| 11-12 | LlamaIndex | [LlamaIndex Guide](intermediate/05_llamaindex.ipynb) | Complex document QA |
| 13-14 | AI Evaluation | [Eval Guide](intermediate/06_ai_evaluation.ipynb) | Build eval suite |
| 15-16 | Production AI Systems | [Production Guide](intermediate/07_production_ai.ipynb) | Prod-ready AI service |
| Extra | Model Context Protocol (MCP) | [MCP Guide](intermediate/08_model_context_protocol_mcp_in_practice_building_local_tool_s.ipynb) | Build a local tool server and client |
| Extra | Context Compaction for Agents | [Context Compaction Guide](intermediate/09_context_window_management_and_compaction_for_long_running_ag.ipynb) | Keep a long-running agent inside a token budget |
| Extra | Agent Security | [Agent Security Guide](intermediate/10_agent_security_zero_trust_architecture_tool_sandboxing_and_p.ipynb) | Add policy checks and approvals to agent tools |
| Extra | Agentic Workflows | [Agentic Workflows Guide](intermediate/11_agentic_workflows_routing_orchestration_and_cost_quality_con.ipynb) | Compare three workflow designs on cost and coverage |

**[→ Start Intermediate Phase](intermediate/)**

---

## Advanced Phase — Expert AI Systems

**Goal:** Fine-tune LLMs, build multi-agent systems, and design production-grade AI architectures.

**Duration:** 3-5 months (12-15 hrs/week)

| Week | Topic | Resource | Project |
|------|-------|----------|---------|
| 1-3 | LLM Fine-tuning (LoRA/QLoRA + Alignment) | [Fine-tuning Guide](advanced/01_llm_finetuning_alignment.ipynb) | Fine-tune Llama 3 |
| 4-6 | Multi-agent systems | [Multi-agent Guide](advanced/02_multi_agent_systems.ipynb) | Research + report agent |
| 7-9 | Advanced Retrieval techniques | [Advanced Retrieval](advanced/04_advanced_retrieval.ipynb) | Multi-strategy retrieval |
| 10-12 | AI Ethics, Safety & Guardrails | [Ethics & Safety Guide](advanced/03_safety_guardrails.ipynb) | Implement a responsible AI toolkit (bias detection, guardrails) |
| 13-15 | GraphRAG & Knowledge Graphs | [GraphRAG Guide](advanced/05_graphrag.ipynb) | Knowledge graph RAG |
| 16-18 | Custom LLM Evaluation | [Advanced Evals](advanced/06_advanced_evals.ipynb) | Custom eval framework |
| 18 | Reasoning Control and Model Migration | [Adaptive Thinking and Effort](advanced/08_adaptive_thinking_and_effort.ipynb) · [Migration Regression Lab](../05_Hands_On_Labs/notebooks/21_model_migration_regression_eval.ipynb) | Effort router + release gate |
| 19-21 | AI Product Case Studies | Case Studies (find and analyze 3 public post-mortems) | Analyze + present |
| Extra | Reasoning Models | [Reasoning Models Guide](advanced/07_reasoning_models.ipynb) | Build a router that picks a reasoning or a standard model |
| — | Parameter-Efficient Fine-Tuning Beyond LoRA: Prefix Tuning, (IA)^3, and Multi-Task Adapter Serving | [Parameter-Efficient Fine-Tuning Beyond LoRA: Prefix Tuning, (IA)^3, and Multi-Task Adapter Serving](advanced/09_parameter_efficient_fine_tuning_beyond_lora_prefix_tuning_ia.ipynb) | — |

**[→ Start Advanced Phase](advanced/)**

---

## Projects

### Beginner Projects
- [ ] AI Chatbot with memory (OpenAI / Claude API)
- [ ] Document Q&A System (basic RAG)
- [ ] AI Writing Assistant (prompt engineering showcase)
- [ ] YouTube Transcript Summarizer

### Intermediate Projects
- [ ] Personal Knowledge Base with RAG (your notes → searchable AI)
- [ ] AI Research Assistant Agent (searches web + summarizes)
- [ ] Multi-model AI API Gateway (route to different models)
- [ ] Code Review Bot (GitHub Actions + LLM)

### Advanced Projects
- [ ] Fine-tuned LLM for a specific domain (legal, medical, etc.)
- [ ] Multi-agent research system (LangGraph / CrewAI / a vendor agent SDK)
- [ ] AI-powered SaaS product (idea → full product)
- [ ] Custom Evaluation Framework for LLM outputs

**[→ See All Projects](projects/)**

---

## Key Concepts You Must Understand

### The AI Engineering Stack

```
┌──────────────────────────────────────────────────┐
│              AI Application Layer                 │
│  (Streamlit / FastAPI / Next.js / Slack bot)     │
├──────────────────────────────────────────────────┤
│              Orchestration Layer                  │
│  (LangChain / LlamaIndex / AutoGen / CrewAI)     │
├──────────────────────────────────────────────────┤
│              Memory & Storage Layer               │
│  (Vector DB / SQL / Redis / Knowledge Graph)     │
├──────────────────────────────────────────────────┤
│                 LLM Layer                         │
│  (OpenAI / Claude / Gemini / Llama / Mistral)   │
├──────────────────────────────────────────────────┤
│             Evaluation & Monitoring               │
│  (RAGAS / LangSmith / Arize / DeepEval)         │
└──────────────────────────────────────────────────┘
```

### RAG Architecture
```
User Query
    ↓
Query Embedding
    ↓
Vector Similarity Search (Vector DB)
    ↓
Retrieved Chunks (Top-K)
    ↓
[Query + Context] → LLM
    ↓
Answer
```

### Agent Loop (ReAct Pattern)
```
Thought → Action → Observation → Thought → ... → Final Answer
```

---

## Skills Checklist

### Beginner Level
- [ ] Can call OpenAI and Anthropic APIs
- [ ] Understand tokens, context windows, temperature
- [ ] Can write effective prompts (zero-shot, few-shot, system prompts)
- [ ] Built a basic chatbot with conversation history
- [ ] Can build a basic RAG pipeline
- [ ] Deployed one AI app (Streamlit, Hugging Face Spaces, etc.)

### Intermediate Level
- [ ] Built a production-quality RAG system with hybrid search
- [ ] Built an AI agent that uses tools (web search, calculator, code execution)
- [ ] Understand chunking strategies for RAG
- [ ] Can evaluate RAG systems (faithfulness, relevance, completeness)
- [ ] Know when to use LangChain vs LlamaIndex vs raw API calls
- [ ] Can handle streaming responses in a web app

### Advanced Level
- [ ] Fine-tuned an open-source LLM with LoRA
- [ ] Built and orchestrated a multi-agent system
- [ ] Designed and ran a comprehensive LLM evaluation suite
- [ ] Understand alignment basics (RLHF, DPO, Constitutional AI)
- [ ] Can architect a production AI system with monitoring + guardrails
- [ ] Can implement basic bias detection and fairness evaluation for a model
- [ ] Contributed to an AI open-source project

---

## Recommended Resources

### Courses (Mostly Free)
| Course | Provider | Duration |
|--------|----------|----------|
| Neural Networks: Zero to Hero | Andrej Karpathy (YouTube) | 20 hrs |
| Prompt Engineering for Developers | DeepLearning.AI | 1-2 hrs |
| LangChain for LLM Apps | DeepLearning.AI | 1-2 hrs |
| Building RAG Agents with LLMs | NVIDIA DLI | 8 hrs |
| Generative AI for Beginners | Microsoft (GitHub) | 18 lessons |
| LangChain Academy | LangChain | Self-paced |
| Hugging Face NLP Course | Hugging Face | Self-paced |

### Certifications Worth Getting
- IBM AI Engineering Professional Certificate (Coursera) — RAG, agents, LangChain end-to-end
- IBM RAG and Agentic AI Professional Certificate (Coursera)
- AWS Certified AI Practitioner
- AWS Certified Machine Learning Engineer — Associate (if you deploy on AWS)
- ~~Microsoft Certified: Azure AI Engineer Associate (AI-102)~~ — **retired**; check [Microsoft Learn credentials](https://learn.microsoft.com/en-us/credentials/) for the current AI engineering exam before you book anything

### Essential Reading (Free)
| Resource | Link |
|----------|------|
| Prompt Engineering Guide | [dair-ai/Prompt-Engineering-Guide](https://github.com/dair-ai/Prompt-Engineering-Guide) |
| OpenAI Cookbook | [openai/openai-cookbook](https://github.com/openai/openai-cookbook) |
| LangChain Docs | [python.langchain.com](https://python.langchain.com) |
| RAGAS Paper | [arXiv: 2309.15217](https://arxiv.org/abs/2309.15217) |
| Attention Is All You Need | [arXiv: 1706.03762](https://arxiv.org/abs/1706.03762) |

### AI Ethics & Responsible AI
| Resource | Link |
|----------|------|
| Responsible AI Knowledge Base (GitHub) | [alexandrainst/responsible-ai](https://github.com/alexandrainst/responsible-ai) |
| Google Research on Responsible AI | [research.google/teams/responsible-ai](https://research.google/teams/responsible-ai) |
| AI Ethics: A Practical Guide for Responsible Use | [SBS Cyber](https://sbscyber.com/blog/ai-ethics-guide) |
| AI Ethics in Practice: Bias Detection & Fairness | [DEV Community](https://dev.to/paul_robertson_e844997d2b/ai-ethics-in-practice-building-responsible-ai-applications-with-bias-detection-and-fairness-testing-7ga) |
| Actionable AI Ethics | [Kaggle Notebook](https://www.kaggle.com/code/luckypen/actionable-ai-ethics) |
| MIT Course: Ethics and Risks of AI | [MIT Professional Education](https://professional.mit.edu/course-catalog/ethics-and-risks-ai-building-responsible-ai-machine-learning-and-gpts) |
| Skillsoft Course: AI Risk Management | [Skillsoft](https://www.skillsoft.com/channel/artificial-intelligence-ai-b30e6050-b5a3-11e7-9235-e7f6f925afa4) |
| Google Cloud: Responsible AI for Digital Leaders | [YouTube](https://www.youtube.com/watch?v=IpTlWtWs-f8) |
| Google Cloud: Applying AI Principles | [YouTube](https://www.youtube.com/watch?v=zBxozOJRbJ0) |
| Course: How to Use AI Responsibly in Business | [YouTube](https://www.youtube.com/watch?v=xKy9SyaQDN8) |
| Building Responsible AI Systems | [YouTube](https://www.youtube.com/watch?v=E9m17DkSkyQ) |
| Microsoft Responsible AI - Accountability | [YouTube](https://www.youtube.com/watch?v=5BQ2RE9kqvA) |
| Paper: Against Explainable AI in Law | [arXiv: 2608.07452v1](http://arxiv.org/abs/2608.07452v1) |

### Key Papers Every AI Engineer Should Read
1. "Attention Is All You Need" (Transformer architecture)
2. "Language Models are Few-Shot Learners" (GPT-3)
3. "RLHF: Learning to summarize from human feedback"
4. "Constitutional AI: Harmlessness from AI Feedback"
5. "Retrieval-Augmented Generation for Knowledge-Intensive NLP"
6. "LoRA: Low-Rank Adaptation of Large Language Models"

---

*Back to: [Main README](../README.md) | [Role Comparison](../00_Overview/role_comparison.md)*
