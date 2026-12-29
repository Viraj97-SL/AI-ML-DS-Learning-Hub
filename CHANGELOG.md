# Changelog

All notable changes to this project will be documented here.

This project follows [Semantic Versioning](https://semver.org/). Format: `## [version] - YYYY-MM`.

---

## [Unreleased]

### Added
- `02_ML_Engineer/advanced/08_distributed_job_processing_and_asynchronous_task_queues_for.ipynb`
- `03_AI_Engineer/intermediate/09_context_window_management_and_compaction_for_long_running_ag.ipynb`
- `03_AI_Engineer/intermediate/11_agentic_workflows_routing_orchestration_and_cost_quality_con.ipynb`
- `03_AI_Engineer/intermediate/10_agent_security_zero_trust_architecture_tool_sandboxing_and_p.ipynb`
- `03_AI_Engineer/intermediate/08_model_context_protocol_mcp_in_practice_building_local_tool_s.ipynb`
- `01_Data_Scientist/advanced/08_computer_vision.ipynb` (was `docs/computer_vision/`)
- `02_ML_Engineer/advanced/07_cloud_ml_platforms.ipynb` (was `docs/mlops_and_production_ml/cloud_ml_platforms/`)
- `01_Data_Scientist/advanced/09_reinforcement_learning_fundamentals_mdps_q_learning_and_poli.ipynb` — Reinforcement Learning Fundamentals: MDPs, Q-Learning, and Policy Gradients
- `03_AI_Engineer/advanced/09_parameter_efficient_fine_tuning_beyond_lora_prefix_tuning_ia.ipynb` — Parameter-Efficient Fine-Tuning Beyond LoRA: Prefix Tuning, (IA)^3, and Multi-Task Adapter Serving
- `02_ML_Engineer/advanced/09_speculative_decoding_and_verification_draft_then_verify_infe.ipynb` — Speculative Decoding and Verification: Draft-Then-Verify Inference Acceleration

### Changed
- `03_AI_Engineer/intermediate/02_langchain_deep_dive.ipynb`: outdated LangChain imports and calls replaced
- The useful parts of six old pages moved into lessons:
  - data quality and observability: `02_ML_Engineer/intermediate/07_mlops_cicd.ipynb`
  - time series: `01_Data_Scientist/advanced/03_time_series.ipynb`
  - software engineering practices: `02_ML_Engineer/beginner/01_python_swe.ipynb`
  - evaluating generative models: `03_AI_Engineer/intermediate/06_ai_evaluation.ipynb`
  - natural language processing: `01_Data_Scientist/advanced/02_nlp_fundamentals.ipynb`
  - bias audit exercise: `01_Data_Scientist/advanced/06_model_interpretability.ipynb`

### Removed
- The `docs/` folder and two other pages outside the track folders: 31 pages, 23 of them only lists of links. The "Advanced Topics" menu on the website went with them.

---

## [3.3.0] - 2026-12

### Added
- `04_Foundations/programming/library_upgrade_guide_2026.md` — before-and-after tables for pandas 3, NumPy 2, scikit-learn 1.10, Matplotlib/seaborn, XGBoost/LightGBM, PyTorch 2.16, Transformers 5 / Datasets 4 / TRL, MLflow 3, FastAPI + Pydantic v2, Airflow 3, Evidently 0.7 and Polars
- `09_Competitions/state_of_competitions_2026.md` — 2026 in competitive ML, with a 2027 playbook
- `07_Resources/papers.md` — "2025–2026" reading list (21 papers, arXiv IDs checked) and conference award links
- `07_Resources/courses.md` — "New and Updated in 2026" table (13 courses)
- `07_Resources/books.md` — 2025–2026 titles and editions
- `00_Overview/salary_guide.md` — "2026 Market Data (Sourced)" section
- "2026 Update" sections on the seven curated `docs/` topic pages
- MkDocs navigation: Recent Topics, Hackathons, Library Upgrade Guide, State of Competitive ML

### Changed
- Data Scientist and ML Engineer notebooks executed against pandas 3.1, NumPy 2.5, scikit-learn 1.10, Matplotlib 3.11, XGBoost 3.5 and LightGBM 4.7; failures fixed (see below)
- MLflow examples: registry stages → aliases (`models:/name@champion`), `artifact_path=` → `name=`
- FastAPI examples: `@app.on_event` → `lifespan`; Pydantic `@validator` → `@field_validator`, `.dict()` → `.model_dump()`
- Airflow examples: Airflow 3 imports (`airflow.sdk`, standard provider), `schedule`, `logical_date`
- Fine-tuning examples: `eval_strategy`, `warmup_steps`, `SFTConfig`, `processing_class`, `dtype`
- PyTorch examples: `torch.amp` in place of `torch.cuda.amp`; TorchScript exercise replaced with `torch.compile` / `torch.export`
- `requirements.txt` — floors raised (`numpy>=2.0`, `pandas>=2.2`, `matplotlib>=3.9`, `seaborn>=0.13`, `scikit-learn>=1.5`, `xgboost>=2.1`, `torch>=2.6`, `transformers>=5.0`, `mlflow>=3.0`)
- `PROGRESS.md` — regenerated from the files that exist, with links
- `09_Competitions/` — platform table corrected (Codabench, Zindi), 2025–2026 landmark competitions added, Kaggle guide notes for 2026

### Fixed
- pandas 3: `freq='H'` → `'h'`; `df[col].fillna(..., inplace=True)` (silently a no-op under Copy-on-Write) → assignment; string-column `.values.reshape` → `.to_frame()`
- Matplotlib 3.11: `boxplot(labels=)` → `tick_labels=`; seaborn palette keyed by the wrong type
- scikit-learn: `TSNE(n_iter=)` → `max_iter=`; XGBoost `early_stopping_rounds` moved from `fit()` to the constructor
- NumPy 2: `np.trapz` → `np.trapezoid`; `timedelta` given a NumPy integer
- `datetime.utcnow()` → `datetime.now(timezone.utc)`

---

## [3.2.0] - 2026-12

### Added
- **New folder** `11_Recent_Topics/migration_guides/` — provider-neutral playbook (`README.md`) and guides for OpenAI GPT-4o → GPT-6, Claude 3.x/4.x → Claude 5, and Gemini → Gemini 4
- `11_Recent_Topics/timeline_2026_h2.md` — dated, sourced timeline of August – December 2026
- `11_Recent_Topics/paper_digests/agent_memory_2026.md` — roundup of five 2026 agent-memory papers (Leto, WikiTrace, IMPRINT, Agentic Memory Management, Always-On Agents)
- `11_Recent_Topics/paper_digests/benchmark_saturation_2026.md` — why SWE-bench Verified stopped ranking models and how to score agents instead
- `05_Hands_On_Labs/notebooks/21_model_migration_regression_eval.ipynb` — regression-testing harness for model swaps; runs offline with stub models
- `03_AI_Engineer/advanced/08_adaptive_thinking_and_effort.ipynb` — effort levels, block-safe parsing, truncation handling, cost of thinking, effort routing
- `11_Recent_Topics/paper_digests/nemotron_cascade.md` — digest of the NeurIPS 2026 Best Paper (cascaded RL for reasoning models)
- `11_Recent_Topics/stack_watch.md` — "What Changed Since June 2026", **Model ID Migration Table** (OpenAI, Anthropic, Google deprecations and API gotchas), Agent Protocols, and Core Python Data Stack sections
- `11_Recent_Topics/2025_2026_trends.md` — trends #32–#39, NeurIPS 2026 award list, and an EU AI Act timeline reflecting the 2026 deadline changes
- `06_Interview_Prep/ai_engineer/README.md` — six late-2026 interview questions (Q11–Q16)
- Model-ID notes at the top of `03_AI_Engineer/README.md` and `05_Hands_On_Labs/README.md`

### Changed
- `11_Recent_Topics/stack_watch.md` — model landscape rewritten for December 2026 (Claude 5, GPT-6, Gemini 4 families) with API IDs and prices from vendor pages; agent framework, retrieval, LLMOps and fine-tuning tables updated to current releases
- `11_Recent_Topics/paper_digests/mcp.md` — updated for the stateless `2026-07-28` specification
- `11_Recent_Topics/paper_digests/a2a_protocol.md` — updated for v1.0.0 and Agentic AI Foundation governance
- `11_Recent_Topics/paper_digests/claude_fable_5.md` — updated for Fable 5.2 and the current family; thinking section rewritten for adaptive thinking and effort
- `03_AI_Engineer/advanced/07_reasoning_models.ipynb` — API functions updated (GPT-6 `reasoning_effort`, Claude adaptive thinking); December 2026 context added
- All Claude code examples (notebooks, READMEs, mini-projects, hackathon starter code) moved to Claude 5 model IDs with current prices
- All OpenAI examples moved off `gpt-4o` / `gpt-4o-mini` (shutdown 14 Jan 2027) to `gpt-6-luna` / `gpt-6.1-terra`: Chat Completions calls pass `reasoning_effort='none'` and use `max_completion_tokens`; LangChain examples pass `reasoning_effort="none"`; tool-calling examples use `gpt-6-luna`; price tables updated; `tiktoken` lookups use `o200k_base`
- `11_Recent_Topics/paper_digests/mcp.md` — server example updated to the v2 Python SDK (`MCPServer`, `Client`)
- `requirements.txt` — `openai>=1.60.0`, `langchain-openai>=1.6.3`, `llama-index>=0.14.0`
- Certification lists in `01_Data_Scientist/`, `02_ML_Engineer/`, `03_AI_Engineer/`, `07_Resources/courses.md` and `08_Career_Guide/resume_guide.md` — retired exams flagged, current alternatives named
- `07_Resources/tools_and_stack.md`, `00_Overview/role_comparison.md` — LLM provider and agent framework tables refreshed

### Fixed
- Claude examples no longer read `response.content[0].text`, which breaks when a thinking block comes first on current models
- Removed retired model IDs from runnable examples (`claude-3-5-sonnet-20241022`, `claude-3-7-sonnet-20250219`, `o3-mini`, `gemini-1.5-pro`)

### Known limitations
- The OpenAI and Claude example migrations follow each vendor's published guidance and pass syntax checks, but were **not executed against live APIs** (no keys in the authoring environment). The two new notebooks were executed offline.
- The later, simulated sections of `03_AI_Engineer/advanced/07_reasoning_models.ipynb` keep their original model names as historical context.
- Tool-calling examples still use Chat Completions; OpenAI's recommended path for GPT-6.2 and later is the Responses API (see the OpenAI migration guide).

---

## [3.1.0] - 2026-08

### Added
- "Certifications Worth Getting" for all three tracks; AI Engineer interview prep on agent guardrails, cost/latency trade-offs and context engineering
- June 2026 model landscape, Claude Fable 5 digest, and new trend rows (#26–#31)

### Fixed
- 37 dead links and the `mkdocs build --strict` configuration error

---

## [3.0.0] - 2026-05

### Added — Hackathons & Recent Topics (Major Expansion)

- `10_Hackathons/README.md` — Hub landing page with 3-theme overview, decision matrix, stack of record (MongoDB Atlas + AWS)
- `10_Hackathons/templates/` — Canonical idea template, 90-second demo script template, judging rubric
- `10_Hackathons/theme_1_prolonged_coordination/` — README + 33 research-grounded hackathon ideas (#1–#33)
- `10_Hackathons/theme_2_multi_agent_collaboration/` — README + 44 ideas (#34–#77) including full A2A protocol coverage
- `10_Hackathons/theme_3_adaptive_retrieval/` — README + 23 ideas (#78–#100) anchored on ColPali, Search-R1, GraphRAG, HippoRAG
- `10_Hackathons/deep_dive_ideas/` — 10 full implementation blueprints (Viral Autopsy, Replicant, Portfall, Tipping Oracle, TruthWeight, ChronoLaw, Ghostwriter Forensics, Exodus Mapper, Protocol Darwin, Carbon Lie Detector)
- `10_Hackathons/deep_dive_ideas/starter_code/` — 4 runnable Python skeletons (ReasoningBank, A2A handshake, ColPali indexing, GraphRAG + HippoRAG PPR)
- `11_Recent_Topics/README.md` — Anchor papers index and usage guide
- `11_Recent_Topics/2025_2026_trends.md` — 25-row trend tracker with maturity ratings and per-role learning guide
- `11_Recent_Topics/stack_watch.md` — MongoDB Atlas, AWS, LLM landscape, retrieval stack, agent frameworks, LLMOps, fine-tuning tooling
- `11_Recent_Topics/paper_digests/` — 12 paper digests: ReasoningBank, MIRIX, Zep, SagaLLM, VIGIL, Magentic-One, A2A Protocol, MCP, ColPali, Search-R1, GraphRAG, HippoRAG

### Changed
- `README.md` — What's New (May 2026) section reflects new 10_Hackathons and 11_Recent_Topics additions
- `README.md` — Paper Digests link updated to point to `11_Recent_Topics/paper_digests/`

---

## [2.0.0] - 2026-03

### Added
- `05_Hands_On_Labs/challenges/` — Community Challenges section with 3 inaugural challenges (Titanic, RAG from scratch, FastAPI + Docker)
- `PROGRESS.md` — Personal progress tracker template for forks
- `CHANGELOG.md` — This file
- Forks and GitHub Actions badge in main README
- Footer navigation links in README (CHANGELOG, PROGRESS, CONTRIBUTING, LICENSE)
- New advanced notebooks: `finetuning_alignment`, `multi_agent`, `safety_guardrails`, `advanced_retrieval` under `03_AI_Engineer/advanced/`
- Interview prep notebooks for ML Engineer and AI Engineer tracks (`06_Interview_Prep/ml_engineer/`, `06_Interview_Prep/ai_engineer/`)
- Statistics foundation notebooks (`04_Foundations/statistics/`)

### Changed
- README badges now point to the correct repo `viraj97-sl/ai-ml-ds-learning-hub`
- Clone URL in `05_Hands_On_Labs/README.md` updated to correct repo name
- Broken `challenges/` link in Hands-On Labs converted to a proper challenges directory

### Fixed
- All `yourusername` and `ai-ml-ds-hub` placeholders replaced with `viraj97-sl` and `ai-ml-ds-learning-hub`

---

## [1.1.0] - 2026-02

### Added
- `03_AI_Engineer/advanced/` track with 4 new notebooks:
  - `finetuning_alignment.ipynb` — RLHF, DPO, Constitutional AI
  - `multi_agent.ipynb` — LangGraph multi-agent orchestration
  - `safety_guardrails.ipynb` — LLM safety, red-teaming, guardrails
  - `advanced_retrieval.ipynb` — HyDE, re-ranking, multi-hop RAG
- `04_Foundations/statistics/` — 5 statistics notebooks (descriptive, probability, hypothesis testing, regression, experimental design)
- `04_Foundations/programming/sql_basics.md` — SQL reference guide

### Changed
- Expanded `07_Resources/` with `datasets.md` listing 50+ practice datasets
- Updated salary data in `00_Overview/salary_guide.md` to 2026 figures

---

## [1.0.0] - 2025-03

### Added
- Initial release of the AI/ML/DS Learning Hub
- Three full career tracks: Data Scientist, ML Engineer, AI Engineer
- `01_Data_Scientist/` — 20 notebooks across beginner, intermediate, and advanced levels
- `02_ML_Engineer/` — 14 notebooks (beginner + intermediate + advanced)
- `03_AI_Engineer/beginner/` — 5 notebooks (LLM APIs, prompt engineering, chatbot, basic RAG, deployment)
- `03_AI_Engineer/intermediate/` — 7 notebooks (advanced RAG, LangChain, vector DBs, agents, LlamaIndex, evals, production)
- `04_Foundations/mathematics/` — 7 mathematics notebooks (linear algebra, calculus, probability)
- `05_Hands_On_Labs/` — 20 standalone lab notebooks + mini-projects for all 3 tracks
- `06_Interview_Prep/data_scientist/` — 20+ Q&As, SQL challenges, coding problems
- `07_Resources/` — Books, courses, papers, communities, tools reference
- `08_Career_Guide/` — Portfolio guide, salary guide, networking guide
- `00_Overview/` — Role comparison, salary data, navigation guide
- GitHub Actions link-checking workflow
- GitHub Codespaces devcontainer configuration
- CONTRIBUTING.md, LICENSE (MIT), requirements.txt, .gitignore

---

*This changelog is maintained by the repo maintainers. Community contributors are credited in the [Contributors section](README.md#-contributors) of the main README.*
