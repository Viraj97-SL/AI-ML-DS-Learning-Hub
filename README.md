<div align="center">

# The Complete AI/ML/Data Science Learning Hub

### Your definitive roadmap from zero to career-ready - for Data Scientists, ML Engineers & AI Engineers

[![Stars](https://img.shields.io/github/stars/viraj97-sl/ai-ml-ds-learning-hub?style=for-the-badge&logo=github&color=FFD700)](https://github.com/viraj97-sl/ai-ml-ds-learning-hub)
[![Forks](https://img.shields.io/github/forks/viraj97-sl/ai-ml-ds-learning-hub?style=for-the-badge&logo=github&color=blue)](https://github.com/viraj97-sl/ai-ml-ds-learning-hub/fork)
[![GitHub Actions](https://img.shields.io/github/actions/workflow/status/viraj97-sl/ai-ml-ds-learning-hub/check-links.yml?style=for-the-badge&label=Link+Check)](https://github.com/viraj97-sl/ai-ml-ds-learning-hub/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=for-the-badge)](CONTRIBUTING.md)
[![Last Updated](https://img.shields.io/badge/Last%20Updated-December%202026-blue.svg?style=for-the-badge)](.)
[![Beginner Friendly](https://img.shields.io/badge/Beginner-Friendly-orange.svg?style=for-the-badge)](00_Overview/how_to_use.md)

<br/>

> **"The best time to start was yesterday. The second best time is now."**

<br/>

**3 Career Tracks** | **100+ Curated Resources** | **50+ Hands-On Projects** | **100 Hackathon Ideas** | **10 Deep Dive Blueprints** | **16 Paper Digests** | **3 Migration Guides**

</div>

---

## What's New (December 2026)

> Every major lab shipped a new model generation in the second half of 2026, and several model IDs used in older tutorials have been shut down. This update brings the hub in line with that.

| Addition | Description |
|----------|-------------|
| **🆕 AI Engineer: four agent lessons** | [Model Context Protocol](03_AI_Engineer/intermediate/08_model_context_protocol_mcp_in_practice_building_local_tool_s.ipynb), [context compaction](03_AI_Engineer/intermediate/09_context_window_management_and_compaction_for_long_running_ag.ipynb), [agent security](03_AI_Engineer/intermediate/10_agent_security_zero_trust_architecture_tool_sandboxing_and_p.ipynb) and [agentic workflows](03_AI_Engineer/intermediate/11_agentic_workflows_routing_orchestration_and_cost_quality_con.ipynb). They run offline, without an API key. |
| **🆕 ML Engineer: two lessons** | [Job queues for ML systems](02_ML_Engineer/advanced/08_distributed_job_processing_and_asynchronous_task_queues_for.ipynb) and [cloud ML platforms](02_ML_Engineer/advanced/07_cloud_ml_platforms.ipynb). |
| **🆕 Data Scientist: two lessons** | [Reinforcement learning](01_Data_Scientist/advanced/09_reinforcement_learning_fundamentals_mdps_q_learning_and_poli.ipynb) and [computer vision](01_Data_Scientist/advanced/08_computer_vision.ipynb). |
| **LangChain lesson repaired** | [LangChain Deep Dive](03_AI_Engineer/intermediate/02_langchain_deep_dive.ipynb) no longer uses outdated imports and calls. |
| **December 2026 model landscape** | [Stack Watch](11_Recent_Topics/stack_watch.md) rewritten with the Claude 5, GPT-6 and Gemini 4 families — API IDs, prices and context windows taken from the vendors' own pages. |
| **Model ID migration table** | [What to change in your code](11_Recent_Topics/stack_watch.md#model-id-migration-table-what-to-change-in-your-code): shutdown dates and replacements for `gpt-4o`, `o3`, Claude 3.x/4.x and Gemini 2.5, plus the API gotchas (adaptive thinking, effort levels, removed `temperature`). |
| **🆕 Migration Guides (new folder)** | [11_Recent_Topics/migration_guides/](11_Recent_Topics/migration_guides/) — a provider-neutral migration playbook plus step-by-step guides for [OpenAI GPT-4o → GPT-6](11_Recent_Topics/migration_guides/openai_gpt4o_to_gpt6.md), [Claude 3.x/4.x → Claude 5](11_Recent_Topics/migration_guides/claude_4x_to_5x.md) and [Gemini → Gemini 4](11_Recent_Topics/migration_guides/gemini_to_gemini4.md). |
| **🆕 Timeline: August – December 2026** | [A dated, sourced record](11_Recent_Topics/timeline_2026_h2.md) of every model release, shutdown, protocol and regulatory milestone since the last update, with upcoming deadlines. |
| **🆕 Two new notebooks** | [Model Migration Regression Testing](05_Hands_On_Labs/notebooks/21_model_migration_regression_eval.ipynb) (golden set, old-vs-new comparison, release gate — runs offline, no API key) and [Adaptive Thinking and Effort Control](03_AI_Engineer/advanced/08_adaptive_thinking_and_effort.ipynb). |
| **Tutorial code brought forward** | Claude **and OpenAI** examples across the AI Engineer track, labs and mini-projects now use current model IDs (Claude 5, GPT-6), safe response parsing and current prices. OpenAI changes follow the vendor's migration guidance but were not run against the live API — see the note in the [AI Engineer track](03_AI_Engineer/README.md). |
| **Agent protocols** | [MCP digest](11_Recent_Topics/paper_digests/mcp.md) updated for the stateless `2026-07-28` spec; [A2A digest](11_Recent_Topics/paper_digests/a2a_protocol.md) updated for v1.0 and the Agentic AI Foundation. |
| **Three new paper digests** | [Agent Memory in Late 2026](11_Recent_Topics/paper_digests/agent_memory_2026.md) (five papers), [Benchmark Saturation](11_Recent_Topics/paper_digests/benchmark_saturation_2026.md) (why coding-agent leaderboards stopped ranking), and [Nemotron-Cascade](11_Recent_Topics/paper_digests/nemotron_cascade.md) — the NeurIPS 2026 Best Paper on cascaded RL for reasoning models — plus the full [NeurIPS 2026 award list](11_Recent_Topics/2025_2026_trends.md). |
| **Trend Tracker: 31 → 39 topics** | Adaptive thinking and effort, stateless MCP, benchmark saturation, model deprecation as an engineering concern, and an **EU AI Act timeline** reflecting the 2026 deadline changes. |
| **Framework and library versions** | Agent frameworks (LangGraph/LangChain 1.x, vendor agent SDKs, Microsoft Agent Framework), retrieval, LLMOps and the core data stack (pandas 3, Polars 2, Transformers 5) pinned to December 2026 releases. |
| **Certifications corrected** | Retired exams flagged across all tracks (AWS ML Specialty, Azure AI-102 and DP-100) with current alternatives. |
| **🆕 Library Upgrade Guide** | [Before-and-after fixes](04_Foundations/programming/library_upgrade_guide_2026.md) for pandas 3, NumPy 2, scikit-learn 1.10, PyTorch 2.16, Transformers 5, MLflow 3, Airflow 3, Pydantic v2 and more — for running any 2023–2025 tutorial on today's releases. |
| **Data Scientist and ML Engineer tracks re-run** | The notebooks in both tracks were executed against pandas 3.1, NumPy 2.5 and scikit-learn 1.10, and everything that broke was fixed — including pandas 3 changes that fail *silently* (`df[col].fillna(..., inplace=True)` no longer updates the DataFrame). MLflow, FastAPI, Airflow and fine-tuning examples moved to current APIs. |
| **🆕 State of Competitive ML 2026** | [What changed this year](09_Competitions/state_of_competitions_2026.md): coding agents in winning solutions, the first ARC Prize Grand Prize, AIMO's closure, Kaggle platform changes, what winners actually use, and a 2027 playbook. |
| **Salary guide with sourced 2026 data** | [Salary Guide](00_Overview/salary_guide.md) now leads with figures from Levels.fyi, Robert Half, BLS and Stack Overflow, each linked, and separates them from indicative ranges. |
| **Books, courses, papers** | [Books](07_Resources/books.md) (2025–2026 editions), [Courses](07_Resources/courses.md) (13 new or updated in 2026) and [Papers](07_Resources/papers.md) (a 2025–2026 reading list with award winners). |
| **Progress tracker rebuilt** | [PROGRESS.md](PROGRESS.md) now links to every notebook that actually exists — the old checklist listed file names that had drifted from the repo. |
| **AI Engineer interview prep** | Six new [late-2026 questions](06_Interview_Prep/ai_engineer/): model migration, stateless MCP, "is RAG dead with 1M context?", benchmark validity, effort vs. model tier. |

## What's New (August 2026)

| Addition | Description |
|----------|-------------|
| **Certifications, all 3 tracks** | Expanded/added "Certifications Worth Getting" for [Data Scientist](01_Data_Scientist/README.md), [ML Engineer](02_ML_Engineer/README.md) (AWS ML Engineer Associate, NVIDIA DLI), and [AI Engineer](03_AI_Engineer/README.md) (IBM AI Engineering + RAG/Agentic AI certs, AWS AI Practitioner, Azure AI Engineer Associate) — the AIE track had none before. |
| **AI Engineer interview prep, deepened** | New [agent guardrails/failure-mode](06_Interview_Prep/ai_engineer/) and cost-latency-tradeoff questions, plus a **Context Engineering** primer distinguishing it from prompt engineering. |
| **Context Engineering trend** | Added to the [Trend Tracker](11_Recent_Topics/2025_2026_trends.md) as a distinct, production-ready practice from prompt engineering — context window budgeting, retrieve-vs-summarize-vs-truncate, context rot. |
| **All links repaired** | Fixed 37 broken links (dead external resources, mis-depth relative paths, renamed notebooks) and the `mkdocs build --strict` config error blocking GitHub Pages deploys — both CI checks are green again. |

## What's New (May 2026)

| Addition | Description |
|----------|-------------|
| [10_Hackathons/](10_Hackathons/) | **100 research-grounded hackathon ideas** across 3 themes (Prolonged Coordination, Multi-Agent Collaboration, Adaptive Retrieval). All anchored on MongoDB Atlas + AWS Bedrock. |
| [Deep Dive Blueprints](10_Hackathons/deep_dive_ideas/) | **10 full implementation blueprints** with architecture diagrams, MongoDB schemas, 90-second demo scripts, and runnable Python starter code. Includes Viral Autopsy, Portfall, Carbon Lie Detector, and 7 more. |
| [Starter Code](10_Hackathons/deep_dive_ideas/starter_code/) | **4 runnable Python skeletons**: ReasoningBank (LangGraph + MongoDB), A2A handshake, ColPali indexing pipeline, GraphRAG + HippoRAG PPR. |
| [11_Recent_Topics/](11_Recent_Topics/) | **2025–2026 Trend Tracker** (25 hot topics with maturity ratings), **Stack Watch** (MongoDB, AWS Bedrock, 13 LLM models), and **12 paper digests**. |
| [Paper Digests](11_Recent_Topics/paper_digests/) | 5-minute digests of the 12 most hackathon-relevant papers: ReasoningBank, Zep, SagaLLM, A2A, MCP, ColPali, Search-R1, GraphRAG, HippoRAG, and more. |
| [09_Competitions/](09_Competitions/) | Full competitive ML guide: Kaggle deep-dive, platform comparison, winning strategies, 20 landmark competitions. |

---

## Why This Repo?

The internet is full of scattered tutorials. This repo is different:

- **Structured pathways** - not random links, but a curated journey from beginner to expert
- **Role-specific** - tailored tracks for 3 distinct, high-demand careers
- **Hands-on first** - learn by building real projects, not just watching videos
- **Industry-aligned** - skills and stacks that companies actually hire for (2025-2026)
- **Free** - 95% of resources linked are free or open-source
- **Updated weekly** - [RepoSentinel](https://github.com/viraj97-sl/reposentinel) proposes lessons, and a person reviews each one before it is added

---

## Who Is This For?

| You Are | You Should Go To |
|---------|-----------------|
| Curious beginner, no CS background | [Start Here →](00_Overview/how_to_use.md) |
| CS student exploring career options | [Role Comparison →](00_Overview/role_comparison.md) |
| Want a visual step-by-step roadmap | [Learning Roadmaps →](00_Overview/learning_roadmaps.md) |
| Aspiring Data Scientist | [DS Track →](01_Data_Scientist/) |
| Aspiring ML Engineer | [MLE Track →](02_ML_Engineer/) |
| Aspiring AI Engineer | [AIE Track →](03_AI_Engineer/) |
| Preparing for interviews | [Interview Prep →](06_Interview_Prep/) |
| Looking for projects to build | [Hands-On Labs →](05_Hands_On_Labs/) |
| Preparing for Kaggle / competitions | [Competitions →](09_Competitions/) |
| Brainstorming for a Hackathon | [Hackathons →](10_Hackathons/) |
| Want the bleeding-edge trends | [Recent Topics →](11_Recent_Topics/) |
| Negotiating a salary | [Salary Guide →](00_Overview/salary_guide.md) |



## The Three Pillars

~~~
┌─────────────────────────────────────────────────────────────────────┐
│                                                                     │
│   DATA SCIENTIST          ML ENGINEER           AI ENGINEER         │
│   ─────────────           ───────────           ───────────         │
│                                                                     │
│   "What does            "How do we              "How do we          │
│    the data say?"        build & ship           build products      │
│                          ML systems?"           with AI?"           │
│                                                                     │
│   Statistics +           Software Eng +         LLMs + APIs +       │
│   ML + Insights          MLOps + Scale          Agents + UX         │
│                                                                     │
│   [Explore →]            [Explore →]            [Explore →]         │
└─────────────────────────────────────────────────────────────────────┘

~~~~
> Not sure which to choose? Read the [in-depth comparison →](00_Overview/role_comparison.md)



## Learning Tracks

### Track 1: Data Scientist
**"Turn data into decisions"**

| Phase | Topics | Duration (self-paced) |
|-------|--------|----------------------|
| [Beginner](01_Data_Scientist/beginner/) | Python, SQL, Statistics, EDA | 2-3 months |
| [Intermediate](01_Data_Scientist/intermediate/) | ML Algorithms, Feature Engineering, Visualization | 3-4 months |
| [Advanced](01_Data_Scientist/advanced/) | Deep Learning, NLP, Computer Vision, Time Series, A/B Testing, Reinforcement Learning | 4-6 months |
| [Projects](01_Data_Scientist/projects/) | End-to-end capstone projects | Ongoing |

**[→ Start Data Scientist Track](01_Data_Scientist/README.md)**

---

### Track 2: ML Engineer
**"Build systems that learn at scale"**

| Phase | Topics | Duration (self-paced) |
|-------|--------|----------------------|
| [Beginner](02_ML_Engineer/beginner/) | Python, Git, Docker, ML Basics | 2-3 months |
| [Intermediate](02_ML_Engineer/intermediate/) | MLflow, Feature Stores, Model APIs | 3-4 months |
| [Advanced](02_ML_Engineer/advanced/) | Kubernetes, Distributed Training, LLM Fine-tuning, Cloud ML, Job Queues | 4-6 months |
| [Projects](02_ML_Engineer/projects/) | Production ML pipelines | Ongoing |

**[→ Start ML Engineer Track](02_ML_Engineer/README.md)**

---

### Track 3: AI Engineer
**"Build intelligent products with AI"**

| Phase | Topics | Duration (self-paced) |
|-------|--------|----------------------|
| [Beginner](03_AI_Engineer/beginner/) | Python, APIs, Prompt Engineering | 1-2 months |
| [Intermediate](03_AI_Engineer/intermediate/) | RAG, LangChain, Vector DBs, Agents, MCP, Agent Security | 2-3 months |
| [Advanced](03_AI_Engineer/advanced/) | Fine-tuning, Multi-agent systems, Evals | 3-5 months |
| [Projects](03_AI_Engineer/projects/) | AI-powered apps & agents | Ongoing |

**[→ Start AI Engineer Track](03_AI_Engineer/README.md)**

---

## Shared Foundations

Before diving into any track, build these foundations:

- **[Mathematics & Statistics](04_Foundations/mathematics/)** - Linear algebra, calculus, probability
- **[Python Programming](04_Foundations/programming/)** - From syntax to software engineering, plus the [2026 Library Upgrade Guide](04_Foundations/programming/library_upgrade_guide_2026.md)
- **[Statistics for DS/ML](04_Foundations/statistics/)** - Hypothesis testing, distributions, Bayesian thinking

> Not sure where you fit? Check the [Learning Roadmaps →](00_Overview/learning_roadmaps.md) for Mermaid flowcharts with time estimates for each track.

---

## Hackathons & Competitions

Theory needs practice. We provide comprehensive guides for both competitive ML and rapid-prototyping events:

**Hackathon Ideas Hub — 100 ideas, 3 themes, 10 blueprints:**

| Theme | Focus | Ideas | Key Stack |
|-------|-------|-------|-----------|
| [Theme 1: Prolonged Coordination](10_Hackathons/theme_1_prolonged_coordination/) | Durable agents surviving weeks/months | 33 ideas | LangGraph + MongoDB checkpointer + EventBridge |
| [Theme 2: Multi-Agent Collaboration](10_Hackathons/theme_2_multi_agent_collaboration/) | A2A protocol, EVINCE debate, agent swarms | 44 ideas | A2A + MongoDB Change Streams + Bedrock |
| [Theme 3: Adaptive Retrieval](10_Hackathons/theme_3_adaptive_retrieval/) | Self-improving RAG with bandit routing | 23 ideas | ColPali + HippoRAG + Voyage rerank-2.5 |

- **[10 Deep Dive Blueprints](10_Hackathons/deep_dive_ideas/)** — Full architecture, MongoDB schemas, 90-second demo scripts, build order, judging rubric alignment
- **[Starter Code](10_Hackathons/deep_dive_ideas/starter_code/)** — 4 runnable Python skeletons to get to a working demo in < 2 hours
- **[Competitions Overview](09_Competitions/)** — Kaggle deep-dive, platform comparison, winning strategies with code, and the [State of Competitive ML 2026](09_Competitions/state_of_competitions_2026.md)

---

## Hands-On Labs

> Learning by doing is 10x more effective than passive consumption.

- **[Interactive Notebooks](05_Hands_On_Labs/notebooks/)** - Jupyter notebooks with exercises and solutions
- **[Mini-Projects](05_Hands_On_Labs/mini_projects/)** - 1-3 day projects to cement concepts
- **[Capstone Projects](01_Data_Scientist/projects/)** - Portfolio-worthy end-to-end projects

---

## Recent Topics & Trends

Keep up with the bleeding edge. AI/ML moves fast, and this section tracks what is actually viable for production vs. what is still in the lab.

- **[2025–2026 Trend Tracker](11_Recent_Topics/2025_2026_trends.md)** - 39 topics with maturity ratings: adaptive reasoning, agent protocols, SLMs, LLMOps, regulation.
- **[Stack Watch](11_Recent_Topics/stack_watch.md)** - Current models, prices, frameworks and tooling, with a model ID migration table.
- **[Timeline: Aug – Dec 2026](11_Recent_Topics/timeline_2026_h2.md)** - What shipped, what shut down, and what is due next, by date.
- **[Migration Guides](11_Recent_Topics/migration_guides/)** - Move working code off retired OpenAI, Claude and Gemini models.
- **[Paper Digests](11_Recent_Topics/paper_digests/)** - 16 digests: ReasoningBank, A2A, MCP, ColPali, GraphRAG, Nemotron-Cascade, agent memory, benchmark saturation, and more.

---

## 🤖 RepoSentinel: The Weekly Lesson Builder

**[RepoSentinel](https://github.com/viraj97-sl/reposentinel)** helps to keep this hub current. Once a week it proposes one lesson:

1. **Choose:** it maps the existing lessons and picks a missing topic, or improves the lesson that already covers it.
2. **Research:** it reads full sources from the web and arXiv, and keeps only claims that it can quote from them.
3. **Write and review:** it writes a complete notebook, and a separate reviewer checks what the lesson promises against its code.
4. **Test:** GitHub Actions runs the notebook. If some cells need an API key, the pull request says so.
5. **Propose:** it opens one pull request. **A person reads it and decides whether to merge it.**

Found a mistake in a lesson? Please [open an issue](https://github.com/viraj97-sl/ai-ml-ds-learning-hub/issues).

---

## Career Resources

- **[Salary Guide 2025/2026](00_Overview/salary_guide.md)** — Compensation by role, level, location
- **[Interview Prep](06_Interview_Prep/)** — 200+ questions with answers by role
- **[Portfolio Guide](08_Career_Guide/portfolio_guide.md)** — How to stand out to hiring managers
- **[Resume Templates](08_Career_Guide/resume_guide.md)** — ATS-friendly templates per role
- **[Networking Guide](08_Career_Guide/networking_guide.md)** — How to land the job without applying blindly

---

## Curated Resources

- **[Books](07_Resources/books.md)** — The definitive reading list (free PDFs where available)
- **[Courses](07_Resources/courses.md)** — Best free and paid courses ranked
- **[Research Papers](07_Resources/papers.md)** — Landmark papers every practitioner should read
- **[Datasets](07_Resources/datasets.md)** — 50+ datasets for practice projects
- **[Tools & Stack](07_Resources/tools_and_stack.md)** — The modern AI/ML/DS toolbox
- **[Communities](07_Resources/communities.md)** — Discord, Slack, forums, and Meetups

---

## Progress Tracker

Use the skill badge system to track your journey:

| Badge | Level | Criteria |
|-------|-------|----------|
| Novice | Just starting | Completed beginner section + 1 project |
| Practitioner | Building skills | Completed intermediate + 3 projects |
| Professional | Job-ready | Completed advanced + portfolio + interview ready |
| Expert | Senior-level | Contributing to open source, mentoring others |

> **Tip:** Fork this repo and check off completed items in each section's README!

---

## How to Use This Repo

1. **Read** the [Role Comparison](00_Overview/role_comparison.md) to pick your track
2. **Follow** the roadmap for your chosen track (beginner → intermediate → advanced)
3. **Build** at least one project per phase — add them to your GitHub
4. **Practice** with interview prep questions as you go
5. **Contribute** your learnings back (see [Contributing](CONTRIBUTING.md))

---

## Contributing

This is a living document. Contributions are warmly welcomed alongside RepoSentinel's weekly lessons!

- Found a broken link? Open an issue.
- Have a better resource? Submit a PR.
- Want to add a project? See [contributing guide](CONTRIBUTING.md).

---

## License

MIT License - free to use, share, and build upon with attribution.

---

<div align="center">

**If this repo helped you, please give it a ⭐ - it helps others find it!**

---

## 💖 Contributors

A massive thank you to everyone who has contributed to this learning hub! 

<a href="https://github.com/viraj97-sl/ai-ml-ds-learning-hub/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=viraj97-sl/ai-ml-ds-learning-hub&v=1" alt="Contributors list"/>
</a>

Made with passion for the learning community | Updated December 2026

---

[CHANGELOG](CHANGELOG.md) · [PROGRESS TRACKER](PROGRESS.md) · [CONTRIBUTING](CONTRIBUTING.md) · [LICENSE](LICENSE)

</div>