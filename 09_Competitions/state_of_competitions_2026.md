<div align="center">

# State of Competitive ML — 2026

### What changed this year, and how to compete in 2027

</div>

---

> **How this page is sourced.** Kaggle's own pages do not render for automated readers, so most facts here come from organisers' sites (ARC Prize, AIMO Prize), Google's and NVIDIA's blogs, the NeurIPS blog and the independent [ML Contests annual report](https://mlcontests.com/state-of-machine-learning-competitions-2025). Where a detail could only be seen in a search preview it is marked *(reported)*. Read in December 2026.

---

## The Five Shifts

| # | Shift | What it means for you |
|---|-------|-----------------------|
| 1 | **Coding agents entered the winner's circle** | A 2026 Playground win was built by a human directing three LLM coding agents through 850 experiments |
| 2 | **Reasoning benchmarks started falling** | ARC Prize awarded its first-ever Grand Prize; the AIMO Prize closed because open models reached the target |
| 3 | **Open-weight models dominate LLM tracks** | Winners run small open models locally inside agentic harnesses, not frontier APIs |
| 4 | **Competitions are turning into evaluations** | Kaggle launched community benchmarks, a game arena and self-serve hackathons; many featured events now award no medals |
| 5 | **Tabular is still GBDT — with new company** | Gradient-boosted trees remain the workhorse; tabular foundation models have begun to appear in winning stacks |

---

## 1. Coding Agents Can Win — With a Human Driving

**Playground Series S6E3 (March 2026, telecom churn, AUC).** The winning entry, described on [NVIDIA's developer blog](https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/), used three LLMs as human-directed coding agents. Together they wrote more than 600,000 lines of code and ran 850 experiments; the final model was a four-level stack of 150 models (GBDTs and neural networks).

What to take from it:

- The *strategy* was still human: validation design, what to try next, when to stop.
- Agents changed the **breadth** of search — hundreds of experiments instead of dozens.
- A trustworthy cross-validation setup matters more than ever. With 850 experiments, a leaky validation scheme will find 850 ways to fool you.

For balance: the ML Contests report on 2025 found **no published evidence of fully autonomous agents succeeding in live competitions**. The 2026 result is human-plus-agent, not agent alone.

## 2. ARC Prize 2026: the First Grand Prize

Results were published on 4 December 2026 ([analysis](https://arcprize.org/blog/arc-prize-2026-results-analysis) · [competition page](https://arcprize.org/competitions/2026)).

**ARC-AGI-2 track** — 3,543 teams

| Rank | Team | Private score |
|------|------|---------------|
| 1 | Yi-Chia Chen @ Fields Model | 91.25% |
| 2 | Tufa Labs | 90.0% |
| 3 | I have an overfitting problem | 87.2% |
| 4 | okiek | 85.6% |

Four teams passed the 85% threshold; the Grand Prize went to the top entry. The winning design: **two agents write and test solutions independently, and a third compares their answers.**

**ARC-AGI-3 track** (interactive games, launched March 2026) — 4,923 teams. Tufa Labs won at 72.56%; the Grand Prize for this track went unclaimed. Their approach had an LLM write Python in a REPL and **build its own emulator of the game to test plans before spending a move**. Milestone winners earlier in the year ran open models in the 27–31B range.

ARC-AGI-4 is targeted for early 2027, and 2026 was the last year of the ARC-AGI-1/2 format.

**Lesson:** independent solvers plus a verifier, and "simulate before you act", are now proven competition patterns — the same patterns covered in the [agent digests](../11_Recent_Topics/paper_digests/README.md).

## 3. AIMO: a Prize That Ended Because It Was Met

- **AIMO Progress Prize 3** winners were announced on 24 June 2026. Most strong entries built on shared notebooks around one open-weight model, `gpt-oss-120b` ([announcement](https://aimoprize.com/updates/2026-06-24-aimo-3-winners-announced)).
- On **16 September 2026** the organisers [closed the AIMO Prize](https://aimoprize.com/updates/2026-09-16-update-on-xtx-markets-ai-philanthropy): there will be no Grand Prize round and no AIMO 4. Their stated reasons were that scores had clustered on a single base model and notebook, and that open-weight models now reach perfect IMO scores. Over its life the prize drew more than 8,000 participants and awarded over $1.6M.

**Lesson:** when everyone forks the same public notebook, a leaderboard stops measuring skill. Look for competitions where your own modelling decisions can still move the score. (The same problem at benchmark scale: [Benchmark Saturation digest](../11_Recent_Topics/paper_digests/benchmark_saturation_2026.md).)

## 4. Kaggle Became an Evaluation Platform Too

| Date | Change | Source |
|------|--------|--------|
| 14 Jan 2026 | **Community Benchmarks** and the `kaggle-benchmarks` SDK, with free quota-limited access to several vendors' models | [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/kaggle-community-benchmarks/) |
| 2 Feb 2026 | **Game Arena** added Werewolf and heads-up poker | [Google blog](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/kaggle-game-arena-updates/) |
| 19 Mar 2026 | **Community Hackathons**: self-serve, free to host, prizes up to $10K, judged on write-ups | [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-kaggle-community-hackathons/) |
| 4 Jun 2026 | Benchmarks can be built locally through the Kaggle CLI | [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/build-kaggle--benchmarks-locally/) |
| 15 Sep 2026 | P100 GPU retired; the free GPU is now T4 ×2 *(reported)* | third-party summary |

A third-party count of the year to November 2026 found 26 Featured competitions, of which 10 awarded no medals — mostly hackathon and write-up tracks. **If you are chasing progression medals, check a competition's medal status before investing weeks in it.**

## 5. What the Winners Actually Use

From the [ML Contests report](https://mlcontests.com/state-of-machine-learning-competitions-2025) on 390+ competitions across 30+ platforms (over $16M in prizes):

| Area | Finding |
|------|---------|
| Core stack | NumPy and pandas in almost every win; PyTorch 44 wins to TensorFlow's 1 |
| Tabular | XGBoost and LightGBM level at 14 wins each, CatBoost 8; AutoGluon in 2; **TabPFN's first appearance** (as features for GBDTs) |
| Text | Qwen-family open models in almost all winning text solutions; only one BERT-style winner |
| Serving / tuning | vLLM in 4 wins, Unsloth in 3 |
| Vision and audio | Transformers outnumbered CNNs for the first time; Whisper won 4 of 5 speech competitions |
| Compute | H100 overtook A100 as the most-used GPU — yet **most wins would cost under $100** of on-demand compute |
| Teams | More than half of winners competed solo |

## 6. Where to Compete Now

| Platform | 2026 status |
|----------|-------------|
| **Kaggle** | Largest by far: 68 competitions and $3.67M in the ML Contests count |
| **Tianchi** | Second by count (51) |
| **Codabench** | Home of academic competitions; **CodaLab is being retired in its favour** |
| **Zindi** | Active (28 competitions in the count) |
| **DrivenData** | Few but well-funded social-impact competitions |
| **AIcrowd** | Quiet at year end, with occasional research challenges |
| **Hugging Face Competitions** | Dormant |
| **Numerai** | Weekly tournament continues |
| **NeurIPS competition track** | [16 competitions in 2026](https://blog.neurips.cc/2026/07/28/neurips-2026-competitions-announced/), each on its own site |

Running at the time of writing: Kaggle's annual Santa optimisation challenge (final submissions late January 2027) *(reported)*.

---

## A 2027 Playbook

1. **Build validation first.** Agents multiply experiments; only a sound CV scheme tells you which ones were real.
2. **Use coding agents for breadth, not judgment.** Have them generate feature ideas, model variants and ablations. You choose what to believe.
3. **Tabular:** start with a GBDT baseline, add a neural model and try a tabular foundation model as an extra stack member — diversity is the point.
4. **LLM tracks:** learn to fine-tune and serve an open-weight model within the competition's compute limit (Unsloth for tuning, vLLM for serving).
5. **Reasoning tracks:** generate several independent solutions and verify them; give the model a sandbox to test ideas before committing.
6. **Pick competitions where your decisions matter** — avoid leaderboards that have collapsed onto one public notebook.
7. **Write it up.** Hackathon and benchmark formats are judged on write-ups, and a clear write-up is also the part employers read.

---

## Navigation

| Previous | Home | Next |
|----------|------|------|
| [Past Competitions](past_competitions.md) | [Competitions Overview](README.md) | [Career Guide](../08_Career_Guide/) |
