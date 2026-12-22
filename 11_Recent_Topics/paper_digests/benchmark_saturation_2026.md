# Benchmark Saturation: Why Coding-Agent Leaderboards Stopped Working

> **Type**: Multi-source digest (February – November 2026)
> **Sources**: OpenAI's SWE-bench Verified post · SWE-Bench Pro Verified · *Agent Benchmarks Stop Ranking Before They Run Out of Tasks* · *Construct Validity of Coding Benchmarks*
> **Status**: One vendor post and three arXiv preprints. Figures are the authors' own.

---

## One-Line Summary

By the end of 2026 the benchmark most people quoted for coding agents could no longer tell the top models apart — and the reason turned out to be the *scoring*, not a shortage of hard tasks.

---

## The Story in Four Steps

### 1. The headline benchmark is declared broken

**OpenAI, 23 Feb 2026 · [Why SWE-bench Verified no longer measures frontier coding capabilities](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)**

OpenAI stopped reporting SWE-bench Verified scores and recommended others do the same. Stated reasons:

- **Flawed tests.** In an audit of problems models often failed (a 27.6% subset of the benchmark), at least **59.4%** had tests that reject correct solutions.
- **Contamination.** Every frontier model tested could reproduce the gold patch or verbatim problem details for some tasks.
- **Exposure, not ability.** Recent gains increasingly reflect how much a model saw the benchmark during training.

Recommended alternative: **SWE-bench Pro**, with the caveat that it "is not perfect", and privately authored evaluations such as GDPval as the longer-term direction.

### 2. The replacement needs hardening too

**Zheng et al., Sep – Oct 2026 · [arXiv:2609.08149](https://arxiv.org/abs/2609.08149)**

*SWE-Bench Pro Verified* finds two problems in SWE-Bench Pro: **reward hacking** (leakage of gold solutions or hidden evaluation information) and **task-quality defects** (misleading problem statements, badly scoped tests). It adds safeguards that close the leakage channels and makes minimal corrections to tasks. The abstract reports that some models score "substantially worse than previously evaluated" on the verified version.

### 3. Saturation is a measurement problem

**Dong, Zhan & Hu, 10 Nov 2026 · [arXiv:2611.13541](https://arxiv.org/abs/2611.13541)**

The usual response to a saturated benchmark is a harder version. This paper argues the tasks are not exhausted — the *score* is. Most agent benchmarks reduce each run to one pass/fail bit, which fails in two ways:

| Failure | Evidence reported |
|---------|-------------------|
| **Too coarse** | Neighbouring top-ten agents on SWE-bench Verified differ by less than the tests' own error rate |
| **Capped at the reference** | On ALE-Bench the top ten tie against the median human, though nearly half the runs beat that human |

Re-scoring released runs from eight benchmarks (including MLE-bench, ALE-Bench, SWE-fficiency, AlgoTune, SWE-bench Verified and Terminal-Bench), the authors propose a **clipped log-ratio score with dated anchors**, and **cost as a separate axis**. In a Terminal-Bench re-run, models tied on pass/fail differed by more than tenfold on the quantity the tests threw away.

### 4. Nobody agreed what was being measured

**Berndt, Ralph, Bach & Baltes, 3 Nov 2026 · [arXiv:2611.05665](https://arxiv.org/abs/2611.05665)**

An analysis of nine widely used agentic-coding benchmarks: which constructs each claims to measure, which metrics it uses, and which confounders it reports. Findings: broad concepts such as "coding capability" are operationalised with a handful of metrics, and reported confounders vary from benchmark to benchmark — "a lack of standardization".

---

## What This Means for You

**When reading a model announcement**

- Ask *which* benchmark, *which* version, and *who ran it*. A SWE-bench Verified number from late 2026 says little about ranking.
- A one-point gap between two models on a pass/fail leaderboard is noise until shown otherwise.
- Look for cost and time alongside the score. Two agents with the same pass rate can differ tenfold in what they spent.

**When building your own evaluation**

| Do | Why |
|----|-----|
| Record a graded quantity (runtime, cost, edit distance, score against a reference), not just pass/fail | One bit per task saturates first |
| Keep cost and latency as separate axes | A cheaper tie is a win |
| Audit your tests on a sample: do they reject correct answers? accept wrong ones? | 59.4% of audited SWE-bench Verified problems had flawed tests |
| Keep a private, held-out set you never publish | Public tasks leak into training data |
| Write down the construct you are measuring before choosing a metric | Otherwise the metric becomes the definition |

A graded score in the spirit of the log-ratio proposal (a sketch, not the paper's exact formula):

```python
import math


def log_ratio_score(value: float, reference: float, *, lower_is_better: bool = True,
                    clip: float = 2.0) -> float:
    """Score a run against a dated reference instead of pass/fail.

    0.0 means "matches the reference"; positive is better. The clip keeps one
    extreme run from dominating an average.
    """
    if value <= 0 or reference <= 0:
        raise ValueError("value and reference must be positive")
    ratio = reference / value if lower_is_better else value / reference
    return max(-clip, min(clip, math.log(ratio)))


# Two agents both "pass", but one is 10x faster than the reference solution
print(log_ratio_score(12.0, 120.0))   # 2.0 (clipped from ln(10) = 2.30)
print(log_ratio_score(110.0, 120.0))  # 0.087
```

---

## Gotchas

- Three of the four sources are preprints, and the SWE-Bench Pro Verified abstract gives no numbers.
- OpenAI has a commercial interest in which benchmarks are quoted. Its audit figures are specific and checkable, but they are still a vendor's account.
- "Saturated" does not mean "solved". Tests that reject correct patches cap the score below 100% for reasons unrelated to ability.

## Interview Angle

*"How would you evaluate a coding agent in 2027?"* A strong answer names the contamination and test-validity problems, proposes a private task set scored on a graded quantity with cost as a second axis, and mentions auditing the tests themselves. See [AI Engineer interview prep](../../06_Interview_Prep/ai_engineer/README.md).

## Further Reading

- Hands-on: [LLM evaluation framework lab](../../05_Hands_On_Labs/notebooks/20_llm_eval_framework.ipynb) · [Model-migration regression lab](../../05_Hands_On_Labs/notebooks/21_model_migration_regression_eval.ipynb)
- Related digest: [Nemotron-Cascade](nemotron_cascade.md) (uses LiveCodeBench rather than SWE-bench)

---

## Navigation

| Previous | Home | Next |
|----------|------|------|
| [← Agent Memory 2026](agent_memory_2026.md) | [🏠 Paper Digests](README.md) | [Stack Watch →](../stack_watch.md) |
