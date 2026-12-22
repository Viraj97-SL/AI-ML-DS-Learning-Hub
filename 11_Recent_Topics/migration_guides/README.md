<div align="center">

# 🔁 Migration Guides

### Moving Working Code to the Current Model Generation

[![Updated](https://img.shields.io/badge/Updated-December%202026-red?style=for-the-badge)](.)
[![Guides](https://img.shields.io/badge/Guides-3-blue?style=for-the-badge)](.)

</div>

> Between August and December 2026 every major provider retired model IDs that most tutorials still use. These guides show what breaks, what to change, and how to prove the change did not make your application worse.

---

## Pick Your Guide

| If your code calls… | Deadline | Guide |
|---------------------|----------|-------|
| `gpt-4o`, `gpt-4o-mini`, `gpt-3.5-turbo`, `o3`, `o3-mini` | `gpt-4o` family shuts down **14 Jan 2027**; the others are already gone | [OpenAI: GPT-4o → GPT-6](openai_gpt4o_to_gpt6.md) |
| `claude-3-*`, `claude-sonnet-4-*`, `claude-opus-4-*` | Most already retired; Opus 4.5 retires 22 Jan 2027 | [Anthropic: Claude 3.x / 4.x → Claude 5](claude_4x_to_5x.md) |
| `gemini-1.5-*`, `gemini-2.5-*`, `gemini-4-argon`, the `google-generativeai` package | Rolling | [Google: Gemini → Gemini 4](gemini_to_gemini4.md) |

---

## The Same Four Changes, Everywhere

All three providers converged on the same design this year. If you understand these four shifts, each vendor guide is just the spelling.

| # | Shift | What it breaks |
|---|-------|----------------|
| 1 | **Reasoning is on by default.** You set an *effort level*, not a token budget | Code that sets thinking budgets; latency and cost assumptions |
| 2 | **Sampling parameters are going away.** `temperature`, `top_p`, `top_k` are rejected or ignored on reasoning models | Every `temperature=0` "for determinism"; creative-writing demos at `temperature=1.0` |
| 3 | **Responses are lists of typed blocks**, not one string | `response.content[0].text`; any code assuming the first item is text |
| 4 | **Output limits include reasoning.** The token cap covers thinking *and* the answer | Small `max_tokens` values that now truncate or return empty answers |

**Determinism without `temperature=0`:** use structured outputs (a JSON schema), explicit instructions, few-shot examples and a lower effort level. Then *measure* consistency with a regression suite instead of assuming it.

---

## A Migration Playbook That Works for Any Provider

1. **Inventory.** Search the codebase for model IDs. Do not forget config files, environment defaults, notebooks, evaluation scripts and price tables.
   ```bash
   grep -rnE "gpt-4o|gpt-3\.5|o3-mini|claude-3|claude-(sonnet|opus)-4|gemini-(1\.5|2\.5)" --include="*.py" --include="*.ipynb" --include="*.md" --include="*.yaml" --include="*.env*" .
   ```
2. **Centralise.** Put model IDs in one config module. The next migration should be a one-line change.
3. **Freeze a golden set.** Twenty to fifty real prompts with expected properties (not exact strings). Capture the old model's outputs *before* it is shut down — you cannot do this afterwards.
4. **Change one thing at a time.** Model ID first, with the provider's recommended parameter changes. Leave prompts alone until you have a baseline.
5. **Run the regression suite** and compare pass rate, latency and cost. The hands-on lab [21_model_migration_regression_eval.ipynb](../../05_Hands_On_Labs/notebooks/21_model_migration_regression_eval.ipynb) builds this harness and runs offline.
6. **Then tune.** Newer models follow instructions more literally. Prompts written to shout at older models ("CRITICAL: YOU MUST…") often over-trigger and should be softened.
7. **Update the money.** Price tables, budget alerts and rate-limit assumptions all change with the model.
8. **Watch production** for a week: truncation (`max_tokens` stop reasons), refusals, latency percentiles.

---

## What These Guides Are Based On

Each guide is written from the provider's own documentation, read in December 2026, and says so where a detail could not be confirmed. Nothing in this folder was executed against a paid API. Treat the code as a carefully sourced starting point and run it against your own golden set before trusting it.

---

## Navigation

| Previous | Home | Next |
|----------|------|------|
| [← Timeline](../timeline_2026_h2.md) | [🏠 11_Recent_Topics](../README.md) | [OpenAI guide →](openai_gpt4o_to_gpt6.md) |
