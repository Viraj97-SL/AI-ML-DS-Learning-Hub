# Google: Gemini → Gemini 4

> **Sources:** Google's Gemini API [models](https://ai.google.dev/gemini-api/docs/models) and [text generation](https://ai.google.dev/gemini-api/docs/text-generation) pages and the `google-genai` package README, read December 2026. The deprecations page was unavailable when this guide was written, so the status of `gemini-1.5-*` is inferred from the newer `gemini-2.5-*` line already being deprecated.

---

## Current Models

| Model | API ID | Price per MTok (in / out) |
|-------|--------|---------------------------|
| Gemini 4 Carbon | `gemini-4-carbon` | $4 / $20 |
| Gemini 4 Neon | `gemini-4-neon` | $3 / $15 |
| Gemini Helium / Gemini 4 Hydrogen | `gemini-helium`, `gemini-4-hydrogen` | $1.50 / $7.50 |
| Gemini 3.8 Flash | `gemini-3.8-flash` | $0.75 / $3.75 until 31 Dec 2026, then $1.50 / $7.50 |
| Gemini 3.5 Flash-Lite | `gemini-3.5-flash-lite` | $0.30 / $2.50 |
| Gemini 3.1 Flash-Lite | `gemini-3.1-flash-lite` | $0.25 / $1.50 |

Gemini 4 models have a 1M-token context window.

## What Replaces What

| Old ID | Move to |
|--------|---------|
| `gemini-4-argon` | `gemini-4-carbon` (requests route there from 15 Dec 2026) |
| `gemini-2.5-pro` | `gemini-3.8-flash` |
| `gemini-2.5-flash` | `gemini-3.5-flash-lite` |
| `gemini-1.5-pro`, `gemini-1.5-flash` | Treat as gone; start from `gemini-3.8-flash` and evaluate |

---

## Change 1: the SDK

The old `google-generativeai` package (`import google.generativeai as genai`, `genai.GenerativeModel(...)`) is the legacy SDK. Current code uses `google-genai`:

```bash
pip install google-genai
```

```python
from google import genai

client = genai.Client()   # reads the API key from the environment

interaction = client.interactions.create(
    model="gemini-helium",
    input="How does AI work?"
)
print(interaction.output_text)
```

`client.models.generate_content(...)` still works — Google describes it as *the legacy API* that *remains fully supported for existing code* — but new documentation examples use the Interactions API.

```python
# Before (legacy SDK)
import google.generativeai as genai
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
model = genai.GenerativeModel("gemini-1.5-pro")
text = model.generate_content(prompt).text

# After
from google import genai
client = genai.Client()
text = client.interactions.create(model="gemini-3.8-flash", input=prompt).output_text
```

## Change 2: sampling parameters are silently ignored

Gemini 3.5 Flash and later, and all Gemini 4 models, deprecate `temperature`, `top_p` and `top_k`. In-range values are **accepted and ignored** — no error. This is the most dangerous variant of the industry-wide change: an experiment that "compares temperatures" on these models will run happily and compare nothing.

**Action:** delete the parameters so the code does not claim a behaviour it no longer has.

## Change 3: prices are moving

- `gemini-3.8-flash` and `gemini-3.6-flash` are on promotional pricing until 31 December 2026; list price is double from 1 January 2027.
- Rebuild any cost comparison that used `gemini-1.5-pro` at $1.25 / $5.

---

## Checklist

- [ ] `google-generativeai` replaced with `google-genai`
- [ ] No `gemini-1.5-*`, `gemini-2.5-*` or `gemini-4-argon` IDs left
- [ ] `temperature` / `top_p` / `top_k` removed from Gemini 3.5+ and Gemini 4 calls
- [ ] Cost estimates rebuilt with post-promotion prices
- [ ] Golden-set regression run recorded ([lab 21](../../05_Hands_On_Labs/notebooks/21_model_migration_regression_eval.ipynb))

---

## Navigation

| Previous | Home | Next |
|----------|------|------|
| [← Claude guide](claude_4x_to_5x.md) | [🏠 11_Recent_Topics](../README.md) | [Stack Watch →](../stack_watch.md) |
