# OpenAI: GPT-4o → GPT-6

> **Deadline:** `gpt-4o` and `gpt-4o-mini` shut down on **14 January 2027** (announced 14 October 2026). `gpt-3.5-turbo` and `o3-mini` shut down on 23 October 2026, and `o3` on 11 December 2026.
> **Sources:** OpenAI [deprecations](https://developers.openai.com/api/docs/deprecations), [GPT-6 guide](https://developers.openai.com/api/docs/guides/latest-model), [reasoning guide](https://developers.openai.com/api/docs/guides/reasoning), [function calling](https://developers.openai.com/api/docs/guides/function-calling) and [Responses migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses), read December 2026.

---

## The GPT-6 Family

| Model | API ID | Price per MTok (in / out) | Use it for |
|-------|--------|---------------------------|------------|
| GPT-6.3 Astra | `gpt-6.3-astra` | $8 / $40 | Hardest reasoning and long agentic work |
| GPT-6.2 Sol | `gpt-6.2-sol` | $2 / $10 | Balanced default for agents and coding |
| GPT-6.1 Terra | `gpt-6.1-terra` | $1 / $5 | Fast general-purpose work |
| GPT-6 Luna | `gpt-6-luna` | $0.10 / $0.50 | Focused, high-volume tasks |

All four have a 1.05M-token context window and 128K maximum output.

## What Replaces What

| Old ID | OpenAI's named replacement | Notes |
|--------|----------------------------|-------|
| `gpt-4o`, `gpt-4o-mini` | `gpt-6-luna` | Shutdown 14 Jan 2027 |
| `gpt-3.5-turbo` | `gpt-5.6-terra` | Already shut down |
| `o3-mini` | `gpt-5.6-sol` | Already shut down |
| `o3` | `gpt-6.2-sol` | Already shut down |
| `text-embedding-3-small` / `-large` | — | **Unchanged.** Still current; no re-embedding needed |

`gpt-6-luna` is the official replacement for *both* `gpt-4o` and `gpt-4o-mini`. If a `gpt-4o` workload needs more headroom than Luna gives, step up to `gpt-6.1-terra` or `gpt-6.2-sol` and let your regression suite decide — that choice is yours, not something the deprecation notice prescribes.

---

## The Three Rules That Break Old Code

### 1. Reasoning effort is a first-class parameter

| Model | Default effort | Accepts `none`? |
|-------|----------------|-----------------|
| `gpt-6-luna` | `medium` | Yes |
| `gpt-6.1-terra` | — (not stated) | Yes |
| `gpt-6.2-sol` | — (docs suggest starting at `medium`) | **No** |
| `gpt-6.3-astra` | `medium` | **No** — returns HTTP 400 |

Astra accepts `low`, `medium`, `high`, `xhigh` in Chat Completions, plus `max` in the Responses API.

### 2. Sampling parameters only survive at `reasoning_effort="none"`

OpenAI's guidance: *when reasoning effort is not `none`, remove `temperature`, `top_p` and `top_logprobs`* (and `logprobs` for Chat Completions). So a `gpt-4o` call with `temperature=0` has two valid migrations:

```python
# Option A — keep the old behaviour: no reasoning, temperature still honoured
client.chat.completions.create(
    model="gpt-6-luna",
    reasoning_effort="none",
    temperature=0,
    messages=messages,
)

# Option B — adopt reasoning: drop the sampling parameters
client.chat.completions.create(
    model="gpt-6-luna",
    reasoning_effort="low",
    messages=messages,
)
```

The tutorials in this repo use **Option A**, because their lessons are about temperature, prompts and tool loops rather than reasoning.

### 3. Tool calling moved towards the Responses API

| Model | Function calling in Chat Completions |
|-------|--------------------------------------|
| `gpt-6-luna` (and the original GPT-6 Sol) | Only with `reasoning_effort="none"` |
| GPT-6.2 models, e.g. `gpt-6.2-sol` | **Not supported — use the Responses API** |
| `gpt-6.1-terra`, `gpt-6.3-astra` | Not stated in the pages read — use the Responses API to be safe |

If your agent loop uses Chat Completions `tools=[...]`, either pin it to `gpt-6-luna` with `reasoning_effort="none"`, or port the loop to Responses (below).

---

## Minimal Migration: Chat Completions

```python
# Before
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=messages,
    temperature=0.2,
    max_tokens=500,
)

# After
response = client.chat.completions.create(
    model="gpt-6-luna",
    reasoning_effort="none",
    messages=messages,
    temperature=0.2,
    max_completion_tokens=500,
)
text = response.choices[0].message.content
```

> ⚠️ **Not confirmed by the pages read:** whether GPT-6 Chat Completions still accepts the older `max_tokens` name. This repo uses `max_completion_tokens`, the name OpenAI introduced for reasoning-era models and the one LangChain converts to internally. If you raise the effort above `none`, also raise the limit — reasoning tokens count against it.

## Recommended Path: the Responses API

```python
from openai import OpenAI

client = OpenAI()

response = client.responses.create(
    model="gpt-6.3-astra",
    input="Write a one-sentence bedtime story about a unicorn.",
)

print(response.output_text)
```

Differences that matter when porting:

| Chat Completions | Responses |
|------------------|-----------|
| `messages=[...]` | `input=...` (string or list) plus optional `instructions=` |
| `choices[0].message.content` | `response.output_text` |
| `response_format={...}` | `text={"format": {...}}`, e.g. `{"type": "json_object"}` |
| `n=3` | Not available — make separate requests |

### Tool calling in Responses

```python
import json

tools = [
    {
        "type": "function",
        "name": "get_horoscope",
        "strict": True,
        "description": "Get today's horoscope for an astrological sign.",
        "parameters": {
            "type": "object",
            "properties": {
                "sign": {
                    "type": "string",
                    "description": "An astrological sign like Taurus or Aquarius",
                },
            },
            "required": ["sign"],
            "additionalProperties": False,
        },
    },
]

input_list = [{"role": "user", "content": "What is my horoscope? I am an Aquarius."}]

response = client.responses.create(model="gpt-6.3-astra", tools=tools, input=input_list)

# Keep everything the model returned — reasoning items must be passed back with tool outputs
input_list += response.output

for item in response.output:
    if item.type == "function_call" and item.name == "get_horoscope":
        sign = json.loads(item.arguments)["sign"]
        input_list.append(
            {
                "type": "function_call_output",
                "call_id": item.call_id,
                "output": get_horoscope(sign),
            }
        )

final = client.responses.create(model="gpt-6.3-astra", tools=tools, input=input_list)
print(final.output_text)
```

Note the flatter tool schema (no nested `"function": {...}` wrapper) and that results are matched by `call_id`.

---

## LangChain

```python
from langchain_openai import ChatOpenAI

# Keeps temperature working
llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)

# Reasoning on, via the Responses API
llm = ChatOpenAI(model="gpt-6.2-sol", use_responses_api=True, reasoning_effort="low")
```

`reasoning_effort` needs `langchain-openai>=1.4.1`; automatic routing of GPT-6 tool calls to the Responses API needs `>=1.6.3`.

---

## Other Things to Update

- **Tokenizer lookups.** `tiktoken.encoding_for_model("gpt-6-luna")` may not be recognised by your installed `tiktoken`. For rough counts, use `tiktoken.get_encoding("o200k_base")` and treat the result as an estimate; for billing, read `response.usage`.
- **Price tables.** `gpt-4o` cost $2.50 / $10 and `gpt-4o-mini` $0.15 / $0.60 per MTok. Luna is $0.10 / $0.50.
- **Benchmarks in your README.** OpenAI stopped reporting SWE-bench Verified in February 2026 — see the [benchmark digest](../paper_digests/benchmark_saturation_2026.md).

## Checklist

- [ ] No `gpt-4o`, `gpt-4o-mini`, `gpt-3.5-turbo`, `o3`, `o3-mini` left in code, config or notebooks
- [ ] Every call either sets `reasoning_effort="none"` or sends no `temperature` / `top_p` / `logprobs`
- [ ] Tool-calling loops are on Luna with `none`, or ported to Responses
- [ ] Output limits reviewed where reasoning is on
- [ ] Price tables and budget alerts updated
- [ ] Golden-set regression run recorded ([lab 21](../../05_Hands_On_Labs/notebooks/21_model_migration_regression_eval.ipynb))

---

## Navigation

| Previous | Home | Next |
|----------|------|------|
| [← Migration Guides](README.md) | [🏠 11_Recent_Topics](../README.md) | [Claude guide →](claude_4x_to_5x.md) |
