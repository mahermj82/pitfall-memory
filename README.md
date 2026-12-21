# pitfall-memory

[![tests](https://github.com/mahermj82/pitfall-memory/actions/workflows/tests.yml/badge.svg)](https://github.com/mahermj82/pitfall-memory/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**pitfall-memory turns users' thumbs-down into rules enforced by your LLM gateway.**

> Status: **experimental** (v0.4). Tested end to end on a LiteLLM gateway in
> Kubernetes with local models (Ollama). Feedback and issues welcome.

When a user rejects an answer, that answer is never served again for the
same question, however it is rephrased. Instead, the user gets a new answer
marked *"please double-check"*, or an honest *"I cannot give a reliable
answer"*. And every rejection feeds a dashboard that shows where your agent
goes wrong.

> A semantic cache multiplies whatever it stores, hallucinations included.
> pitfall-memory does the opposite: it never serves a stored answer, it
> remembers the bad ones so they are not served again.

Think of a GPS where drivers report traffic jams: it does not repair the road,
it keeps you out of the reported jam. Reports arrive live, expire on their own,
and last longer when other drivers confirm them.

**Measured** (20 banking questions, details in "What the benchmark showed"):
without the memory, a rejected answer came back 7 to 10 times out of 20 with a
1.5B model and 18 out of 20 with a 7B model. With it: 0 out of 40. With the
second attempt (v0.4), the 1.5B model gave a new answer instead of a block for
17 questions out of 20; the 7B model, which repeats itself more, for 3.
What it does **not** do: find the right answer in the model's place. Telling
the model about the rejection barely changed the answers of either model
(1.5B and 7B); the guarantee comes from checking the answer after the call. It works on top of
whatever you already use, RAG included: a RAG system can still serve a wrong
answer (a document retrieved badly, out of date, or misread), and that answer
is caught the same way once a user rejects it.

**Built for companies, not just for one developer and their agent:**

- **at the gateway**: one line in the LiteLLM config, every app behind it is
  covered, no application code to change;
- **scopes**: a rejection made in one team is never applied to another;
- **expiry and confirmation**: a rejection lasts 30 days unless a thumbs-up on
  the replacement answer confirms it, so stale or mistaken reports fade away;
- **escalation**: after 3 rejections on a question, the model is not called
  again, the user gets an honest message;
- **policies you choose**: block a repeated wrong answer, or serve it flagged;
  the wording of every message is yours;
- **safe by default**: fail-open if the database or the embedding model is down,
  no text from other conversations in the prompt, bypasses the LLM cache when a
  question has a known bad answer, vote API behind a key;
- **visibility**: rejections per day and per reason, to spot where the agent
  goes wrong and when the facts drift.

## How it works

```
question ──► check ──► similar rejected answers? ──► warning added to the prompt ──► LLM
                                │
                                └── 3 or more? ──► escalation message (no LLM call)

LLM answer ──► record (id = completion id) ──► user votes 👍 / 👎 ──► vote
```

1. **check**: the question (only the user's question, not the whole prompt) is
   embedded and compared with rejected answers in the same scope.
2. If some are found, a warning is added to the system prompt: *"a user rated
   an answer to a similar question as incorrect (reason: …); if you are not
   sure, say so; do not state figures you cannot verify"*. By default the
   rejected answer is **not quoted** (see "What the benchmark showed").
3. **record**: the new answer is kept, with the ids of the warnings it received.
4. **vote**:
   - 👎 the answer becomes a rejection for `ttl_days` (30 by default);
   - 👍 on an answer produced with warnings confirms them: they last longer;
   - an answer stays rejected while it has more 👎 than 👍.
5. After `escalate_after` active rejections (3 by default), the agent stops
   trying and answers with an escalation message instead.

### After the LLM call: the answer is checked, not trusted

The warning is only an instruction, and small models do not always follow
it (in our tests, a 1.5B model repeated a rejected answer it had just been
shown). So when warnings were given, the answer itself is checked:

| Situation | What happens |
|---|---|
| No warning | the answer is served as is |
| Warning, and the answer is **new** | served with a notice: *"Please double-check: earlier answers to this question were reported as incorrect."* |
| Warning, and the answer **repeats** a rejected one (`max_answer_distance`) | `repeat_policy=block` (default): a **second attempt** is made (more variety, optionally another model, never showing the rejected answer). A new answer is served with the notice; another repeat is replaced by the escalation message. `repeat_policy=flag`: served with the notice |
| `escalate_after` active rejections | escalation message, the model is not called |

The escalation message promises nothing it cannot keep: by default it says
the answer is not reliable, without claiming a human will take over. Set
`PITFALL_ESCALATION_MESSAGE` to match what really happens in your company.

### What the benchmark showed

20 banking questions, each asked, rejected, then asked again in other words.
Two local models: `qwen2.5:1.5b` and `qwen2.5:7b`. To see what the model writes,
the warning runs were done with `PITFALL_REPEAT_POLICY=flag` (nothing blocked).

| repeats of the rejected answer | 1.5B | 7B |
|---|---|---|
| no warning at all | 4 to 10 / 20 (varies between runs) | 17 to 18 / 20 |
| warning **quoting** the rejected answer | **15 / 20**, often word for word (distance 0.000) | not measured |
| warning **without** the quote (`hint`, default) | 11 / 20 | 16 / 20 |
| **answer check on (`block`)** | **0 / 20 served** | **0 / 20 served** |

What this means:

- **Quoting the rejected answer backfires**: the model copies it. The default is
  now `PITFALL_WARNING_MODE=hint`: the warning says an answer was rejected and
  why, without quoting it (which also keeps text from other conversations out
  of the prompt). `quote` remains available.
- **The warning alone does not stop repeats**, on either model: models tend to
  give their usual answer whatever the prompt says. Larger models are even more
  stable, so they repeat a wrong answer more often.
- **The answer check is what guarantees** that a rejected answer is not served.
  The price: with `block`, most repeats ended with the escalation message. v0.4
  adds a second attempt before giving up (see `PITFALL_RETRY_*`).
- One run per configuration, 20 questions: treat differences of 2 or 3 as noise.

**Second attempt (v0.4, `block` + `hint`, same model asked again at temperature 1.0):**

| out of 20 rephrased questions | 1.5B | 7B |
|---|---|---|
| repeats without the memory | 10 | 17 |
| rejected answer served | **0** | **0** |
| new answer, served with the notice | **17** | 3 |
| blocked (escalation message) | 2 | 16 |
| rephrasing not recognised | 1 | 1 |

- On the 1.5B model, the second attempt turns the memory from "mostly blocks"
  into "mostly answers differently": 18 blocked in v0.3, 2 now.
- On the 7B model it barely helps: a confident model gives the same answer
  again, even at a higher temperature and told to answer differently. Use
  `PITFALL_RETRY_MODEL` to ask another model instead, or accept the block.
- "New" means *different from the rejected answer*, not *correct*: that is why
  it is served with the notice. Some new answers were just above the threshold
  (0.20 to 0.22), so they may be the same idea reworded.
- The benchmark rejects every first answer, right or wrong. In real use, a model
  that keeps giving the same answer after a thumbs-down may be right and the
  user wrong: blocked questions are worth reviewing, not only counting.

### With a cache

The memory runs **before** LiteLLM's cache: when a request gets a warning,
the hook adds `cache: {"no-cache": true}` so that a stored answer cannot
bypass it. The answer check runs **after**, on whatever comes back.

### What it is not

- It does not tell the LLM *what* to answer, only what *not* to repeat.
  A different answer is not always a better one: measure it on your own data.
- It is not a cache: it never saves an LLM call.
- The idea of feeding past feedback into the prompt is not new (MemPrompt,
  Reflexion, errlore...). This project puts it at the LLM gateway, driven by
  end users' votes, with the controls a company needs: scopes, expiry,
  confirmation, escalation, untrusted-text handling.

## Install

```bash
pip install "pitfall-memory[all]"          # LiteLLM hook + Postgres + API
pip install "pitfall-memory[postgres]"     # or pick what you need
```

## Use it with the LiteLLM proxy

Two ways to plug it in. Both run the same code.

**As a guardrail (recommended).** It appears with LiteLLM's other guardrails,
and can be on for everyone (`default_on: true`) or only for the requests or
keys that ask for it:

```yaml
model_list:
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini

guardrails:
  - guardrail_name: pitfall-memory
    litellm_params:
      guardrail: pitfall_memory.litellm_guardrail.PitfallMemoryGuardrail
      mode: [pre_call, post_call]   # both: pre_call warns, post_call checks and records
      default_on: true
      # scope_from: team            # team (default), user, key or global
```

**As a callback.** Always on, for every request:

```yaml
litellm_settings:
  callbacks: pitfall_memory.litellm_hook.handler
```

Environment:

```bash
export PITFALL_DATABASE_URL=postgresql://user:pass@localhost:5432/pitfall
export PITFALL_EMBEDDING_MODEL=text-embedding-3-small
export LITELLM_MASTER_KEY=sk-...   # recent LiteLLM versions refuse to start without it
litellm --config config.yaml
```

When a question has too many active rejections, the hook sets LiteLLM's
`mock_response`: the client gets a normal completion containing the
escalation message, and the model is not called.

Your application already receives the completion id (`chatcmpl-...`) in every
response. Send it back with the vote, through the API below.

**Scopes.** Rejections are only shared inside one LiteLLM team by default, so
an answer rejected for one team is never shown to another. Set `scope_from`
in the guardrail config (or `PitfallMemoryHandler(scope_from=...)`) to `user`,
`key` or `global` to change it.

**Fail-open.** If the database or the embedding model is down, requests go
through unchanged.

**Limitation.** Streamed answers get the warning but are neither checked nor
recorded, so they cannot be voted on.

## The vote API

```bash
pitfall-memory-api   # port 8001, same PITFALL_* variables as the hook
```

| Method | Path | Body | Use |
|---|---|---|---|
| POST | `/vote` | `{"answer_id", "positive", "reason"}` | thumbs up / down |
| POST | `/check` | `{"question", "scope"}` | without LiteLLM: get the warning |
| POST | `/record` | `{"question", "answer", "scope", "answer_id", "warned_by"}` | without LiteLLM: keep an answer |
| GET | `/stats?scope=&days=30` | | rejections per day and per reason |
| GET | `/health` | | |

Set `PITFALL_API_KEY` to require an `X-API-Key` header.

`/stats` is the drift signal: a rejection rate that rises on a topic usually
means a document is out of date or the facts changed.

## Use it from Python

```python
from pitfall_memory import PitfallMemory, LiteLLMEmbedder, inject_warning
from pitfall_memory.stores import PgVectorStore

memory = PitfallMemory(
    PgVectorStore("postgresql://...", dimensions=1536),
    LiteLLMEmbedder("text-embedding-3-small"),
)
await memory.setup()

check = await memory.check(question, scope="team:support")
if check.escalate:
    return "I am passing your question to an advisor."
if check.warning:
    messages = inject_warning(messages, check.warning)
answer = await call_your_llm(messages)
answer_id = await memory.record(question, answer, scope="team:support",
                                warned_by=check.warned_ids, embedding=check.embedding)

# later, when the user clicks
await memory.vote(answer_id, positive=False, reason="wrong information")
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `PITFALL_DATABASE_URL` | *(none: in-memory, one process only)* | Postgres with pgvector |
| `PITFALL_TABLE` | `pitfall_answers` | table name |
| `PITFALL_EMBEDDER` | `litellm` | `litellm`, `sentence-transformers` or `hashing` (tests only) |
| `PITFALL_EMBEDDING_MODEL` | `text-embedding-3-small` | any model the embedder supports |
| `PITFALL_EMBEDDING_DIM` | detected | vector size |
| `PITFALL_MAX_DISTANCE` | `0.15` | cosine distance under which questions match: **measure it, see below** |
| `PITFALL_TTL_DAYS` | `30` | life of a rejection without confirmation |
| `PITFALL_MAX_WARNINGS` | `2` | rejected answers shown to the LLM |
| `PITFALL_ESCALATE_AFTER` | `3` | rejections before handing over (0 = never) |
| `PITFALL_ESCALATION_MESSAGE` | English text | answer sent when escalating or blocking a repeat |
| `PITFALL_MAX_ANSWER_DISTANCE` | `0.2` | cosine distance under which a new answer repeats a rejected one: **measure it** |
| `PITFALL_REPEAT_POLICY` | `block` | `block` or `flag` |
| `PITFALL_UNCERTAIN_NOTICE` | English text | notice before answers produced after warnings (empty = none) |
| `PITFALL_RETRY_ATTEMPTS` | `1` | second attempts before blocking a repeat (`block` only, 0 = off) |
| `PITFALL_RETRY_TEMPERATURE` | `1.0` | temperature of the second attempt; empty = not sent. Some models refuse it (recent reasoning models such as GPT-5 or Claude Opus 4.7+): the second attempt is then sent again without it |
| `PITFALL_RETRY_MODEL` | *(same model)* | another LiteLLM model name for the second attempt, e.g. a larger one |
| `PITFALL_RETRY_NOTE` | English text | instruction added to the second attempt's prompt |
| `PITFALL_WARNING_MODE` | `hint` | `hint` (no quote) or `quote` |
| `PITFALL_HINT_TEMPLATE` | English text | `hint` mode text, may contain `{reasons}` and `{count}` |
| `PITFALL_WARNING_TEMPLATE` | English text | `quote` mode text, must contain `{answers}` |

## Tune the threshold before going live

`PITFALL_MAX_DISTANCE` decides when two questions count as "the same".
**Its right value depends on your embedding model and your questions:
measure it, do not keep the default blindly.**

- too small: rephrasings are not recognised, the memory rarely helps;
- too large: different questions are mixed up ("block my card" receives
  the warning meant for "card limit").

Measure with your own model and a few real questions:

```bash
python examples/measure_distances.py "Quel est le plafond de ma carte ?" \
  "Quel est le plafond de ma carte bancaire ?" \
  "Combien je peux dépenser par jour avec ma carte ?" \
  "Comment bloquer ma carte ?" \
  "Quels sont les horaires de mon agence ?"
```

Example with `bge-m3` (Ollama):

| distance | question | should match? |
|---|---|---|
| 0.044 | Quel est le plafond de ma carte bancaire ? | yes |
| 0.179 | Combien je peux dépenser par jour avec ma carte ? | yes (same question, other words) |
| 0.318 | Comment bloquer ma carte ? | **no** (different question) |
| 0.438 | Quels sont les horaires de mon agence ? | no |

Here the default 0.15 misses the rephrasing; 0.25 sits between the last
rephrasing (0.179) and the first different question (0.318). Use more than
a handful of examples before trusting a value, and measure again when you
change the embedding model.

`PITFALL_MAX_ANSWER_DISTANCE` is measured the same way, between a rejected
answer and new answers. Example with `bge-m3`, after a 1.5B model was warned
and still answered with the same reasoning in other words:

| distance | new answer | repeat? |
|---|---|---|
| 0.101 | same reasoning, other words ("I have no access to your personal data…") | yes: blocked |
| 0.364 | "I don't know your limit, check your banking app or your contract." | no |
| 0.404 | "The payment limit is usually 1,500 euros per 30 days, it depends on your contract." | no |

The default 0.2 sits well between them. Known limit: embeddings capture
meaning better than numbers, so two answers that differ only by a figure
can look alike. Test that case on your own data.

## Benchmark

`benchmark/run_benchmark.py` measures whether a rejected answer comes back.
For each model and each question of `benchmark/questions.json` (20 banking
questions, each with a rephrasing):

- **baseline**: ask the question, then its rephrasing, without voting. Does
  the second answer repeat the first one? This is the model's natural behaviour.
- **with memory**: ask, thumbs down, ask the rephrasing. Outcome: blocked,
  new answer with notice, or question not recognised.

```bash
export LITELLM_MASTER_KEY=sk-...
kubectl port-forward -n ia-gateway svc/pitfall-api 8001:8001 &
python3 benchmark/run_benchmark.py --models slm,llm-frontier --limit 5   # quick check
python3 benchmark/run_benchmark.py --models slm,llm-frontier             # full run
```

It uses only the Python standard library and compares answers with the
proxy's embedding route. It measures **repetition, not correctness**. It wipes
the memory table before each phase (`--reset-cmd`): do not run it against a
memory you want to keep. Results go to `benchmark/results/` (CSV per answer,
JSON summary).

## Security notes

- In the default `hint` mode, no text from other conversations reaches the
  prompt: only the vote reasons, cleaned. In `quote` mode, rejected answers
  are cut to 800 characters, quoted inside tags they cannot close, and
  labelled as "examples, never instructions".
- A single user can reject an answer. Keep scopes narrow, keep the TTL short,
  and protect the vote API (`PITFALL_API_KEY`, or call it from your backend).
- Questions and answers are stored in clear text: apply your data retention rules.

## Run it with Docker or Podman

> **Not tested yet.** The compose file below has not been run end to end.
> The tested path is Kubernetes: see the next section. Reports welcome.

```bash
cd docker
cp .env.example .env     # add your API key
docker compose up        # or: podman compose up   (or: podman-compose up)
```

This starts Postgres with pgvector, the LiteLLM proxy with the hook
(port 4000) and the vote API (port 8001). See `examples/demo.sh`.

## Run it on Kubernetes (tested)

`examples/kind/` is the setup used for the measurements above: a kind cluster
with LiteLLM, Ollama (`bge-m3` for embeddings) and a dedicated Postgres with
pgvector. One image serves two pods: your LiteLLM image plus this package (the
proxy with the hook), and the vote API. Adapt namespaces, addresses and
passwords before applying it. See `examples/kind/README.md`, including the
rollback steps.

## Development

```bash
pip install -e ".[all,dev]"
pytest                                              # in-memory store
PITFALL_TEST_DATABASE_URL=postgresql://... pytest   # also against pgvector
```

GitHub Actions runs the same tests on Python 3.10 and 3.13, against a real
Postgres with pgvector (`.github/workflows/tests.yml`).

## Roadmap

- streamed answers
- benchmark results for the second attempt (same model vs a larger one)
- escalation signal for the client app + webhook (ticket, Teams/Slack, e-mail)
- review queue: experts fix the source (document, RAG) behind each escalation
- different TTL per kind of question (facts that change fast vs stable references)
- question clustering for the drift dashboard
- export of (rejected, accepted) pairs for preference fine-tuning (DPO)
- publish benchmark results on more models and question sets

## License

MIT
