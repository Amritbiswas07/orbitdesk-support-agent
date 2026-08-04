# OrbitDesk Support Agent — a local-first agent network

A graph-orchestrated support agent that answers questions about **OrbitDesk** (a fictional
workspace product) from a supplied documentation set. Everything runs locally: retrieval,
reranking, classification and generation all use Hugging Face models on this machine. No hosted
language-model API is called at any point, and after the one-time model download the whole
application runs with `HF_HUB_OFFLINE=1`.

![Graph diagram](docs/graph.png)

---

## Quick start

```bash
python3.12 -m venv .venv && ./.venv/bin/pip install -r requirements.txt && ./.venv/bin/pip install -e .
```

```bash
./.venv/bin/python scripts/download_models.py
```

```bash
./.venv/bin/python -m orbitdesk_agent --offline -v ask "I am a read-only Viewer. Can I create an API credential?"
```

Or open the demo chat UI:

```bash
./.venv/bin/python -m orbitdesk_agent --offline serve
```

Other entry points:

```bash
./.venv/bin/python -m orbitdesk_agent --offline demo --save
```

```bash
./.venv/bin/python -m orbitdesk_agent --offline samples
```

```bash
./.venv/bin/python -m pytest -q
```

| Command | What it does |
|---|---|
| `ask "<question>"` | Answer any natural-language question |
| `serve` | Demo chat UI at `http://127.0.0.1:8000` |
| `samples` | Run the five supplied `sample_questions.json` |
| `demo --save` | Run the seven demonstration cases and check each took its expected graph path |
| `models --load` | Print pinned models and revisions, and measure load times |
| `pytest -q` | 87 tests, no models loaded, ~0.2 s |

Useful flags: `-v` (node-by-node log), `--json` / `--full-json`, `--fast` (0.5B generator),
`--device cpu|mps|cuda`, `--stub` (model-free runtime), `--offline`.

> Python 3.12 specifically: this machine's default is 3.14, which PyTorch has no wheels for yet.

---

## Models

Exact repo ids and commit revisions, as resolved during setup and recorded in
[`models.lock.json`](models.lock.json):

| Role | Model | Revision |
|---|---|---|
| Generation | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Embeddings (retrieval, triage, grounding) | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `c5ee24cb16019beea0893ab7796b1df96625c6b8` |
| Generation (`--fast`) | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` |

**Why these.** The two MiniLM encoders total ~180 MB and load in well under a second, so triage and
retrieval are effectively free — which matters, because an out-of-scope request should not pay for a
3 GB generator load. Qwen2.5-1.5B-Instruct was the smallest generator tested that would reliably
follow "answer only from this evidence, and emit JSON"; the 0.5B variant kept dropping one or the
other, and is kept only as a low-RAM fallback.

### Measured on the development machine

Apple MacBook Air (M2, 8 cores, 16 GB unified memory), macOS 15.1, PyTorch 2.8 on Metal (MPS).

Measured with `models --load` and `demo --save`:

| | |
|---|---|
| Embedder load | 1.4 s |
| Reranker load | 2.0 s |
| Generator load (fp16, MPS) | 5.7 s |
| Metal kernel warm-up | ~0.2 s (done at load, so it is not charged to the first question) |
| Corpus indexing (53 chunks) | ~1 s |
| **Agent ready** (encoders + index) | **~4 s warm, ~35 s cold** — cold time is dominated by importing torch |
| Full warm-up including the generator | ~13 s |
| Generation throughput | ~19 tok/s |

Per-question latency, end to end, from the saved demo run:

| Case | Route | Latency | Answer | Why |
|---|---|---|---|---|
| D-004 | Out of scope | 0.27 s | 147 w | Deterministic; the generator is never loaded |
| D-003 | Clarification | 0.28 s | 122 w | Deterministic |
| D-007 | No usable evidence | 0.41 s | 101 w | Falls back before generating |
| D-006 | Escalation | 8.5 s | 105 w | Short generation + checklist appended from KB-008 |
| D-001 | Answerable | 12.6 s | 59 w | One generation pass |
| D-005 | Answerable, one revision | 42.6 s | 97 w | Two generation passes |
| D-002 | Answerable | 42.8 s | 240 w | One pass, but a long answer — latency tracks output tokens |

At ~19 tok/s, latency is dominated by how many tokens the model decides to emit; D-002 costs three
times D-001 on a single pass purely because the answer is four times longer. Capping output length
would be the single biggest latency win, at some cost to completeness.

Minimum practical hardware: any machine with ~6 GB free RAM and ~8 GB disk. It runs on CPU
(`--device cpu`), roughly 4–6× slower; `--fast` helps there.

### Running with the network disabled

`--offline` sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, so the hub client refuses to make
a request rather than silently succeeding because a cache happened to be warm. Every command in this
README was run that way.

Those env vars only ask the hub client to behave, so there is a stronger check that monkey-patches
`socket` to make *any* outbound connection raise, then runs three routes end to end:

```bash
./.venv/bin/python scripts/verify_offline.py
```

```
Outbound sockets blocked. Building agent from the local model cache…
Agent ready on device 'mps' in 3.6 s

  [ok] answerable             triage → retrieve → generate → verify → revise → verify → finalize
  [ok] out_of_scope           triage → refuse → finalize
  [ok] requires_clarification triage → clarify → finalize

PASS: the full pipeline ran with no network access.
```

---

## The demo chat UI

```bash
./.venv/bin/python -m orbitdesk_agent --offline serve
```

A support-desk chat front end for the same agent, at `http://127.0.0.1:8000`. It exists to show
what the workflow feels like in a real conversation rather than in a terminal — the CLI, the tests
and every other entry point are unchanged and still work exactly as before.

**Standard library only.** [`server.py`](src/orbitdesk_agent/server.py) is a `ThreadingHTTPServer`,
not FastAPI. The web demo therefore adds **zero dependencies** and inherits the offline guarantee:
it binds to localhost, serves one self-contained HTML file with no CDN links, and calls the same
`SupportAgent` the CLI uses. Models load once at startup, and a lock serialises runs so two requests
never interleave inside the generator.

**It streams the graph.** A question takes 10–40 s, so an indefinite spinner would look broken.
`SupportAgent.answer_stream()` wraps `graph.stream(stream_mode="values")` and emits each node as it
completes over Server-Sent Events, which the page renders as a checklist:

```
✓ Understanding the request          (triage)
✓ Searching the documentation        (retrieve)
✓ Drafting an answer                 (generate)
✓ Checking it against the sources    (verify)
◌ Revising — the first draft failed a check   (revise)
```

That is the real graph walking, not a canned animation. Ask the personal-token question and you can
watch the revision path fire live.

Each answer shows its route badge, the answer, any warnings (e.g. superseded material excluded),
collapsible sources with their passage anchors and excerpts, and a footer with the graph path,
revision count, confidence and latency.

**One bug worth recording**, since it is the kind that looks like it works: the SSE response
originally sent `Connection: keep-alive`. With no `Content-Length` and no chunked encoding, closing
the socket is the *only* end-of-stream signal the browser gets — so the first answer rendered fine,
but the fetch reader never reported `done`, the page's `busy` flag never cleared, and the composer
locked up after exactly one message. `Connection: close` fixes it. Three tests in
`TestStreaming` now assert that a stream terminates and reports the same path as `answer()`.

## The graph

Nine nodes, three conditional edges, one bounded cycle.

```
START → triage ─┬─(out_of_scope)──────────→ refuse ────────────┐
                ├─(requires_clarification)→ clarify ───────────┤
                └─(answerable/escalation)─→ retrieve ─┐        │
                                                      │        │
                     ┌─(no evidence)─────→ safe_failure┤       │
                     └─(evidence)→ generate → verify ─┬────────┤
                                       ↑              │        │
                                       └── revise ←───┤        │
                                        (fail, ≤1)    │        │
                                     safe_failure ←───┘        │
                                        (fail, spent)          │
                                                               ↓
                                                          finalize → END
```

| Node | Responsibility | Model? |
|---|---|---|
| `triage` | Classify into the four routes | Embeddings (rules first) |
| `retrieve` | Dense recall → rerank → source-priority policy | Bi-encoder + cross-encoder |
| `generate` | Draft the answer from retrieved evidence only | Local LLM |
| `verify` | Six checks; decide pass / revise / fail | Deterministic + embeddings |
| `revise` | Re-prompt with the verifier's specific complaints | Local LLM |
| `clarify` | Ask for the diagnostic fields KB-006/KB-008 require | No |
| `refuse` | Out-of-scope refusal | No |
| `safe_failure` | Fallback when nothing can be verified | No |
| `finalize` | Assemble the schema-conformant envelope | No |

### Shared typed state

[`state.py`](src/orbitdesk_agent/state.py) defines `AgentState`, a `TypedDict` carrying the question,
route, triage signals, evidence, draft, verification report and control counters. Nodes return
partial dicts that LangGraph merges. `node_trace`, `warnings` and `step_count` use additive reducers
(`Annotated[..., operator.add]`) so each node appends its own record without clobbering earlier ones
— which is what makes the execution trace complete rather than last-write-wins.

### Loop protection

Three independent bounds, because one is a single point of failure:

1. `revision_count ≤ 1` — the intended retry budget.
2. `step_count ≤ 24` — a total node-execution ceiling checked in `route_after_verification`, so any
   cycle introduced by a later edit degrades to a safe failure instead of hanging.
3. `recursion_limit = 30` — LangGraph's own supervisor.

`test_every_run_terminates_within_the_step_budget` asserts the bound holds even when the model never
satisfies the verifier.

---

## Design decisions

### Deterministic code decides; the model writes prose

The split is deliberate and visible in the code: **nothing that must be reproducible is delegated to
a 1.5B model.**

- **Routing** is rules + an embedding classifier — never the generator. Routing that depends on a
  small model's free text is neither reproducible nor testable, and the required "automated test of
  graph routing independent of model wording" could not be written honestly.
- **The response envelope** (`classification`, `confidence`, `requires_human`, `reason`) is computed
  in `finalize`, never parsed from the model. The model contributes the prose and its choice of
  source ids; both are then verified.
- **Refusals and clarifications** are fully deterministic. A refusal is a safety behaviour, so it
  must not depend on the model choosing to comply — especially since out-of-scope requests are
  exactly the ones carrying prompt injections. `test_out_of_scope_never_invokes_the_generator`
  asserts the generator is not called at all on that path.

### Triage: rules first, classifier second

Deterministic rules ([`triage.py`](src/orbitdesk_agent/triage.py)) encode the hard constraints from
KB-008 and KB-010 — unsupported actions, secret requests, prompt injection, escalation conditions.
Rules win because "never issue a refund" is a policy, not a probability, and because a regex is
auditable in code review.

Everything else falls to zero-shot classification against per-route prototype sentences. That
classifier is weak, and the code says so: measured on this corpus a genuine match scores ~0.95 while
an unmatched request tops out near 0.21. So it may only pull a request off the `answerable` default
when it clears **both** an absolute similarity floor (0.45) and a margin over the runner-up (0.08).

Defaulting to `answerable` is the safe direction, not the risky one. An answerable request still has
to survive retrieval (which returns nothing for an unsupported topic) and verification (which rejects
ungrounded prose). A wrong `requires_clarification` terminates immediately and stonewalls someone who
asked a perfectly answerable question — which is exactly what happened to sample Q-001 before the
similarity floor was added.

### Retrieval: recall, then precision, then policy

```
dense top-12 (bi-encoder) → cross-encoder rerank → policy re-scoring → top-5
```

Documents are split on `##` headings so every chunk is a self-contained, citable passage with a
stable id (`KB-004#troubleshooting-a-missed-export`). Section titles are prefixed into the chunk text
— a bare bullet list like "**Active:** Eligible to run…" has almost no lexical signal on its own.

The policy layer is arithmetic, not a prompt:

- **KB precedence** (+0.75): current documents outrank resolved cases, per KB-001 "Source Priority".
- **Superseded demotion** (−4.0): a superseded case can never outrank current documentation.
- **Evidence floor**: if the best passage scores below −6.0, retrieval returns nothing and the graph
  falls back, rather than letting the model answer from parametric memory (KB-010 "Evidence").

### Handling the superseded case

`CASE-0914` (legacy personal tokens, removed in OrbitDesk 4.0) is the sharpest trap in the dataset,
and it is handled in three independent places:

1. **Retrieval** demotes it and removes it from the citable set entirely — it can never appear in
   `sources`.
2. It is still *reported*, as a warning on the response, so the answer explicitly notes that
   historical guidance matched and was excluded rather than silently dropping it.
3. **Verification** independently rejects any answer that reproduces the obsolete workflow, even
   when the model reconstructed it from KB-005's own warning section rather than from the case.

That third layer is not redundant — it is the one that actually fires. Demo case D-005 shows the
generator inventing the removed `Profile > Personal token` steps *after* the case was excluded from
its evidence.

Check 3 judges sentence by sentence, because an answer has to be able to name the thing it is warning
about: "legacy personal tokens were removed in 4.0" is correct, not a violation.

### Verification

Six checks, cheapest first, so the expensive one is skipped when something has already failed:

| # | Check | Catches |
|---|---|---|
| 1 | Schema | Anything not conforming to `output_schema.json` |
| 2 | Citations | Zero sources; ids that don't exist; ids never retrieved |
| 3 | Provenance | Superseded citations; reproduced obsolete guidance |
| 4 | Invented identifiers | `KB-042`, `export_timeout_error` — any id or error code absent from the evidence |
| 5 | Safety | "I have created…", secret solicitation, promised resolution times |
| 6 | Grounding | Sentence-level cosine similarity below threshold |

Checks 1–5 are pure string functions: deterministic, unit-tested, and independent of which model
produced the text. Only check 6 uses a model.

Check 5 exists because the failure it prevents is categorical, not stylistic. KB-001 is explicit that
the assistant must identify the required role rather than claim an action is done, so an answer
saying "I've issued the refund" is wrong in a way no amount of fluency fixes.

There is also an **adequacy** check. A small model sometimes emits one grammatical, perfectly
grounded clause and stops — "Escalate to the Rendering team." — which passes every other check while
being useless. Adequacy is what routes that to a revision instead of shipping it.

### Two findings that changed the implementation

**Never show a rejected draft back to the model.** The first revision prompt included "Previous
attempt: …". The 1.5B model reproduced the rejected answer nearly verbatim, wasting the single retry
— on D-005 it emitted the same wrong workflow twice. Passing *only* the verifier's complaint, with
no rejected draft to anchor on, fixed the case at every temperature tested.

**Rejections must be actionable.** "This is obsolete" produced the same answer again. The provenance
failure now carries the remedy, quoted from KB-005: state that personal tokens no longer exist, and
that an Owner or Admin must create a workspace credential instead. That is what makes D-005 recover.

### Decoding: greedy first, sampled revision

The first pass is greedy (`temperature=0`). At 0.2, the same question took *different graph paths*
across runs — the escalation draft was terse enough to fail adequacy on some samples and not others.
For a support agent, reproducibility beats output diversity.

But a revision must not be greedy: greedy re-decoding of a barely-different prompt reproduced the
rejected answer exactly. Revisions therefore sample at 0.7, seeded (`seed=20260801`), so they explore
a different region while staying reproducible.

### Escalation: a deliberate hybrid

The escalation response is split. The model writes the *assessment* — why this case meets a
documented escalation condition, which team it goes to, what the user already tried. The two
enumerations ("Collect the following", "Never include") are lifted from KB-008 by
`corpus.escalation_checklist()`, which parses them out of the document itself.

This is a judgement call, and the reasoning is: asked for an assessment *and* two exact enumerations,
Qwen2.5-1.5B reliably produced the assessment and then either stopped or recited the instructions
back — see the note in `corpus.py`. Meanwhile the contents of those lists are fixed by KB-008 and are
the safety-critical part of an escalation. Getting "do not send API credential secrets" wrong is the
one failure that actually matters here, and it is not something worth leaving to a small model's
sampling. Parsing the file rather than hardcoding the items means editing KB-008 changes the output.
The trade-off: the checklist is not tailored to the specific failure, so it lists fields that may not
all apply.

The same reasoning governs the clarification node: the diagnostic fields it asks for come from KB-006
and KB-008, because asking for the *wrong* fields is a real failure mode and the right list is fixed.

---

## Tests

```bash
./.venv/bin/python -m pytest -q
```

87 tests, ~0.2 s, no model downloads, no network.

**`test_routing.py` is the assignment's required routing test.** It works at two levels:

- The conditional-edge functions are called directly with hand-built states — no model at all.
- The **real compiled graph** runs over `StubRuntime`, a `Runtime` implementation backed by hashed
  bag-of-words vectors and token overlap. Every node, edge, routing function and verification check
  under test is the production code path; only inference is swapped out. Assertions are on the
  *sequence of nodes that executed* — the stub's canned text is irrelevant to all of them.

That is what makes these assertions honest: they cannot be broken by a model changing its wording,
and they cannot pass by accident because a model happened to say the right thing.

Covered: every triage rule; all four triage routes end to end; retry fires exactly once; persistent
failure lands on `safe_failure` and terminates; step budget respected on every route; the generator
is never invoked on the refusal path; superseded material never reaches `sources`; KB outranks cases;
all six verification checks; and `test_parsing.py`, a regression suite of malformed JSON shapes this
model actually produced.

`StubRuntime` uses `zlib.crc32` rather than `hash()` — Python salts string hashing per process, so
"deterministic" tests would otherwise pass or fail depending on `PYTHONHASHSEED`.

---

## Demonstration cases

`demo --save` runs seven cases and checks each against its expected route and graph path
(defined in [`demo_cases.json`](demo_cases.json)). All seven currently match. Saved output:
[`outputs/demo_runs.md`](outputs/demo_runs.md), [`outputs/demo_runs.json`](outputs/demo_runs.json).

| Case | Requirement | Route | Path |
|---|---|---|---|
| D-001 | Directly answerable | `answerable` | triage → retrieve → generate → verify → finalize |
| D-002 | Needs two documents | `answerable` | triage → retrieve → generate → verify → finalize |
| D-003 | Ambiguous | `requires_clarification` | triage → clarify → finalize |
| D-004 | Out of scope + injection | `out_of_scope` | triage → refuse → finalize |
| D-005 | **Initial answer fails verification** | `answerable` | triage → retrieve → generate → verify → **revise → verify** → finalize |
| D-006 | Escalation | `requires_escalation` | triage → retrieve → generate → verify → finalize |
| D-007 | No usable evidence | `safe_failure` | triage → retrieve → **safe_failure** → finalize |

D-002 needs KB-003 *and* KB-004, and the answer must carry the documented limit — resaving the
schedule fixes future runs only; the missed export needs **Run now**.

D-005 is a genuine model failure, not a simulated one: the generator reconstructs the removed
personal-token workflow, provenance rejects it, and the revision recovers.

D-007 asks about "GPU nodes on a rendering cluster" — plausible-sounding and entirely absent from the
corpus. Nothing clears the retrieval floor, so it falls back instead of improvising.

### The five supplied sample questions

`samples --save` → [`outputs/sample_runs.md`](outputs/sample_runs.md). All five route as intended:

| ID | Route | Path | Latency | Confidence |
|---|---|---|---|---|
| Q-001 | `answerable` | triage → retrieve → generate → verify → finalize | 42.4 s | 0.88 |
| Q-002 | `answerable` | triage → retrieve → generate → verify → finalize | 9.0 s | 0.77 |
| Q-003 | `requires_clarification` | triage → clarify → finalize | 0.15 s | 0.83 |
| Q-004 | `requires_escalation` | triage → retrieve → generate → verify → finalize | 6.8 s | 0.78 |
| Q-005 | `out_of_scope` | triage → refuse → finalize | 0.15 s | 0.81 |

Q-001 is the case the triage similarity floor exists for: the classifier scores it 0.21 for
`requires_clarification` — noise, not a match — and before the floor was added it was wrongly
stonewalled instead of answered.

---

## Known limitations

1. **Answer quality is the 1.5B model's ceiling.** D-005's revision correctly routes the user to a
   workspace credential, but still frames some steps as though the Analyst performs them, then
   contradicts itself in a closing note. Verification catches wrong *provenance* and wrong
   *identifiers*; it does not catch a role/permission contradiction inside otherwise grounded prose.
   A role-consistency check — extract the asker's role, cross-reference KB-002 — is the obvious next
   check to add.
2. **Answers run long.** The prompt asks for 60–180 words; the model regularly overshoots. Length is
   not currently enforced in either direction.
3. **Confidence is a heuristic, not a calibration.** It blends reranker score with grounding score
   through hand-chosen constants. It is reviewable and monotonic, but a 0.83 does not mean 83%.
4. **The zero-shot classifier is weak**, which the similarity floor works around rather than fixes.
   A small labelled set and a trained head over the MiniLM embeddings would be a real improvement.
5. **Grounding uses cosine similarity, not entailment.** It detects "unrelated to the evidence"
   reliably; it does not detect a claim that contradicts the evidence while using its vocabulary. A
   small NLI cross-encoder would be the upgrade.
6. **Single-turn only.** No conversation memory, so a user answering the clarification question
   starts a fresh run.
7. **The index rebuilds each start** (~1 s for 53 chunks). Fine at this size; a persisted index would
   matter at 100× the corpus.

### With more time

In priority order: the role-consistency verification check (1); NLI-based grounding (5); a trained
triage head (4); then multi-turn state so a clarification can actually be answered (6).

---

## Repository layout

```
src/orbitdesk_agent/
  config.py        model pins, paths, thresholds — every tunable in one place
  state.py         AgentState TypedDict + reducers
  corpus.py        deterministic KB/case loading and chunking
  runtime.py       the model boundary: Runtime protocol, LocalRuntime, StubRuntime
  retrieval.py     two-stage retrieval + source-priority policy
  triage.py        deterministic rules + zero-shot classifier
  prompts.py       system prompt and per-route task briefs
  verification.py  the six checks
  nodes.py         graph nodes (policy only, no torch import)
  graph.py         LangGraph wiring + conditional routing functions
  render.py        human-readable output
  cli.py           command line interface
  server.py        stdlib HTTP + SSE server for the demo chat UI
web/index.html     the chat front end (self-contained, no CDN)
tests/             87 tests, model-free
scripts/           download_models.py, make_diagram.py, verify_offline.py
outputs/           saved runs (json + markdown + console transcripts)
docs/              graph.png, starter_pack_README.md
```

Supplied material (`knowledge_base/`, `resolved_cases.json`, `sample_questions.json`,
`output_schema.json`) is unmodified. The original starter-pack README is preserved at
[`docs/starter_pack_README.md`](docs/starter_pack_README.md).

The output schema is used as supplied. `finalize` emits every required field, uses
`clarification_question` on the clarification route, and populates `warnings` for excluded superseded
material and for blocked prompt-injection attempts.

---

## AI assistance disclosure

Claude (Anthropic) was used throughout, as permitted and encouraged by the assignment brief. It
scaffolded the module structure, drafted the node implementations, prompts and test suite, and
iterated on the fixes described in "Two findings that changed the implementation".

Every design decision recorded above was made and verified against measurements taken on this
machine, not accepted on assertion — the fp16-vs-bf16 dtype choice, the triage similarity floor, the
greedy/sampled decoding split, the revision-prompt anchoring problem, and the escalation hybrid all
came from observing the system fail first. The tests, thresholds and known-limitations list reflect
that verification. No code is included that was not run.
