# Design: the WeGrow requirements conversation

Requirements: `docs/REQUIREMENTS.md`. This document is the code level design
those requirements are built to. Ids in brackets tie each part to them.

## What it is

A conversation that elicits the requirements for a piece of automation or AI
from a business person, on any topic, in at most fourteen questions, and ends
with a requirements pack a developer can start from. The method is Heuer's
Analysis of Competing Hypotheses, reused from the readiness diagnostic
(`ai-readiness-diagnostic`, S5): the hypotheses compete, the evidence is read
for what it argues against, and the next question is the one that separates
the remaining hypotheses most. What competes here is not a cause but the
SHAPE the solution has to take, because the shape decides which requirements
matter [FR-06].

The three parts:

1. **The engine**, unchanged, pinned to a commit of the readiness repository
   (`ach-engine`): catalogue loading and validation, naive Bayes posterior in
   log space, expected information gain, the stop rule, leave one out
   sensitivity [NFR-03].
2. **The catalogue** (`catalogues/solution_shapes_v1.yaml`): eight competing
   shapes grouped by Davenport and Ronanki's three types of AI project (S12),
   seventeen diagnostic items with likelihood ratios, six capture slots, the
   requirement taxonomy (S8), and for each shape the slots that must be filled
   before development can start [FR-14].
3. **The conversation graph** (`wegrow/chat/`): one LangGraph turn that reads
   the message onto catalogue states AND extracts requirement statements, gates
   both on verbatim quotes and a second reading, updates the board, lets the
   controller choose, words the question, composes the reply, persists, and at
   the end assembles the pack [NFR-04].

## Reuse of the ACH programming methodology (S5), and what is new

Kept as is: catalogue as data; deterministic controller blind to conversation;
model jobs limited to reading words onto states, wording one question, and
narrating committed facts; every model stage as generate, gate, budgeted
refine, commit; quotes must be verbatim in the message; a second independent
reading of every quote; unknown never overwrites known; volunteered evidence
does not spend the budget; the board is hidden until the minimum readings
exist; idempotent replay by `(session_id, turn_seq)`.

New for this product:

- **Capture slots** [FR-02, FR-09]: catalogue items of kind `valuation` (the
  engine's word for items that do not move the posterior) with two states,
  `given` and `unknown`, and a `valuation_slot` naming the requirement slot.
  The engine already asks them only after the diagnosis settles and within the
  budget, which is exactly when a requirements interview should turn from
  "what shape" to "who owns it and what does done look like".
- **The extraction branch** [FR-02, FR-03, FR-08]: in parallel with
  classification, the message is read for requirement statements
  `{group, category, statement, quote}` under a constrained JSON schema whose
  enums are the taxonomy. Gate: quote verbatim in the message, statement at
  most thirty words, every number in the statement present in the quote,
  category in the taxonomy, not a duplicate (token Jaccard against existing
  statements at or above 0.8), and a second reading that the quote supports the
  statement. Weak work goes back once with findings, then is dropped.
- **Shape templates** [FR-09]: each hypothesis lists the item and slot ids it
  needs. At the end the leading shape's unfilled needs become open questions.
- **Per turn persistence and resume** [FR-10, FR-11, NFR-01]: the session row,
  observations, requirements and assistant turns are merged into the
  `Bartholdi` tenant on every turn; a session missing from the cache is
  reloaded from its row.
- **The page is served by the service** [FR-16]: one static page on the
  Microsoft house theme [NFR-11].

## Topology (`wegrow/chat/graph.py`)

```
ingest
  -> scope                         LLM: which open items does the message speak to (enum, max 6)
  -> [Send] classify x N           LLM per item: state + verbatim quote (constrained JSON)
  -> extract (parallel branch)     LLM: requirement statements with quotes (constrained JSON)
  -> verify                        LLM per claim and per requirement: does the quote support it
  -> ground_gate                   deterministic: quote in message, unknown never overwrites known,
       |                           duplicates dropped, numbers in statement must be in quote
       |-- pending unanswered and attempts < 2 --> refine_extract -> verify
       |-- weak requirements and attempts < 2 --> refine_requirements -> verify
  -> commit                        observations one per item; requirements keyed by hash; events
  -> ach_update                    deterministic: posterior, ranked, against_leader, would_change
  -> decide                        engine.controller.advance(questions_asked = turn_seq - 1)
       |-- not done --> word_question -> wording_gate --(weak, < 2)--> word_question
       |                 -> compose_reply -> reply_gate --(weak, < 2)--> compose_reply
       |                 -> persist -> END
       |-- done -----> conclude -> narrate -> narration_gate --(weak, < 2)--> narrate
                         -> persist -> END
```

`classify` fan out uses `langgraph.types.Send`. `extract` runs as a sibling of
the fan out from the same conditional edge, so both branches join at `verify`.

## State (`wegrow/chat/state.py`)

```python
class Claim(TypedDict, total=False):
    evidence_id: str; state_id: str; quote: str; confident: bool; source: str   # scope | refine
    why: str

class ReqCandidate(TypedDict, total=False):
    group: str; category: str; statement: str; quote: str; confident: bool; why: str

class Requirement(TypedDict, total=False):
    req_id: str          # sha256(session_id | group | category | normalised statement)[:16]
    seq: int             # display number R1, R2 ... in commit order
    group: str; category: str; statement: str; quote: str; turn: int; slot: str   # slot when from a capture item

class TurnState(TypedDict, total=False):
    session_id: str; turn_seq: int; topic: str
    message: str; history: list[dict]
    observations: list[dict]                 # {evidence_id, state_id, raw, turn}
    requirements: list[Requirement]
    pending: str | None; question_asked: str; prev_posterior: dict[str, float]
    candidates: list[str]
    claims: Annotated[list[Claim], operator.add]
    req_candidates: Annotated[list[ReqCandidate], operator.add]
    claims_verified: list[Claim]; reqs_verified: list[ReqCandidate]
    grounded: list[Claim]; dropped: list[dict]
    reqs_grounded: list[Requirement]; reqs_dropped: list[dict]
    extract_attempt: int; req_attempt: int; req_findings: list[str]
    committed_now: list[dict]; reqs_committed_now: list[Requirement]
    posterior: dict[str, float]; ranked: list; ach: dict; step: dict
    question: dict | None; wording_candidate: str; wording_attempt: int; wording_findings: list[str]
    reply: str; reply_candidate: str; reply_attempt: int; reply_findings: list[str]
    pack: dict | None; narration_candidate: str; narration_attempt: int; narration_findings: list[str]
    events: Annotated[list[dict], operator.add]
    finished: bool
```

## Node contracts

**ingest** reads `message`, `history`. Writes `message` capped at
`settings.max_input_chars`, `history` with the visitor turn appended, and
resets every per turn field. Emits nothing.

**scope** reads `message`, `observations`, `pending`. Lists the open items
(diagnostic and capture) plus the pending item; asks which the message answers.
Schema `{"items": [enum]}` maxItems 6. Pending is always included. On model
down: `[pending]` or `[]`. Writes `candidates`.

**fan_out** (conditional edge from scope): one `Send("classify", ...)` per
candidate plus one `Send("extract", ...)`; with no candidates and an empty
message, straight to `verify`.

**classify** reads one item and the message. An exact match on a state id or
label is recorded without a model call [FR-12]. Otherwise schema
`{"state_id": enum, "quote": string, "confident": boolean}`. On model down:
unknown, empty quote, not confident. Writes one Claim into `claims`.

**extract** reads the message and the taxonomy. Schema
`{"requirements": [{"group": enum, "category": enum, "statement": string,
"quote": string}]}` maxItems 6. Prompt: "list only what the person stated as a
need, a constraint, a fact about their data or an actor; quote the words;
never infer". On model down: `[]`. Writes `req_candidates`.

**verify** reads `claims`, `req_candidates`. For each quoted, confident claim
not yet verified: does the quote answer the item's question. For each
requirement candidate: does the quote state the statement. Option clicks and
unknowns skip the call. A `False` marks not confident with the reason. Writes
`claims_verified`, `reqs_verified`.

**ground_gate** deterministic. Claims: drop unknown, not confident, quote not
a whitespace and case folded substring of the message, or same state already
recorded. Requirements: drop quote not in message, statement over thirty
words, category outside the taxonomy, any number in the statement absent from
the quote, duplicate of an existing or already grounded statement (Jaccard of
word sets at or above 0.8). Writes `grounded`, `dropped`, `reqs_grounded`,
`reqs_dropped`, `req_findings` (the reasons, for the refine prompt).

**after_ground** edge: pending set, uncovered, `extract_attempt < 2` ->
`refine_extract`; else any requirement dropped for a repairable reason
(length, number, category) and `req_attempt < 2` -> `refine_requirements`;
else `commit`.

**refine_extract** re-reads the message against the pending question only,
source `refine`, `extract_attempt += 1`. Goes back through `verify`.

**refine_requirements** re-runs extraction with the findings appended as "do
not", `req_attempt += 1`. Back through `verify`.

**commit** merges `grounded` into `observations` (last known wins; pending
still uncovered is recorded unknown); assigns `req_id` and `seq` to each
grounded requirement and appends to `requirements`; a capture slot answered
`given` also becomes a requirement of the slot's category with the quote as
statement. Emits one `evidence` event per observation and one `requirement`
event per requirement.

**ach_update** deterministic: `view()` as in the readiness `ach.py`. Emits
`hypotheses` with `ready` true only when known diagnostic readings reach
`min_questions` [FR-07].

**decide** `advance(cat, observations, questions_asked = max(0, turn_seq - 1))`.
Writes `step`.

**word_question**, **wording_gate**: as S5. Gate rules: non empty, one
sentence under forty words ending in a question mark, key nouns of the
canonical prompt preserved, no hypothesis name, none of the leak words. Two
attempts then canonical. Emits `question` with the options and the budget.

**compose_reply**, **reply_gate**: as S5, with the readings of this turn AND
the requirements captured this turn as the allowed facts. Fallback
"Noted. " plus the question.

**conclude** deterministic: `pack = build_pack(cat, ext, observations,
requirements, step)`: ranked shapes with probabilities, leader and co
travelling with their summaries, `against_leader`, `load_bearing` (leave one
out), the matrix, the requirements grouped by group then category, open
questions = leading shape's needs not observed as known plus captured
`open_question` rows, `questions_put`, `stop_reason`. Emits `pack`.

**narrate**, **narration_gate**: write the pack summary for the visitor in
under 180 words from the facts only. Gate: only the leader and co travelling
names, only numbers in the facts, mentions the count of captured requirements
and of open questions. Fallback template. Emits `reply` with `final: true`.

**persist** appends the assistant turn to `history`, sets `prev_posterior`,
and writes the session, the new observations, the new requirements and the
assistant turn to the lakehouse through `wegrow/store.py`. A failed write is
logged and emitted as `{"type": "warning", "message": "not_stored"}`; the turn
still completes [FR-13].

## Grounding rules, one owner (`wegrow/chat/grounding.py`) [NFR-03]

`norm(s)`, `quote_in(message, quote)`, `numbers(s)`, `words(s)`,
`jaccard(a, b)`, `is_duplicate(statement, existing, threshold=0.8)`,
`statement_ok(statement, quote, max_words=30)` returning findings. Nothing else
in the code base re-implements these.

## Persistence (`wegrow/store.py`) [FR-11, NFR-01]

Tenant `Bartholdi`, `settings.lakehouse_uri` =
`/mnt/projects/Deathstar-Lakehouse/lance/Bartholdi`. All writes are
`merge_insert(key)` (update all when matched, insert when not).

| Table | Key | Columns |
|---|---|---|
| `wg_sessions` | `session_id` | session_id, created_at, updated_at, turn_seq, topic, pending, question_asked, finished, stop_reason, ip_hash, catalogue_id, catalogue_version, leader, leader_probability, questions_put, n_requirements, posterior_json, state_json (observations, requirements, history, prev_posterior, last_events) |
| `wg_observations` | `key` = session_id:evidence_id | session_id, evidence_id, state_id, quote, turn, updated_at |
| `wg_requirements` | `key` = session_id:req_id | session_id, req_id, seq, group, category, statement, quote, slot, turn, created_at |
| `wg_turns` | `key` = session_id:seq | session_id, seq, role, text, evidence_ids_json, req_ids_json, created_at |

`state_json` makes resume exact [FR-10]. The visitor's words ARE stored, as the
quotes, because they are the evidence the requirements rest on (S3); the page
says so up front [NFR-15]. No name, email or company is asked.

Table existence is tested by opening, not listing (LanceDB paginates listings;
the readiness repository was bitten by this).

## HTTP and SSE contract (`wegrow/api.py`) [NFR-08]

```
GET  /                          the page
GET  /theme.css                 the selected theme (WG_THEME: microsoft | wegrow)            [FR-19]
GET  /health                    on the box or the tailnet: {ok, model, model_ready, catalogue, hypotheses,
                                 items, slots, lakehouse: {ok, tables}, voice, sessions_open};
                                 through the tunnel (cf-connecting-ip present): {ok, model_ready, voice_ready}
GET  /catalogue                 hypotheses (id, name, group, summary), taxonomy, budget. No likelihoods.
POST /session  {topic?}         -> {session_id, opener, question{evidence_id,text,options}, needed, budget,
                                    voice{ready, max_seconds}, model_ready, topics[]}
POST /turn     {session_id, message, turn_seq}   -> text/event-stream
POST /transcribe?session_id=    body: the recorded clip (audio/webm, audio/mp4, audio/ogg)
                                -> {text, language, language_probability, seconds, took_s}
                                404 no session, 409 finished, 503 voice not ready, 413 over
                                the byte cap, 422 undecodable or over the length cap  [FR-18]
GET  /pack/{session_id}.json    the pack, 404 until finished
GET  /pack/{session_id}         printable page
```

Events, one JSON object per `data:` line, in emission order:

```
{"type":"evidence","evidence_id","prompt","state_id","label","quote","unknown","kind"}
{"type":"requirement","req_id","seq","group","category","statement","quote","slot"}
{"type":"hypotheses","ready","ranked":[{id,name,group,probability,delta}],"leader",
 "against_leader":[{evidence_id,prompt,label,ratio}],"would_change":[{evidence_id,prompt,gain}],
 "readings","needed"}
{"type":"progress","stage": reading|checking|writing,"detail","elapsed_s"}                   [FR-23]
{"type":"question","evidence_id","kind","text","options":[{id,label}],"expected_gain","asked","budget"}
{"type":"reply","text","final"?}
{"type":"pack", ...pack}
{"type":"warning","message": not_stored | model_down}                                        [FR-25]
{"type":"error","message"}
{"type":"done","session_id","asked","budget","finished","stored","language","topics","seconds"}
```

Turn `n` must be `session.turn_seq + 1`; `n == session.turn_seq` replays
`last_events`; anything else is 409. A finished session answers 409 to a new
turn. Limits: sessions and turns per client per window, generation semaphore,
input cap, session TTL two hours in cache, forever in the lake.

## Domain packs and topics [FR-22]

`WG_DOMAIN_PACKS` names one or more YAML files merged at load. A pack carries
`topics`, each with `owner`, `keywords` and `evidence` (deeper capture slots,
`kind: valuation`). A conversation is matched to topics from its few words at
open and from the opener message at turn one (`match_topics`, whole word
keywords, no model). `catalogue(topics)` and `extension(topics)` return the
merged view for that conversation: the base plus the matched topics' slots,
added to every shape's needs. The pack lists unfilled topic slots and, in
`asks`, the topic's owner with what the conversation still lacks.

## The pack's open questions and asks [FR-20] [FR-21]

`open_questions` in order: classes with no requirement stated (with the base
slot that fills each, `class_unstated`), matched topics' unfilled slots
(`topic_slot`), the leader's unfilled needs (`unfilled_need`), what the visitor
said they do not know (`stated`). Every entry carries `answered_by`, the role
from the catalogue's `answered_by`. `asks` groups them by role, the sponsor
first, then adds one entry per matched topic with its owner.

## Failure modes

- Model down: scope `[pending]`, classify unknown, extract `[]`, verify skipped,
  commit records the pending item unknown, controller proceeds, wording and
  reply fall back, narration falls back to the template. Zero model calls
  succeed and the conversation still ends with a pack of what was clicked.
- Model invents a quote: dropped, reason kept in `dropped`.
- Model returns a statement with a number the quote lacks: dropped, refined
  once with the finding.
- Lakehouse down: warning event, turn completes, session lives in cache only
  until the next successful write.
- Visitor corrects an earlier answer: the state is replaced, the earlier
  requirement stays (a correction is itself a requirement statement) and the
  pack shows both with their turns.
- Visitor asks a question instead of answering: refine yields unknown, the
  pending item is recorded unknown, the reply moves on.
- Speech model not loaded (disabled, still loading, failed): `/session` says
  voice is not ready, the page shows no Speak control, typing works. A clip
  the recogniser cannot use answers 4xx with a reason and the page tells the
  visitor to try again or type. A misheard word is the visitor's to correct
  before sending: the transcript is never sent by itself. [FR-18] [NFR-16]

## Idempotency and re-run semantics

- The observation log is the state; the posterior is a pure function of it.
- `req_id` is a content hash so the same statement in the same session is one
  row however many turns repeat it.
- Persist is merge on key; replay by `(session_id, turn_seq)` serves stored
  events; resume rebuilds the cache entry from `state_json`.

## Acceptance tests

1. Planted scenarios (`tests/scenarios.py`): three unrelated businesses, each
   scripted to answer with the state labels of one shape; the pack's leader is
   the planted shape [FR-04, FR-06].
2. Grounding: quote not in message dropped; number not in quote dropped;
   duplicate dropped; unknown never overwrites known [FR-08].
3. Capture: a message answering an item in passing removes it from later
   questions; a captured requirement appears once [FR-02].
4. Budget: no conversation exceeds fourteen questions [FR-05].
5. Board hidden until min readings [FR-07].
6. Gates: wording, reply, narration fallbacks [NFR-09].
7. Model down: whole conversation completes [FR-13].
8. Idempotent replay and store convergence [FR-10, NFR-01].
9. HTTP: opener, streamed turn, replay, closed door, no likelihoods in
   `/catalogue`, input cap [NFR-06].
10. Theme tokens present [NFR-11]; copy free of dashes and bars [NFR-12].
11. Traceability at 100 percent both ways [NFR-14].
12. Graph shape: node set and loop edges [NFR-04]; purity: no topic vocabulary
    in code [NFR-05].
