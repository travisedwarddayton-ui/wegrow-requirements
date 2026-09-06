# Requirements: the WeGrow requirements conversation

Every requirement below carries a source. Nothing here was invented for the
build; where a line is an engineering decision it says so and names the rule it
follows. Requirement ids are the keys of the traceability check
(`ops/trace_graph.py`, run by `tests/test_traceability.py`): every FR and NFR
must be implemented and tested under its id, and every visible element of the
page must carry the id of the requirement it serves. That check is the
definition of "100 percent grounded" for this repository.

## Sources

| Id | Source | Where |
|---|---|---|
| S1 | Bartholdi planning call, Friday 4 September 2026, Travis's own words at 12:38 to 12:40 and Arno's at 12:40 and 12:48 to 12:49 | `Bartholdi.conversations` row `meeting:07b70e2f9cf10a63c0a52c4a`; transcript `~/live-transcribe/sessions/20260904-122625/transcript.txt` |
| S2 | Arno's opener on the same call: "if you started to take some step in what we're speaking about the chat interface" (12:27:13) | same row |
| S3 | Travis, 26 August 2026 recording, 19:51: "I don't want it to manufacture a data requirement. I want it to find a requirement and I want to draw it back to what the source was. Then validate those requirements." | `~/live-transcribe/sessions/20260826-121644/transcript.txt` |
| S4 | Travis's eight architectural hard rules (idempotency, scalability, modularity, LangGraph first, no band aids, security, operationalisation, microservice) | memory `feedback_architecture_is_hard_requirement` |
| S5 | The ACH conversation design and state, the methodology this repository reuses | `ai-readiness-diagnostic/docs/DESIGN_ACH_CHAT_2026-09-05.md`, `docs/STATE_20260905_ACH_CHAT.md` |
| S6 | Microsoft house theme, grounded on the live www.microsoft.com by computed styles in headless Chromium on 2026-08-24 | `ai-readiness-diagnostic/docs/STATE_20260901_BUILD.md`, tokens in `realtimedata-site/public/roadmap.html` |
| S7 | Travis's instruction of 6 September 2026: build the app on the Microsoft theme, reuse the ACH programming methodology, verify the requirements are 100 percent grounded in the functional and non functional requirements, publish permanently as wegrow.realtimedata.ai via Cloudflare | this session's prompt |
| S8 | The requirements taxonomy already in use for Bartholdi work: ISO/IEC/IEEE 29148 shaped groups (stakeholder, driver, use case, functional, data, open question) in `Billecart.requirements`; SEI quality attribute scenarios in `Beta.qaw_scenarios` for the non functional side | Deathstar-Lakehouse |
| S9 | Tenant rule: work about Bartholdi goes in the `Bartholdi` tenant, namespaced by table prefix; no new tenant without consent | memory `feedback_one_lakehouse_hard_rule` |
| S10 | Inference runs on the local model on the 4090 (`qwen3-30b`, vLLM, :8000); no Claude API inside a node | memories `local_llm_server`, `feedback_no_api_self_calls`, `feedback_pytorch_always_gpu` |
| S11 | No em dashes, vertical bars or dash punctuation in copy that goes out under Travis's name | memory `feedback_no_bars_or_dashes_in_copy` |
| S12 | Davenport and Ronanki, "Artificial Intelligence for the Real World", Harvard Business Review, January to February 2018: three types of AI project, process automation, cognitive insight, cognitive engagement | published article, used to group the competing hypotheses |
| S13 | Heuer, Psychology of Intelligence Analysis, CIA Center for the Study of Intelligence, 1999, chapter 8 | the method |
| S14 | Arno, same call, 12:40:33: "if the UX looks good next week, then we have time to feed it with more context coming from the Bartholdi expertise so that it goes two levels deeper on a couple of topics" | S1 row |
| S15 | Hostnames on realtimedata.ai are served through the `apostles` Cloudflare named tunnel; origin apps bind loopback; geo rules gate proxied hosts | memory `infra_apostles_cloudflare` |
| S16 | Travis, same call, 12:39:28: "That was my agreed upon deliverable" and 12:48:04 Arno: "Monday, we will review together your skeleton" | S1 row |
| S17 | Travis, 6 September 2026, later the same day: "make a voice dictation option so that the person can speak to the requirements" | this session's prompt |
| S18 | Travis, 6 September 2026, on where transcription runs: "we can use CPU for voice transcription, and the qwen model for generating responses"; the 4090 holds the Qwen server at its memory ceiling | this session's prompt; memory `local_llm_server` |
| S19 | The transcription procedure already built on this box: faster-whisper, `small`, int8, a fixed thread count, HF cache at `/mnt/projects/cache/huggingface` | `~/live-transcribe/live_transcribe.py`; memory `project_live_transcribe` |
| S20 | The gap audit of 6 September 2026 (`docs/GAPS_2026-09-06.md`, `ops/gap_audit.py`): twelve gaps with evidence, and Travis's instruction that followed: "use a logical process to address each gap as an engineer. then verify the fix such that we have 100% fix" | this session |
| S21 | Bartholdi and WeGrow write in French: Yves's calendar invitations ("Invitation mise à jour", 4 September 2026 09:36) and Arnaud's design mail are French; the audit's French opener was answered in English | `Bartholdi.conversations`; `docs/GAPS_2026-09-06.md` gap 7 |
| S22 | Arnaud Sliwa, 21 August 2026, "Design system for the app": `wegrow-tokens.css` (sha256 72d252d2c24e8a26...), read from the running WeGrow application on 20 August 2026; copy in `docs/wegrow-tokens.css` | `Bartholdi.mail_attachments` |
| S23 | The model server the conversation depends on is a hand launched process on a shared card; other workflows take the card by design (memories `feedback_gpu_priority_content_render`, `infra_gpu_swap_service`, `infra_gpu_cross_session_kill`) | this box, 6 September 2026 |

## Functional requirements

### FR-01 Conversational elicitation
Statement: The visitor writes in their own words. Each turn the system replies in one or two plain sentences and puts at most one question. There is no form and no fixed script.
Source: S1, Travis 12:40:19: "it's not a workflow, like it's not asking you questions. It's very conversational."
Acceptance: a turn yields exactly one `question` event or, when finished, none; the reply contains the question verbatim.

### FR-02 Capture requirements from any message and never ask again
Statement: Every message is read for requirement statements. Each captured statement is saved with the verbatim words it rests on. A catalogue item answered in passing is recorded as observed and is never put as a question afterwards.
Source: S1, Travis 12:40:19: "if during the conversation it captures that requirement, it'll save it. And then you won't have to ask for it again." S3 for the verbatim source.
Acceptance: an item observed from free text does not appear as a later question; a captured requirement appears once with its quote.

### FR-03 Requirement classes from business to data
Statement: Captured requirements are classified into the taxonomy already used for Bartholdi work: stakeholder (actor), driver (business driver), use case, functional, data (source, type, quality, consumer, information need, constraint), non functional (quality attribute), open question.
Source: S1, Travis 12:40:02: "from data requirements to business requirements." S8 for the taxonomy.
Acceptance: the extractor's output schema is the taxonomy enum; anything outside it is rejected at the gate.

### FR-04 Generic across topics
Statement: The logic and prompts carry no domain vocabulary. Everything specific to a subject lives in the catalogue file. The same build serves a sales, pricing, master data or any other topic.
Source: S1, Travis 12:40:02: "it works for all topics ... I'm not overfitting the model to the problem. It is generic enough." Memory `feedback_no_overfitting`.
Acceptance: planted scenarios from at least three unrelated businesses each recover their planted solution shape through the same code path.

### FR-05 Fourteen questions at most
Statement: A conversation puts at most fourteen questions and ends with a requirements pack. Evidence volunteered in free text does not spend the budget.
Source: S1, Travis 12:40:02: "within 14 questions, you're going to get enough requirements to begin development." S5 for the budget rule.
Acceptance: no scripted conversation exceeds `max_questions`; the catalogue sets it to 14.

### FR-06 Competing hypotheses choose the next question
Statement: The competing hypotheses are the shapes the solution could take. The next question is the unasked item with the highest expected information gain over the current posterior, chosen by the deterministic controller. The model never chooses the question.
Source: S7 "reuse the ACH programming methodology"; S5; S13.
Acceptance: the same observation log always produces the same next question; the wording call receives no posterior.

### FR-07 The hypothesis board
Statement: Once the catalogue's minimum number of known readings exists, the page shows every hypothesis ranked with its probability and its change since the last turn, the recorded readings that argue against the leader, and the unasked questions that would most change the conclusion. Before that minimum nothing is ranked.
Source: S5, including Travis's 2026-09-05 correction that no explanation is shown before enough has been gathered.
Acceptance: the `hypotheses` event carries `ready: false` and an empty ranking until `min_questions` known readings exist.

### FR-08 Grounding gate with a second reading
Statement: A reading or a requirement survives only if its quote appears verbatim in the message, an independent second reading confirms the quote supports it, an unknown never overwrites a known state, and a duplicate of an existing requirement is dropped.
Source: S3: "find a requirement and draw it back to what the source was. Then validate those requirements." S5.
Acceptance: a claim with a quote not in the message is dropped with the reason recorded; a duplicate statement is not added twice.

### FR-09 The requirements pack
Statement: When the conversation ends the system produces the pack: the leading solution shape and the one that travels with it, the captured requirements by class with their quotes, the open questions (the leading shape's unfilled slots plus explicit open questions), the evidence matrix, and how many questions were put. The pack is available as JSON and as a printable page.
Source: S1, Arno 12:49:02: "Monday you come with your demo, but you also come by saying like, Yves, I need all those elements to fit the sales model." S3.
Acceptance: `GET /pack/{session_id}.json` and `GET /pack/{session_id}` answer for a finished session and contain every committed requirement.

### FR-10 Session lifecycle with idempotent turns and resume
Statement: A session is opened, advanced one turn at a time with events streamed as they happen, a repeated turn number replays the same events without running the graph, and a session survives a service restart by reloading from the lakehouse.
Source: S4 rules 1 and 7.
Acceptance: two calls with the same `(session_id, turn_seq)` return identical events; after the in memory store is cleared the next turn continues from the persisted log.

### FR-11 Persistence into the Bartholdi tenant
Statement: Sessions, observations, requirements and assistant turns are written to the `Bartholdi` tenant of the Deathstar-Lakehouse in tables prefixed `wg_`, on every turn, with merge keys so a rewrite converges.
Source: S9; S1 "it'll save it".
Acceptance: re-persisting the same session produces the same row counts.

### FR-12 Answer by option or in words
Statement: Every question offers the catalogue's answer options as buttons as well as the free text box; an option click is recorded without a model call.
Source: S5 (option clicks verify themselves); FR-01.
Acceptance: a message equal to an option label is classified deterministically with the label as its quote.

### FR-13 Coherent with the model down
Statement: If the local model is unreachable, every turn still completes: readings fall to unknown, questions fall to their canonical wording, replies to authored text, the pack to a template. Nothing is invented.
Source: S5 failure modes; S4 rule 7.
Acceptance: the model down test completes a whole conversation with every model call raising.

### FR-14 Catalogue as data with a domain pack extension point
Statement: Hypotheses, evidence items, capture slots, the requirement taxonomy and each hypothesis's required slots live in one YAML file. Deeper questions for a topic are added as data, not code.
Source: S14; FR-04.
Acceptance: the service loads the catalogue path from configuration and rejects an invalid file at start.

### FR-15 Health endpoint
Statement: `GET /health` reports whether the model is serving, the catalogue id and version, the number of hypotheses and items, the lakehouse table state and the open session count.
Source: S4 rule 7.
Acceptance: the endpoint answers 200 with those fields.

### FR-16 Published at wegrow.realtimedata.ai
Statement: The service is a systemd user unit bound to 127.0.0.1:8149, exposed as wegrow.realtimedata.ai through the existing `apostles` Cloudflare tunnel with a proxied CNAME, and serves its own page at `/`.
Source: S7; S15.
Acceptance: `https://wegrow.realtimedata.ai/health` answers from the unit; the unit is enabled.

### FR-17 Skeleton for Monday's review
Statement: The page states plainly what it is, how many questions it will put, and that what is written is kept as the record, so it can be reviewed by the Bartholdi team as the skeleton.
Source: S16; S2.
Acceptance: the opener and the page header carry those three facts.

### FR-18 Voice dictation
Statement: The visitor can speak an answer instead of typing it. A Speak control records in the browser; the recording is transcribed on this server and the words are placed in the text box, where the visitor checks them, corrects anything misheard, and sends them. A dictated answer then goes through the same turn as a typed one. When voice is unavailable the control is not shown and typing continues to work; a failure during dictation says so and the visitor can type.
Source: S17. The check before sending follows S3 (a requirement is drawn back to the visitor's verbatim words, so the words must be the visitor's, not the recogniser's).
Acceptance: `POST /transcribe` returns the words for a live session; the page shows the control only when the session reports voice ready; the control and the text box carry the id; the transcript is put in the box and not sent by itself.

### FR-19 The look is a choice between two grounded themes
Statement: The page and the pack are served with one of two theme files at `/theme.css`, chosen by configuration: the Microsoft house theme (default, S7) or the WeGrow theme built from Arnaud's token file (S22). The WeGrow file carries only values from that source; where the source flags a defect or a contrast failure it uses the value the source names as the fix. Both themes use the same variable names, so the page needs no change to switch.
Source: S2 (Arno's question whether the design elements were useful), S22, S20 gap 2.
Acceptance: `tests/test_theme.py` compares the WeGrow theme's tokens to `docs/wegrow-tokens.css` and checks the route serves the selected file.

### FR-20 Every open question names who can answer it, and the pack says what is needed from whom
Statement: Each catalogue item carries the role in the business that can answer it (sponsor, process owner, the person who does the work today, system owner, finance). The pack groups its open questions by that role and, for each topic the conversation matched, lists the topic's owner and what the conversation still lacks for it. This is the list Travis brings on Monday, produced by the system.
Source: S1, Arno 12:49:02: "Yves, I need all those elements to fit the sales model. Arno, I need all those elements about the pricing model"; S20 gap 3.
Acceptance: `tests/test_domain_packs.py`: the asks group every open question under a role and add one entry per matched topic with its owner.

### FR-21 The classes a developer needs are filled or named open
Statement: Three capture slots put in words what the extractor may not have caught: what it must do step by step (functional), which records, documents or systems it reads and where they live (data), one real occasion of use (use case). Every shape needs them. When a conversation ends with a class that has no requirement, the pack lists that class as an open question with the question that fills it and who can answer it. Nothing is manufactured to fill a class.
Source: S1, Travis 12:40:02: "enough requirements to begin development from data requirements to business requirements"; S3; S20 gap 6.
Acceptance: `tests/test_pack_classes.py`: a pack with no functional requirement carries a `class_unstated` open question for it; the catalogue's valuation slots include the three; the live audit reports every class captured or listed.

### FR-22 Domain packs: two levels deeper as data
Statement: A second YAML file (or several) named in configuration is merged at load. A pack carries topics; each topic names its owner at the client, the words that recognise it, and its deeper capture slots. A conversation is matched to topics from the visitor's few words and first message, deterministically; a matched topic's slots are added to that conversation's catalogue, put by the controller like any slot, and listed in the pack when unfilled. An invalid pack is rejected at start. The Bartholdi pack v0.1 holds the three topics and owners from the call and no deeper questions yet, because those come from the owners.
Source: S14; S1 12:41:00 (master data with Raphael); S20 gap 4.
Acceptance: `tests/test_domain_packs.py`: a fixture pack's slot appears in the merged catalogue only for its topic; keyword matching; rejection of a colliding slot; the Bartholdi pack loads with Yves, Arno and Raphael.

### FR-23 The visitor sees what is happening while a turn runs
Statement: A turn streams progress events (reading, checking, writing) with the seconds elapsed, and the done event carries the turn's total seconds. The page shows the stage while it waits. Latency is measured per turn in the record, not promised.
Source: S1, Travis 12:40:19 "It's very conversational"; S20 gap 8; NFR-10.
Acceptance: `tests/test_progress.py`: a turn's event stream carries progress events in order and a done event with seconds.

### FR-24 The visitor's language
Statement: The language of the first message is read once and kept for the conversation. Questions, replies, requirement statements and the closing summary are written in that language; quotes are always the visitor's words. The gates apply in that language (counts as words in English or French). Canonical questions and the authored fallback stay English.
Source: S21; S20 gap 7.
Acceptance: `tests/test_language.py`: a French opener sets the language, every writing prompt carries the language line, the narration gate accepts French number words.

### FR-25 The visitor is told when the reader is down
Statement: When the local model is not serving, the session response and the first event of every turn say so, and the page shows a banner: answers are recorded but nothing is read. The turn still completes (FR-13).
Source: S4 rule 7; S23; S20 gap 1.
Acceptance: `tests/test_model_down.py`.

## Non functional requirements

### NFR-01 Idempotency
Statement: Re-running a turn converges: observations are one row per item, requirements are keyed by a content hash, session rows are merged on the session id, events are replayed from the stored last turn.
Source: S4 rule 1.
Acceptance: `tests/test_chat.py::test_idempotent_turn` and `tests/test_store.py`.

### NFR-02 Scalability
Statement: The graph holds no state between turns; the session cache is a TTL cache in front of the lakehouse; concurrent generations are capped by a semaphore sized to the single GPU; rate limits are per client.
Source: S4 rule 2; S10.
Acceptance: the settings expose the caps; the API rejects over limit with 429 and queues with a bounded wait.

### NFR-03 Modularity
Statement: The ACH engine is a pinned dependency and is not modified. Catalogue data is separate from logic. The page is static and talks to the API over a documented contract. Each rule has one owner module (grounding in `wegrow/chat/grounding.py`, wording gates in `wegrow/chat/nodes.py`).
Source: S4 rule 3.
Acceptance: `requirements.txt` pins `ach-engine` to a commit; no file under `wegrow/` imports from the readiness app.

### NFR-04 A genuine LangGraph
Statement: The turn is a `StateGraph` with Send fan out for classification, a parallel extraction branch, gates that return findings, budgeted refine loops, and conditional edges; not a router around one model call.
Source: S4 rule 4; memory `feedback_genuine_langgraph_decomposition`.
Acceptance: `tests/test_graph_shape.py` asserts the node set and the loop edges.

### NFR-05 No band aids
Statement: No per topic branches, no special cased strings; every gate is a general rule over the catalogue.
Source: S4 rule 5.
Acceptance: the code review of `wegrow/` finds no hypothesis or topic name outside the catalogue file (`tests/test_purity.py`).

### NFR-06 Security and isolation
Statement: Sessions are isolated by unguessable ids; the visitor's IP is stored only as a salted hash; the origin binds loopback; CORS is restricted to the published origin; input length is capped; the likelihood matrix is never served to a browser; no secret lives in the repository.
Source: S4 rule 6.
Acceptance: `tests/test_http.py` checks the caps and the absence of likelihoods in `/catalogue`.

### NFR-07 Operability
Statement: A systemd user unit with `Restart=always`, an environment file outside the repository, structured logs, a health endpoint, and an idempotent publish script for the hostname.
Source: S4 rule 7; S15.
Acceptance: `systemd/wegrow-requirements.service`, `scripts/add_subdomain.py --dry-run` is a no op when published.

### NFR-08 Microservice
Statement: Independently deployable on its own port with an HTTP and SSE contract documented in `docs/DESIGN.md`; no shared process with any other service.
Source: S4 rule 8.
Acceptance: the unit runs alone; the contract section exists.

### NFR-09 Every model output is gated
Statement: A worded question must keep the canonical meaning, be one sentence under forty words and name no hypothesis. A reply must contain the question verbatim, stay under ninety words, use no number absent from its inputs and promise nothing. The pack narration may name only hypotheses in the result and numbers in the facts. Each gate sends weak work back at most twice, then commits the authored fallback.
Source: S5.
Acceptance: `tests/test_gates.py`.

### NFR-10 Latency on the local GPU
Statement: A turn runs up to nine model calls; the measured cost on the 4090 is recorded in `docs/STATE_*.md` after a live run, not promised.
Source: S5 observed figures; S10.
Acceptance: the live run script prints per turn seconds; the state document carries them.

### NFR-11 Microsoft house theme
Statement: The page uses the grounded tokens: link and CTA `#0067B8`, primary `#0078D4`, hover `#106EBE`, press `#005A9E`, heading ink `#0E1726`, text `#262626`, muted `#616161`, panel `#F5F5F5`, gray `#F2F2F2`, tint `#EFF6FB`, line `#E3E3E3`; Segoe UI with Selawik fallback; border radius 0 everywhere; the four masthead squares `#F25022 #7FBA00 #00A4EF #FFB900`.
Source: S6; S7.
Acceptance: `tests/test_theme.py` reads the tokens out of `static/theme.css`, the only owner, and checks both pages link it.

### NFR-12 Copy without dashes or bars
Statement: No em dash, en dash or vertical bar appears in any visitor facing string in the page or in authored fallback text.
Source: S11.
Acceptance: `tests/test_copy.py` scans the page and the authored strings.

### NFR-13 Local inference only
Statement: All model calls go to the OpenAI compatible endpoint of the local vLLM server on the 4090, model `qwen3-30b`; constrained JSON decoding for every structured call; thinking disabled.
Source: S10.
Acceptance: the LLM adapter has one base URL from settings and no other client.

### NFR-14 Traceability at 100 percent
Statement: Every FR and NFR id appears in at least one implementation tag and one test tag; every visible element of the page with a `data-req` attribute names an existing id; every interactive element carries one. The check is a graph (`ops/trace_graph.py`) and fails the suite below 100 percent.
Source: S7: "verify such that the requirements 100 percent grounded in the functional and non functional requirements."
Acceptance: `tests/test_traceability.py` passes only at 100 percent on both directions.

### NFR-15 Privacy posture stated to the visitor
Statement: The opener tells the visitor that what they write is kept as the record of the requirements; the page asks for no name, no email and no company.
Source: S4 rule 6; FR-17.
Acceptance: the opener text contains the statement; the page has no identity fields.

### NFR-17 Watched in production
Statement: A user timer runs a watchdog every two minutes: the unit is active, the model answers, voice is ready, the public host answers. On a change of state it writes the state file and sends one mail through the box's Proton Bridge relay, the same channel as the disk alerts; it never restarts the model itself, because other workflows take the card by design (S23). A preflight script runs the same checks on demand and exits non zero on any failure, for the minutes before a demo. The model server's own unit is enabled at boot.
Source: S4 rule 7; S23; S20 gap 1.
Acceptance: `tests/test_ops.py::test_watchdog_and_preflight`; `ops/gap_audit.py` reports the timer active and the boot unit enabled.

### NFR-16 Speech recognition on this box, on the CPU, audio never kept
Statement: Transcription runs inside the service with faster-whisper on the CPU (`small`, int8, a fixed thread count), the procedure already built on this box; no browser speech API and no third party speech service is used, so no audio leaves the server. The model loads in the background at start and the conversation never waits for it. The audio bytes are decoded, transcribed and dropped; nothing is written. Only a live conversation may call the endpoint; clips are capped in length and size and calls are rate limited per client. Health reports the voice state.
Source: S18 (the CPU decision, which for this workload supersedes the GPU rule because the card is the Qwen server's); S19; S10; NFR-06.
Acceptance: `tests/test_voice.py`: the page carries no `SpeechRecognition`, the voice module opens no network client, the endpoint answers 503 while not ready, 404 without a session, 413 over the size cap and 422 for a clip over the length cap; a measured run on this CPU is recorded in `docs/STATE_*.md`.
