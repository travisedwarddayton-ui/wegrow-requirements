# WeGrow requirements conversation

A conversation that elicits the requirements for a piece of automation or AI
from a business person, on any topic, in at most fourteen questions, and ends
with a requirements pack a developer can start from. Live at
https://wegrow.realtimedata.ai.

The method is Heuer's Analysis of Competing Hypotheses, reused from the
readiness diagnostic: the hypotheses are the SHAPES a solution can take (eight,
grouped by Davenport and Ronanki's three types of AI project), the next
question is the one that separates the remaining shapes most, and every
reading and every requirement rests on the visitor's verbatim words, checked
by a second independent reading.

- Requirements, each with its source: `docs/REQUIREMENTS.md`
- Code level design, contracts, failure modes: `docs/DESIGN.md`
- State and measurements: `docs/STATE_2026-09-06.md`
- The product as data: `catalogues/solution_shapes_v1.yaml`

## Run

```
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
.venv/bin/python -m pytest -q                       # 67 tests, fake model, isolated lakehouse
WG_LIVE_VOICE=1 .venv/bin/python -m pytest -q -s -k live_model   # the real speech model on a synthetic clip
.venv/bin/python -m ops.trace_graph                  # traceability, exits 1 below 100 percent
.venv/bin/python -m uvicorn wegrow.main:app --host 127.0.0.1 --port 8149
.venv/bin/python scripts/chat_live.py                # a scripted conversation against the real model
```

Production is the systemd user unit `wegrow-requirements` (`systemd/`),
bound to 127.0.0.1:8149, published through the `apostles` Cloudflare tunnel by
`scripts/add_subdomain.py`. Persistence is the `Bartholdi` tenant of the
Deathstar-Lakehouse, tables `wg_sessions`, `wg_observations`,
`wg_requirements`, `wg_turns`. Inference is the local `qwen3-30b` on the 4090.
Voice dictation is faster-whisper `small` on the CPU inside the unit; nothing
leaves the box.
