"""The model's jobs in the conversation, each a single generate step. Gates
live in nodes.py; nothing here decides anything about the shape or the pack.

Every function returns a candidate and never raises LLMUnavailable to the
graph: the caller gets None (or the authored fallback) and applies it. [FR-13]

Prompts carry no domain vocabulary: the subject is whatever the visitor is
talking about. [FR-04] [NFR-05]
"""
from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional, Sequence

from engine.types import Evidence

from ..catalogue import Extension, unknown_state
from ..llm import LLMUnavailable, chat

log = logging.getLogger("wg.chat.llm")

MAX_CANDIDATES = 20   # a rich opener answers up to fourteen items and every one is read in parallel; a cap of six cut what was plainly stated [FR-02]
MAX_REQUIREMENTS = 6

# ----------------------------------------------------------------------- scope
SCOPE_SYSTEM = """You read a person's message and say which of a fixed list of questions it gives information about.

Rules:
- Include a question when the message contains information that answers it, in whole or in part, even in passing. The hint in brackets after a question says how people usually phrase such an answer.
- Prefer including over omitting: every question you list is checked separately afterwards against the person's exact words.
- Do not include a question when the message says nothing about it at all.
- Return JSON only."""


LANGUAGES = ("en", "fr", "es", "de", "it", "pt", "nl")
LANGUAGE_NAMES = {"en": "English", "fr": "French", "es": "Spanish", "de": "German", "it": "Italian", "pt": "Portuguese", "nl": "Dutch"}


def question_with_cue(item: Evidence) -> str:
    """The canonical question plus the catalogue's cue on how people phrase an
    answer (item.note). Both readers see it; it is data, not code. [FR-04]"""
    q = " ".join(item.prompt.split())
    return f"{q} ({' '.join(item.note.split())})" if item.note else q


def in_language(language: str) -> str:
    """The one line every writing prompt gets: answer in the visitor's language. [FR-24]"""
    name = LANGUAGE_NAMES.get((language or "").lower())
    return f"Write in {name}: the person wrote in {name}.\n" if name and name != "English" else ""


async def scope(message: str, items: Sequence[Evidence], pending: Optional[str], *, detect_language: bool = False):
    """Which items does the message answer, and (once) which language the person
    writes in. Returns (items, language); items None when the model is down."""
    ids = [e.id for e in items]
    if not ids:
        return [], ""
    # the catalogue's cues (item.note) say how people phrase an answer in their own words: data, not code [FR-04]
    listing = "\n".join(f"- {e.id}: {' '.join(e.prompt.split())}" + (f" ({' '.join(e.note.split())})" if e.note else "") for e in items)
    props = {"items": {"type": "array", "items": {"type": "string", "enum": ids}, "maxItems": MAX_CANDIDATES}}
    required = ["items"]
    if detect_language:
        props["language"] = {"type": "string", "enum": list(LANGUAGES)}
        required.append("language")
    schema = {"type": "object", "properties": props, "required": required, "additionalProperties": False}
    user = f"Questions:\n{listing}\n\nMessage:\n{message}"
    if pending:
        user += f"\n\nThe person was just asked: {pending}"
    if detect_language:
        user += "\n\nAlso return \"language\": the language the message is written in."
    try:
        raw = await chat([{"role": "system", "content": SCOPE_SYSTEM}, {"role": "user", "content": user}],
                         temperature=0.0, max_tokens=140, json_schema=schema, schema_name="scope")
        data = json.loads(raw)
        lang = data.get("language", "") if detect_language else ""
        return [i for i in data.get("items", []) if i in ids][:MAX_CANDIDATES], (lang if lang in LANGUAGES else "")
    except (LLMUnavailable, json.JSONDecodeError, TypeError, AttributeError) as e:
        log.warning("scope unavailable: %s", e)
        return None, ""


# -------------------------------------------------------------------- classify
CLASSIFY_SYSTEM = """You map a person's answer onto one of a fixed list of options.

Rules:
- Choose the option that best matches what they actually said.
- People describe their situation in their own words, not in the words of the options: when the message describes something that plainly IS one of the options (for example, it says what gets loaded into a system, who reads the result, or how often something happens), choose that option and quote those words.
- If they hedged, refused, asked a question back, or said nothing that bears on this question, choose the "do not know" option. Never guess from what would be typical.
- Also return "quote": the exact words from the message that decide your choice, copied verbatim, at most 25 words. If nothing decides it, choose the "do not know" option and return an empty quote.
Return JSON only."""


async def classify_grounded(item: Evidence, message: str, question_asked: str = "") -> Dict:
    """One item, one state, and the words it rests on. Fails closed to unknown."""
    fallback = {"evidence_id": item.id, "state_id": unknown_state(item), "quote": "", "confident": False, "source": "scope"}
    text = (message or "").strip()
    # A click on an option arrives as the label itself: no model needed. [FR-12]
    for st in item.states:
        if text == st.id or text.lower() == st.label.lower():
            return {"evidence_id": item.id, "state_id": st.id, "quote": text, "confident": not st.unknown, "source": "scope"}
    schema = {"type": "object",
              "properties": {"state_id": {"type": "string", "enum": [s.id for s in item.states]},
                             "quote": {"type": "string", "maxLength": 300},
                             "confident": {"type": "boolean"}},
              "required": ["state_id", "quote", "confident"], "additionalProperties": False}
    options = "\n".join(f"- {s.id}: {s.label}" for s in item.states)
    user = (f"Question:\n{question_asked or question_with_cue(item)}\n\n"
            f"Their message:\n{message}\n\nOptions:\n{options}")
    try:
        raw = await chat([{"role": "system", "content": CLASSIFY_SYSTEM}, {"role": "user", "content": user}],
                         temperature=0.0, max_tokens=160, json_schema=schema, schema_name="grounded_classification")
        data = json.loads(raw)
        return {"evidence_id": item.id, "state_id": data["state_id"], "quote": data.get("quote", "") or "",
                "confident": bool(data.get("confident", False)), "source": "scope"}
    except (LLMUnavailable, json.JSONDecodeError, TypeError, KeyError) as e:
        log.warning("grounded classify unavailable for %s: %s", item.id, e)
        return fallback


# --------------------------------------------------------------------- extract
EXTRACT_SYSTEM = """You read one message from a business person describing something they want built or improved, and you list the requirements it STATES.

A requirement is one of:
- an actor: who does or receives something (group stakeholder, category actor)
- a business driver: the result or problem behind the work (group driver)
- a use case: a situation in which the thing will be used (group use_case)
- a functional requirement: something the system must do (group functional)
- a data requirement: a source, a type of data, a quality need, a consumer, an information need, or a constraint on data (group data)
- a non functional requirement: performance, availability, security, compliance, usability, integration, maintainability, language (group non_functional)
- a scope boundary: something they said is out of scope or excluded from the first version (group scope, category out_of_scope)
- an open question: something they said they do not know or must find out (group open_question)

Rules, all hard:
- List only what the message states. Never infer what would be typical, never complete a thought for them.
- A statement RESTATES its quote in the third person and adds nothing: no system, tool, solution or actor the quote does not name. If the quote describes what happens today, the statement describes what happens today.
- Each statement is one sentence, at most 30 words, in the language the message is written in.
- Look for every group: an actor, a driver, a use case, what the system must do (functional), the data it reads or writes, and any quality it must meet. List each one the message states; list none it does not.
- Each statement carries "quote": the exact words from the message it rests on, copied verbatim, a whole clause of at least four words and at most 40. A statement with no words to rest on is not listed.
- Any number in a statement must appear in its quote.
- If the message states no requirement, return an empty list.
Return JSON only."""


def _extract_schema(ext: Extension) -> dict:
    return {"type": "object",
            "properties": {"requirements": {"type": "array", "maxItems": MAX_REQUIREMENTS, "items": {
                "type": "object",
                "properties": {"group": {"type": "string", "enum": list(ext.taxonomy.keys())},
                               "category": {"type": "string", "enum": list(ext.categories)},
                               "statement": {"type": "string", "maxLength": 240},
                               "quote": {"type": "string", "maxLength": 400}},
                "required": ["group", "category", "statement", "quote"], "additionalProperties": False}}},
            "required": ["requirements"], "additionalProperties": False}


async def extract_requirements(message: str, ext: Extension, findings: Sequence[str], existing: Sequence[str],
                               *, language: str = "") -> Optional[List[Dict]]:
    """Requirement statements stated in the message, written in the visitor's
    language so the second reader compares like with like. None when the model is down."""
    tax = "\n".join(f"- {g}: {', '.join(c)}" for g, c in ext.taxonomy.items())
    user = f"{in_language(language)}Groups and categories:\n{tax}\n\nMessage:\n{message}"
    if existing:
        user += "\n\nAlready captured (do not repeat):\n" + "\n".join(f"- {s}" for s in existing[-12:])
    if findings:
        user += "\n\nThe previous attempt was rejected because: " + "; ".join(findings) + ". Fix that."
    try:
        raw = await chat([{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": user}],
                         temperature=0.0, max_tokens=700, json_schema=_extract_schema(ext), schema_name="requirements")
        data = json.loads(raw)
        out = []
        for r in data.get("requirements", [])[:MAX_REQUIREMENTS]:
            out.append({"group": r.get("group", ""), "category": r.get("category", ""),
                        "statement": (r.get("statement") or "").strip(), "quote": (r.get("quote") or "").strip(),
                        "confident": True, "source": "extract"})
        return out
    except (LLMUnavailable, json.JSONDecodeError, TypeError, AttributeError) as e:
        log.warning("extract unavailable: %s", e)
        return None


# ---------------------------------------------------------------------- verify
VERIFY_SYSTEM = """You are the second reader of one quote taken from a person's message.

You are given a question, its options, the quote, and the sentence of the message the
quote comes from. The sentence is context only: judge the QUOTE, in that sentence,
reading nothing into it beyond what the sentence makes plain. If the quote, in its
sentence, does not answer this question, choose the "do not know" option. Return JSON only."""

VERIFY_REQ_SYSTEM = """You check one requirement written from a person's message.

You are given the statement, the whole message, and the quote from the message the
statement is said to rest on. Say whether the statement says only what the message
says, resting on that quote. Resolving "we", "them" or "it" from the message is fine.
Adding a system, an actor, a number or an intention the message does not state is not.
Return JSON only."""

_VERIFY_SCHEMA = {"type": "object", "properties": {"supported": {"type": "boolean"}},
                  "required": ["supported"], "additionalProperties": False}


def sentence_of(message: str, quote: str) -> str:
    """The sentence(s) of the message that hold the quote's first segment; the
    whole message when the quote spans sentences or is not found."""
    import re
    head = re.split(r"\s*(?:\.\.\.|…)\s*", quote or "")[0].strip().lower()
    if not head:
        return message
    for sent in re.split(r"(?<=[.!?])\s+", message or ""):
        if head in sent.lower():
            return sent
    return message


async def verify_claim(item: Evidence, quote: str, message: str = "") -> Optional[str]:
    """Independent second reading, blind to the state the first reader chose:
    the quote is classified again, with only its own sentence as context (a
    quote alone could not tell "load the file into SAP" from a file transfer;
    the sentence can, and it still cannot see what the first reader chose).
    The state it lands on is returned; None when the model is down. Two
    readers must agree for a reading to stand. [FR-08]"""
    schema = {"type": "object", "properties": {"state_id": {"type": "string", "enum": [s.id for s in item.states]}},
              "required": ["state_id"], "additionalProperties": False}
    options = "\n".join(f"- {s.id}: {s.label}" for s in item.states)
    user = (f"Question:\n{question_with_cue(item)}\n\nOptions:\n{options}\n\n"
            f"Sentence:\n{sentence_of(message, quote)}\n\nQuote from the message:\n{quote}")
    try:
        raw = await chat([{"role": "system", "content": VERIFY_SYSTEM}, {"role": "user", "content": user}],
                         temperature=0.0, max_tokens=40, json_schema=schema, schema_name="verify")
        sid = json.loads(raw).get("state_id")
        return sid if any(s.id == sid for s in item.states) else None
    except (LLMUnavailable, json.JSONDecodeError, TypeError, AttributeError) as e:
        log.warning("verify unavailable for %s: %s", item.id, e)
        return None


async def verify_requirement(statement: str, quote: str, message: str = "") -> Optional[bool]:
    user = f"Statement:\n{statement}\n\nMessage:\n{message}\n\nQuote from the message:\n{quote}"
    try:
        raw = await chat([{"role": "system", "content": VERIFY_REQ_SYSTEM}, {"role": "user", "content": user}],
                         temperature=0.0, max_tokens=30, json_schema=_VERIFY_SCHEMA, schema_name="verify_requirement")
        return bool(json.loads(raw).get("supported", False))
    except (LLMUnavailable, json.JSONDecodeError, TypeError, AttributeError) as e:
        log.warning("verify requirement unavailable: %s", e)
        return None


# --------------------------------------------------------------------- wording
WORDING_SYSTEM = """You rewrite one interview question so it sounds natural to the person answering.

Rules, all of them hard:
- Keep the exact meaning. Do not broaden, narrow, or add a second question.
- One sentence. Under 40 words. Ends with a question mark.
- Plain business English. No jargon, no consultant register, no preamble.
- Never mention scoring, hypotheses, shapes, causes, or what the answer implies.
- Do not greet, thank, explain, or add commentary. Return the question only.
"""


async def word_question(item: Evidence, topic: str, findings: Sequence[str], *, language: str = "") -> Optional[str]:
    """Blind to the posterior by construction: it is handed the item and nothing else. [FR-06]"""
    canonical = " ".join(item.prompt.split())
    context = in_language(language) + (f"The conversation is about: {topic}.\n" if topic.strip() else "")
    avoid = ("\nThe previous attempt was rejected because: " + "; ".join(findings) + ". Fix that.") if findings else ""
    user = f"{context}Rewrite this question:\n\n{canonical}{avoid}"
    try:
        out = await chat([{"role": "system", "content": WORDING_SYSTEM}, {"role": "user", "content": user}],
                         temperature=0.3, max_tokens=120)
        return out.strip().strip("\"' ")
    except LLMUnavailable as e:
        log.warning("wording unavailable: %s", e)
        return None


# ----------------------------------------------------------------------- reply
REPLY_SYSTEM = """You are the voice of a short requirements conversation with a business person.

You are given what was just recorded from their message (readings and requirements), and the next question.
Write ONE short plain sentence (under 25 words) that acknowledges what was recorded, using only those facts and
adding nothing they did not say, then ask the next question EXACTLY as given, word for word, as the last sentence.

Rules, all hard:
- Never mention hypotheses, shapes, scores, probabilities or what an answer implies.
- A reading marked "not answered yet" means the message did not address that question: do not say they were unsure; simply move on.
- No numbers unless they appear in the facts. No system, tool or place the facts do not name.
- No praise, no advice, no promises. Under 50 words in total."""


async def compose_reply(facts: Sequence[str], question_text: str, findings: Sequence[str], *, language: str = "") -> Optional[str]:
    recorded = "\n".join(f"- {r}" for r in facts) if facts else "- (nothing new was recorded this turn)"
    avoid = ("\nThe previous attempt was rejected because: " + "; ".join(findings) + ". Fix that.") if findings else ""
    user = f"{in_language(language)}Recorded this turn:\n{recorded}\n\nNext question (verbatim):\n{question_text}{avoid}"
    try:
        return (await chat([{"role": "system", "content": REPLY_SYSTEM}, {"role": "user", "content": user}],
                           temperature=0.3, max_tokens=200)).strip()
    except LLMUnavailable as e:
        log.warning("reply unavailable: %s", e)
        return None


# ------------------------------------------------------------------- narration
NARRATE_SYSTEM = """You write the closing summary of a requirements conversation for the business person who answered it.

You are given the facts of the result. Use only them. Plain business English, no jargon,
under 170 words, four short paragraphs at most:
1. the shape the solution most likely takes, in one or two sentences, and the one that tends to travel with it;
2. what argued against that reading, so they can judge it themselves;
3. how many requirements were captured and how many open questions remain, naming the open questions;
4. the first move.

Rules, all hard: name no shape that is not in the facts; use no number that is not in the facts;
promise nothing; sell nothing; do not mention this being generated."""


async def narrate(facts: Dict, findings: Sequence[str], *, language: str = "") -> Optional[str]:
    avoid = ("\nThe previous attempt was rejected because: " + "; ".join(findings) + ". Fix that.") if findings else ""
    user = in_language(language) + "Facts:\n" + json.dumps(facts, ensure_ascii=False, indent=1) + avoid
    try:
        return (await chat([{"role": "system", "content": NARRATE_SYSTEM}, {"role": "user", "content": user}],
                           temperature=0.3, max_tokens=420)).strip()
    except LLMUnavailable as e:
        log.warning("narration unavailable: %s", e)
        return None
