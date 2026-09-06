"""The catalogue: the engine's validated view plus this product's extension.

The engine (`ach-engine`, pinned) validates hypotheses, evidence and likelihood
ratios and knows nothing about requirements. The same YAML file carries the
fields this product adds, read here and validated here, so one file is the
whole product and nothing is defined twice. [FR-14] [NFR-03] [FR-04]

Extension fields:
  taxonomy:                       group -> [category] (ISO/IEC/IEEE 29148 shaped)
  hypotheses[].group              process_automation | cognitive_insight | cognitive_engagement
  hypotheses[].needs              item and slot ids that must be known before development starts
  evidence[].requirement_group    for capture slots: the group of the requirement a "given" answer becomes
  evidence[].requirement_category for capture slots: its category
  evidence[].answered_by          the role in the business that can answer it (generic, no domain words) [FR-20]

Domain packs (Arno, 4 September: "two levels deeper on a couple of topics")
are second YAML files named in WG_DOMAIN_PACKS, merged at load and never a
branch in code. [FR-14] [FR-22] A pack carries topics; each topic names who
holds that context (the owner), the words that recognise it, and the deeper
capture slots to put when a conversation is about it. A conversation matched
to a topic gets a merged catalogue: the base plus that topic's slots, which
the controller puts like any other slot and the pack lists when unfilled.
"""
from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from engine.catalogue import CatalogueError, load as engine_load
from engine.types import Catalogue, Evidence

from .config import settings

GROUPS = ("process_automation", "cognitive_insight", "cognitive_engagement")
DEFAULT_ROLE = "the process owner"


@dataclass(frozen=True)
class Topic:
    """One subject a domain pack goes deeper on, and who holds that context. [FR-22]"""
    id: str
    name: str
    owner: str                          # who at the client holds the context (a name or a role)
    keywords: Tuple[str, ...]           # lower case words that recognise the topic in the visitor's words
    slots: Tuple[str, ...]              # evidence ids of the topic's deeper capture slots
    pack: str                           # the pack id it came from


@dataclass(frozen=True)
class Extension:
    taxonomy: Mapping[str, Tuple[str, ...]]           # group -> categories
    hypothesis_group: Mapping[str, str]                # hypothesis id -> group
    needs: Mapping[str, Tuple[str, ...]]               # hypothesis id -> item/slot ids
    slot_requirement: Mapping[str, Tuple[str, str]]    # evidence id (capture slot) -> (group, category)
    answered_by: Mapping[str, str] = None              # evidence id -> role that can answer it [FR-20]
    topics: Mapping[str, Topic] = None                 # topic id -> Topic, from the domain packs [FR-22]
    active_topics: Tuple[str, ...] = ()                # the topics this view was merged for

    def role_of(self, evidence_id: str) -> str:
        return (self.answered_by or {}).get(evidence_id, DEFAULT_ROLE)

    @property
    def categories(self) -> Tuple[str, ...]:
        return tuple(c for cats in self.taxonomy.values() for c in cats)

    def group_of(self, category: str) -> str:
        for g, cats in self.taxonomy.items():
            if category in cats:
                return g
        raise KeyError(category)


def unknown_state(item: Evidence) -> str:
    for s in item.states:
        if s.unknown:
            return s.id
    return item.states[-1].id


def _engine_load_raw(raw: dict) -> Catalogue:
    """The pinned engine validates from a path; a merged mapping goes through a temp file. [NFR-03]"""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        yaml.safe_dump(raw, f, allow_unicode=True, sort_keys=False)
        tmp = f.name
    try:
        return engine_load(tmp)
    finally:
        os.unlink(tmp)


def _load_pair(path: str | Path, *, packs: Sequence[dict] = (), active: Sequence[str] = ()) -> Tuple[Catalogue, Extension]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    topics: Dict[str, Topic] = {}
    raw, topics = _merge_packs(raw, packs, active)
    cat = _engine_load_raw(raw)

    tax_raw = raw.get("taxonomy") or {}
    if not isinstance(tax_raw, dict) or not tax_raw:
        raise CatalogueError("catalogue needs a taxonomy mapping group -> [categories]")
    taxonomy: Dict[str, Tuple[str, ...]] = {}
    seen: set = set()
    for g, cats in tax_raw.items():
        cats = tuple(str(c) for c in (cats or []))
        if not cats:
            raise CatalogueError(f"taxonomy group {g} has no categories")
        dup = seen & set(cats)
        if dup:
            raise CatalogueError(f"taxonomy category defined twice: {sorted(dup)}")
        seen |= set(cats)
        taxonomy[str(g)] = cats
    if "open_question" not in taxonomy:
        raise CatalogueError("taxonomy needs an open_question group")

    ids = {e.id for e in cat.evidence}
    groups: Dict[str, str] = {}
    needs: Dict[str, Tuple[str, ...]] = {}
    for h in raw.get("hypotheses") or []:
        hid = h["id"]
        g = h.get("group")
        if g not in GROUPS:
            raise CatalogueError(f"{hid}: group must be one of {GROUPS}")
        groups[hid] = g
        n = tuple(str(x) for x in (h.get("needs") or []))
        missing = set(n) - ids
        if missing:
            raise CatalogueError(f"{hid}: needs unknown items {sorted(missing)}")
        if not n:
            raise CatalogueError(f"{hid}: a shape must declare what it needs")
        needs[hid] = n

    slot_req: Dict[str, Tuple[str, str]] = {}
    answered_by: Dict[str, str] = {}
    for e in raw.get("evidence") or []:
        if e.get("kind") == "valuation":
            g, c = e.get("requirement_group"), e.get("requirement_category")
            if g not in taxonomy or c not in taxonomy[g]:
                raise CatalogueError(f"{e['id']}: requirement_group/category not in the taxonomy")
            slot_req[e["id"]] = (g, c)
        role = str(e.get("answered_by") or "").strip()
        if role:
            answered_by[e["id"]] = role

    return cat, Extension(taxonomy=taxonomy, hypothesis_group=groups, needs=needs, slot_requirement=slot_req,
                          answered_by=answered_by, topics=topics, active_topics=tuple(active))


# ------------------------------------------------------------- domain packs
def _merge_packs(raw: dict, packs: Sequence[dict], active: Sequence[str]) -> Tuple[dict, Dict[str, Topic]]:
    """Base plus the active topics' slots. Every topic is known to the
    extension; only the active ones add evidence to the catalogue, so a
    conversation about pricing is never asked the sales pack's questions.
    Validation happens once, through the engine, on the merged mapping. [FR-22]"""
    raw = dict(raw)
    raw["evidence"] = list(raw.get("evidence") or [])
    raw["hypotheses"] = [dict(h) for h in (raw.get("hypotheses") or [])]
    raw["taxonomy"] = {g: list(c) for g, c in (raw.get("taxonomy") or {}).items()}
    base_ids = {e["id"] for e in raw["evidence"]}
    topics: Dict[str, Topic] = {}
    for pack in packs:
        pid = str(pack.get("id") or "")
        if not pid:
            raise CatalogueError("a domain pack needs an id")
        for g, cats in (pack.get("taxonomy") or {}).items():
            raw["taxonomy"].setdefault(g, [])
            raw["taxonomy"][g] += [c for c in cats if c not in raw["taxonomy"][g]]
        for t in pack.get("topics") or []:
            tid = str(t.get("id") or "")
            if not tid or tid in topics:
                raise CatalogueError(f"{pid}: topic id missing or duplicated ({tid!r})")
            slots = []
            for e in t.get("evidence") or []:
                if e.get("kind") != "valuation":
                    raise CatalogueError(f"{pid}/{tid}: deeper questions are capture slots (kind: valuation)")
                if e["id"] in base_ids:
                    raise CatalogueError(f"{pid}/{tid}: slot {e['id']} collides with the base catalogue")
                slots.append(e["id"])
                if tid in active:
                    raw["evidence"].append(dict(e))
                    for h in raw["hypotheses"]:
                        h["needs"] = list(h.get("needs") or []) + [e["id"]]
            topics[tid] = Topic(id=tid, name=str(t.get("name") or tid), owner=str(t.get("owner") or ""),
                                keywords=tuple(str(k).lower() for k in (t.get("keywords") or [])),
                                slots=tuple(slots), pack=pid)
    return raw, topics


def _pack_paths() -> Tuple[str, ...]:
    return tuple(p.strip() for p in (settings.domain_packs or "").split(",") if p.strip())


@lru_cache(maxsize=8)
def _packs(paths: Tuple[str, ...]) -> Tuple[dict, ...]:
    out = []
    for p in paths:
        data = yaml.safe_load(Path(p).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise CatalogueError(f"{p}: a domain pack is a mapping")
        out.append(data)
    return tuple(out)


@lru_cache(maxsize=32)
def _cached(path: str, packs: Tuple[str, ...], active: Tuple[str, ...]) -> Tuple[Catalogue, Extension]:
    return _load_pair(path, packs=_packs(packs), active=active)


def catalogue(topics: Sequence[str] = ()) -> Catalogue:
    """The catalogue for a conversation: base plus the slots of its matched topics."""
    return _cached(settings.catalogue_path, _pack_paths(), tuple(sorted(topics)))[0]


def extension(topics: Sequence[str] = ()) -> Extension:
    return _cached(settings.catalogue_path, _pack_paths(), tuple(sorted(topics)))[1]


def match_topics(text: str) -> List[str]:
    """Which pack topics the visitor's words are about: whole word keyword
    matches, deterministic, no model. [FR-22]"""
    low = " " + re.sub(r"[^\w\s]", " ", (text or "").lower()) + " "
    out = []
    for tid, t in (extension().topics or {}).items():
        if any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", low) for k in t.keywords):
            out.append(tid)
    return out


def readable_items(cat: Catalogue, observations: List[dict], pending: str | None) -> List[Evidence]:
    """Items a message may be read onto, pending first, then the unanswered
    ones, then the answered ones. An answered item is never ASKED again
    [FR-02], but it stays readable so a correction in the visitor's words can
    replace the recorded state (the gate drops a repeat of the same state)."""
    answered = {o["evidence_id"] for o in observations}
    head = [e for e in cat.evidence if e.id == pending]
    open_ = [e for e in cat.evidence if e.id not in answered and e.id != pending]
    closed = [e for e in cat.evidence if e.id in answered and e.id != pending]
    return head + open_ + closed
