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
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import yaml

from engine.catalogue import CatalogueError, load as engine_load
from engine.types import Catalogue, Evidence

from .config import settings

GROUPS = ("process_automation", "cognitive_insight", "cognitive_engagement")


@dataclass(frozen=True)
class Extension:
    taxonomy: Mapping[str, Tuple[str, ...]]           # group -> categories
    hypothesis_group: Mapping[str, str]                # hypothesis id -> group
    needs: Mapping[str, Tuple[str, ...]]               # hypothesis id -> item/slot ids
    slot_requirement: Mapping[str, Tuple[str, str]]    # evidence id (capture slot) -> (group, category)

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


def _load_pair(path: str | Path) -> Tuple[Catalogue, Extension]:
    cat = engine_load(path)
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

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
    for e in raw.get("evidence") or []:
        if e.get("kind") == "valuation":
            g, c = e.get("requirement_group"), e.get("requirement_category")
            if g not in taxonomy or c not in taxonomy[g]:
                raise CatalogueError(f"{e['id']}: requirement_group/category not in the taxonomy")
            slot_req[e["id"]] = (g, c)

    return cat, Extension(taxonomy=taxonomy, hypothesis_group=groups, needs=needs, slot_requirement=slot_req)


@lru_cache(maxsize=4)
def _cached(path: str) -> Tuple[Catalogue, Extension]:
    return _load_pair(path)


def catalogue() -> Catalogue:
    return _cached(settings.catalogue_path)[0]


def extension() -> Extension:
    return _cached(settings.catalogue_path)[1]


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
