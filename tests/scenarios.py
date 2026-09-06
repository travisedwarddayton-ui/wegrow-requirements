"""Planted scenarios: unrelated businesses, one per shape. [FR-04]

Each scenario opens with free text that the fake model reads onto scripted
states and scripted requirements, then answers every later question with the
state most consistent with the planted shape. Recovery of the planted shape
through one code path for eight different businesses is the generality test.
"""
from __future__ import annotations

from typing import Dict, List

from wegrow.catalogue import catalogue


def most_consistent(evidence_id: str, hid: str) -> str:
    item = catalogue().item(evidence_id)
    if item.kind != "diagnostic":
        return "given"
    return max((s for s in item.states if not s.unknown), key=lambda s: s.lr.get(hid, 1.0)).id


SCENARIOS: List[Dict] = [
    {
        "shape": "workflow_automation", "business": "a dental clinic",
        "opener": "Every Monday our receptionist copies the week's appointments from the booking system into the lab's portal and into our accounting tool, one by one. It takes her about 4 hours.",
        "readings": {"trigger": ("scheduled", "Every Monday"), "systems_touched": ("many", "the booking system into the lab's portal and into our accounting tool")},
        "requirements": [
            {"group": "stakeholder", "category": "actor", "statement": "The receptionist copies the week's appointments between systems.", "quote": "our receptionist copies the week's appointments"},
            {"group": "driver", "category": "business_driver", "statement": "The weekly copying takes about 4 hours.", "quote": "It takes her about 4 hours"},
        ],
    },
    {
        "shape": "document_extraction", "business": "a wine importer",
        "opener": "Suppliers email us invoices as PDFs and photos and someone types every line into the stock system by hand. We get around 600 a month.",
        "readings": {"input_form": ("documents", "email us invoices as PDFs and photos"), "volume": ("thousands", "around 600 a month")},
        "requirements": [
            {"group": "data", "category": "source", "statement": "Supplier invoices arrive by email as PDFs and photos.", "quote": "Suppliers email us invoices as PDFs and photos"},
            {"group": "data", "category": "consumer", "statement": "Invoice lines are typed into the stock system.", "quote": "types every line into the stock system"},
        ],
    },
    {
        "shape": "data_unification", "business": "a building materials distributor",
        "opener": "The same customer exists in our ERP, our CRM and the web shop with different addresses and credit limits, and sales has to phone finance to know which is right.",
        "readings": {"entity_conflict": ("yes", "sales has to phone finance to know which is right"), "systems_touched": ("many", "our ERP, our CRM and the web shop")},
        "requirements": [
            {"group": "data", "category": "quality", "statement": "The same customer holds different addresses and credit limits across systems.", "quote": "with different addresses and credit limits"},
        ],
    },
    {
        "shape": "decision_support", "business": "a regional bakery chain",
        "opener": "Every month the owner decides which of the 12 shops gets the promotion budget, from three spreadsheets that never agree.",
        "readings": {"trigger": ("decision", "Every month the owner decides"), "failure_today": ("wrong_decision", "three spreadsheets that never agree")},
        "requirements": [
            {"group": "use_case", "category": "use_case", "statement": "The owner allocates the promotion budget across 12 shops monthly.", "quote": "decides which of the 12 shops gets the promotion budget"},
        ],
    },
    {
        "shape": "prediction", "business": "a ferry operator",
        "opener": "We need to know next week's passenger numbers per crossing so we can staff the catering; we have ten years of ticket sales.",
        "readings": {"time_direction": ("future", "next week's passenger numbers"), "history_held": ("years", "ten years of ticket sales")},
        "requirements": [
            {"group": "data", "category": "information_need", "statement": "Next week's passenger numbers per crossing are needed to staff the catering.", "quote": "next week's passenger numbers per crossing so we can staff the catering"},
        ],
    },
    {
        "shape": "monitoring", "business": "a parcel courier",
        "opener": "We find out a van has broken its route when the customer rings; there are about 900 deliveries a day flowing through the scanner feed.",
        "readings": {"detection_today": ("told", "when the customer rings"), "input_form": ("stream", "flowing through the scanner feed")},
        "requirements": [
            {"group": "non_functional", "category": "performance", "statement": "About 900 deliveries a day flow through the scanner feed.", "quote": "about 900 deliveries a day flowing through the scanner feed"},
        ],
    },
    {
        "shape": "knowledge_assistant", "business": "a law practice",
        "opener": "Junior staff ask the two senior partners the same questions about our engagement rules every day; the answers are in a 300 page manual nobody opens.",
        "readings": {"trigger": ("question", "ask the two senior partners the same questions"), "knowledge_source": ("documents", "in a 300 page manual")},
        "requirements": [
            {"group": "data", "category": "source", "statement": "Engagement rules are in a 300 page manual.", "quote": "a 300 page manual"},
            {"group": "open_question", "category": "open_question", "statement": "Whether the manual is current is not known.", "quote": "nobody opens"},
        ],
    },
    {
        "shape": "self_service", "business": "a padel club",
        "opener": "Members ring or WhatsApp us to book courts and we answer while someone waits; outside opening hours they cannot book at all.",
        "readings": {"other_end": ("external", "Members ring or WhatsApp us"), "speed_needed": ("seconds", "while someone waits")},
        "requirements": [
            {"group": "functional", "category": "functional", "statement": "Members must be able to book courts outside opening hours.", "quote": "outside opening hours they cannot book at all"},
            {"group": "non_functional", "category": "language", "statement": "Booking requests come by phone and WhatsApp.", "quote": "ring or WhatsApp us to book courts"},
        ],
    },
]


def install(fake, scenario: Dict) -> None:
    fake.readings[scenario["opener"]] = dict(scenario["readings"])
    fake.requirements[scenario["opener"]] = list(scenario["requirements"])
