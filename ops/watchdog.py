"""Watchdog and preflight for the WeGrow requirements conversation. [NFR-17] [FR-15] [FR-25]

    .venv/bin/python -m ops.watchdog            # one tick: check, mail on a change of state, exit 0
    .venv/bin/python -m ops.watchdog --preflight   # print every check, exit 1 if any fails (before a demo)

Checks: the unit is active, the local health answers with the model ready and
voice ready and the lakehouse ok, the model server lists the model, the public
host answers, the model unit is enabled at boot. On a change of state one mail
goes through the box's Proton Bridge relay (the disk alert channel, same
credentials and spool discipline). It never restarts the model: other
workflows take the card by design (S23), and a watchdog that fought them
would be worse than the outage.
"""
from __future__ import annotations

import json
import os
import smtplib
import ssl
import subprocess
import sys
import time
import urllib.request
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Callable, Dict, List, Tuple

STATE_DIR = Path(os.environ.get("WG_WATCH_STATE", os.path.expanduser("~/.local/state/wegrow-requirements")))
STATE = STATE_DIR / "watch.json"
SPOOL = STATE_DIR / "spool"
LOCAL = os.environ.get("WG_WATCH_LOCAL", "http://127.0.0.1:8149/health")
PUBLIC = os.environ.get("WG_WATCH_PUBLIC", "https://wegrow.realtimedata.ai/health")
MODELS = os.environ.get("WG_WATCH_MODELS", "http://127.0.0.1:8000/v1/models")
MODEL = os.environ.get("WG_LLM_MODEL", "qwen3-30b")
UNIT = "wegrow-requirements"
MODEL_UNIT = "vllm-chat"
SMTP_HOST, SMTP_PORT = "127.0.0.1", 1025
SMTP_USER = "travisdayton@protonmail.com"
PW_FILE = os.path.expanduser("~/.config/protonmail/triage/imap_pw")
MAIL = "travis.dayton@realtimedata.ai"


def _get(url: str, timeout: float = 8.0) -> Tuple[bool, Dict]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "wegrow-watchdog"}), timeout=timeout) as r:
            return r.status == 200, json.loads(r.read().decode("utf-8", "replace") or "{}")
    except Exception as e:  # noqa: BLE001
        return False, {"error": f"{type(e).__name__}: {e}"}


def _systemctl(args: List[str], user: bool) -> str:
    cmd = ["systemctl"] + (["--user"] if user else []) + args
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"error {e}"


def checks() -> List[Dict]:
    """Every check as {id, ok, detail}. Pure reads."""
    out = []
    active = _systemctl(["is-active", UNIT], user=True)
    out.append({"id": "unit_active", "ok": active == "active", "detail": active})
    ok, h = _get(LOCAL)
    out.append({"id": "local_health", "ok": ok and bool(h.get("ok")), "detail": h.get("error", "answers") if not ok else "answers"})
    out.append({"id": "model_ready", "ok": bool(h.get("model_ready")), "detail": f"model_ready={h.get('model_ready')}"})
    v = h.get("voice") or {}
    out.append({"id": "voice_ready", "ok": bool(v.get("ready")), "detail": f"voice={v.get('model')} ready={v.get('ready')} error={v.get('error')}"})
    lake = h.get("lakehouse") or {}
    out.append({"id": "lakehouse", "ok": lake.get("ok") in (True, None), "detail": str(lake.get("tables") or lake.get("error") or lake)})
    ok, m = _get(MODELS)
    ids = [x.get("id") for x in (m.get("data") or [])] if ok else []
    out.append({"id": "model_served", "ok": MODEL in ids, "detail": f"served={ids}" if ok else m.get("error", "")})
    ok, p = _get(PUBLIC, timeout=15)
    out.append({"id": "public_host", "ok": ok and bool(p.get("ok")), "detail": p.get("error", "answers") if not ok else "answers"})
    enabled = _systemctl(["is-enabled", MODEL_UNIT], user=False)
    out.append({"id": "model_unit_boot", "ok": enabled == "enabled", "detail": f"{MODEL_UNIT} {enabled}"})
    return out


def evaluate(now: List[Dict], previous: Dict) -> Tuple[Dict, List[str]]:
    """The new state and the lines that changed. Pure, so it is tested. [NFR-17]"""
    state = {c["id"]: bool(c["ok"]) for c in now}
    changed = []
    for c in now:
        was = previous.get(c["id"])
        if was is not None and was != state[c["id"]]:
            changed.append(f"{c['id']}: {'RECOVERED' if state[c['id']] else 'FAILED'} ({c['detail']})")
        elif was is None and not state[c["id"]]:
            changed.append(f"{c['id']}: FAILED ({c['detail']})")
    return state, changed


def compose(changed: List[str], now: List[Dict]) -> Tuple[str, str]:
    failing = [c["id"] for c in now if not c["ok"]]
    subject = ("[wegrow] OK, all checks pass" if not failing else f"[wegrow] {len(failing)} failing: {', '.join(failing)}")
    body = "WeGrow requirements conversation, watchdog on deathstar.\n\nChanged:\n" + "\n".join(f"- {c}" for c in changed)
    body += "\n\nAll checks now:\n" + "\n".join(f"- {c['id']}: {'ok' if c['ok'] else 'FAIL'} ({c['detail']})" for c in now)
    body += ("\n\nThe watchdog never restarts the model: if the card was taken by a render or a swap, "
             "bring the chat model back by hand when the card is free (model.sh chat, or systemctl start vllm-chat).\n")
    return subject, body


def send(subject: str, body: str) -> Tuple[bool, str]:
    try:
        password = Path(PW_FILE).read_text().strip()
    except Exception as e:  # noqa: BLE001
        return False, f"password file unreadable: {e}"
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = MAIL, MAIL, subject
    msg["Date"], msg["Message-ID"] = formatdate(localtime=True), make_msgid(domain="realtimedata.ai")
    msg["X-Alert-Source"] = "wegrow-watchdog"
    msg.set_content(body)
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=45) as s:
            s.ehlo(); s.starttls(context=ctx); s.ehlo(); s.login(SMTP_USER, password); s.send_message(msg)
        return True, "sent"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def tick(sender: Callable[[str, str], Tuple[bool, str]] = send) -> Dict:
    STATE_DIR.mkdir(parents=True, exist_ok=True); SPOOL.mkdir(parents=True, exist_ok=True)
    previous = json.loads(STATE.read_text()).get("state", {}) if STATE.exists() else {}
    now = checks()
    state, changed = evaluate(now, previous)
    result = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "state": state, "changed": changed, "checks": now, "mail": ""}
    for f in sorted(SPOOL.glob("*.json")):              # retry what the Bridge missed
        item = json.loads(f.read_text())
        ok, why = sender(item["subject"], item["body"])
        if ok or time.time() - item.get("at", 0) > 72 * 3600:
            f.unlink()
    if changed:
        subject, body = compose(changed, now)
        ok, why = sender(subject, body)
        result["mail"] = why
        if not ok:
            (SPOOL / f"{int(time.time())}.json").write_text(json.dumps({"subject": subject, "body": body, "at": time.time()}))
    STATE.write_text(json.dumps(result, indent=1))
    return result


def preflight() -> int:
    now = checks()
    for c in now:
        print(f"{'ok ' if c['ok'] else 'FAIL'} {c['id']:16s} {c['detail']}")
    bad = [c for c in now if not c["ok"]]
    print(f"\n{len(now)} checks, {len(bad)} failing")
    return 1 if bad else 0


if __name__ == "__main__":
    if "--preflight" in sys.argv:
        sys.exit(preflight())
    r = tick()
    print(json.dumps({k: v for k, v in r.items() if k != "checks"}))
