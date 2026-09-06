"""Publish wegrow.realtimedata.ai through the existing Cloudflare named tunnel. [FR-16] [NFR-07]

Idempotent: re-running is a no op. Two halves have to exist for the hostname to
work, and this script owns both.

  1. Tunnel ingress. The `apostles` tunnel is token managed, so its ingress
     lives on the Cloudflare side and is edited through the configurations API,
     never a local config.yml. A rule for this hostname is inserted before the
     catch all 404.
  2. DNS. A PROXIED CNAME <host> -> <tunnel id>.cfargotunnel.com. Proxied is
     required for a tunnel; everything else in this zone stays DNS only so
     Proton and MailerLite signing is untouched.

Credentials come from ~/.config/cloudflare/apostles.env and are never printed.

    .venv/bin/python scripts/add_subdomain.py            # show the plan (dry run)
    .venv/bin/python scripts/add_subdomain.py --apply    # make it live
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

ENV_FILE = "/home/deathstar/.config/cloudflare/apostles.env"
ZONE_ID = "90811afaa28227d3b39bac04fdf5252e"          # realtimedata.ai
TUNNEL_ID = "2861720e-ca64-4cb8-8d2e-c67d5e9a4c5b"    # named tunnel "apostles"

HOSTNAME = "wegrow.realtimedata.ai"
ORIGIN = "http://localhost:8149"

API = "https://api.cloudflare.com/client/v4"


def load_env(path: str = ENV_FILE) -> dict:
    if not os.path.isfile(path):
        sys.exit(f"missing {path}")
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("'\"")
    for key in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        if not out.get(key):
            sys.exit(f"{path} has no {key}")
    return out


def call(method: str, url: str, token: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            payload = json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"{method} {url.split('/client/v4')[-1]} -> {e.code}: {e.read().decode()[:400]}")
    if not payload.get("success", False):
        sys.exit(f"cloudflare refused: {json.dumps(payload.get('errors'))[:400]}")
    return payload


def ensure_ingress(env: dict, apply: bool) -> str:
    acct, token = env["CLOUDFLARE_ACCOUNT_ID"], env["CLOUDFLARE_API_TOKEN"]
    url = f"{API}/accounts/{acct}/cfd_tunnel/{TUNNEL_ID}/configurations"
    current = call("GET", url, token)["result"] or {}
    config = current.get("config") or {}
    ingress = list(config.get("ingress") or [])
    for rule in ingress:
        if rule.get("hostname") == HOSTNAME:
            if rule.get("service") == ORIGIN:
                return f"ingress already routes {HOSTNAME} to {ORIGIN}"
            if apply:
                rule["service"] = ORIGIN
                config["ingress"] = ingress
                call("PUT", url, token, {"config": config})
                return f"ingress repointed {HOSTNAME} to {ORIGIN}"
            return f"WOULD repoint {HOSTNAME} from {rule.get('service')} to {ORIGIN}"
    tail = ingress[-1:] if ingress and "hostname" not in ingress[-1] else []
    head = ingress[:-1] if tail else ingress
    new = head + [{"hostname": HOSTNAME, "service": ORIGIN}] + tail
    if not apply:
        return f"WOULD add ingress {HOSTNAME} -> {ORIGIN} (rules {len(ingress)} -> {len(new)})"
    config["ingress"] = new
    call("PUT", url, token, {"config": config})
    return f"ingress added {HOSTNAME} -> {ORIGIN}"


def ensure_dns(env: dict, apply: bool) -> str:
    token = env["CLOUDFLARE_API_TOKEN"]
    target = f"{TUNNEL_ID}.cfargotunnel.com"
    url = f"{API}/zones/{ZONE_ID}/dns_records?name={HOSTNAME}"
    found = call("GET", url, token)["result"]
    if found:
        rec = found[0]
        if rec["type"] == "CNAME" and rec["content"] == target and rec.get("proxied"):
            return f"dns already correct: {HOSTNAME} CNAME {target} (proxied)"
        if not apply:
            return f"WOULD fix dns {HOSTNAME}: {rec['type']} {rec['content']} proxied={rec.get('proxied')} -> CNAME {target} proxied=True"
        call("PATCH", f"{API}/zones/{ZONE_ID}/dns_records/{rec['id']}", token,
             {"type": "CNAME", "name": HOSTNAME, "content": target, "proxied": True})
        return f"dns fixed: {HOSTNAME} CNAME {target} (proxied)"
    if not apply:
        return f"WOULD create dns {HOSTNAME} CNAME {target} (proxied)"
    call("POST", f"{API}/zones/{ZONE_ID}/dns_records", token,
         {"type": "CNAME", "name": HOSTNAME, "content": target, "proxied": True,
          "comment": "wegrow-requirements conversation, via apostles tunnel"})
    return f"dns created: {HOSTNAME} CNAME {target} (proxied)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="make the change. Without it, only the plan is printed.")
    ap.add_argument("--dry-run", action="store_true", help="same as omitting --apply")
    args = ap.parse_args()
    env = load_env()
    apply = args.apply and not args.dry_run
    print(ensure_ingress(env, apply))
    print(ensure_dns(env, apply))
    print("\nnothing was changed. re-run with --apply to publish." if not apply else f"\nhttps://{HOSTNAME}/health should answer within a minute.")


if __name__ == "__main__":
    main()
