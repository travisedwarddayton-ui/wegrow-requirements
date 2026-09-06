#!/usr/bin/env bash
# [NFR-17] Run before a demo. Exit 1 if anything the conversation depends on is not ready.
cd /mnt/projects/dev/wegrow-requirements || exit 2
exec .venv/bin/python -m ops.watchdog --preflight
