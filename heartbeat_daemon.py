#!/usr/bin/env python3
"""
Keep heartbeat threads alive without requiring an attached MCP stdio client.
"""

import signal
import time

import server


running = True


def _handle_signal(signum, frame):
    global running
    running = False


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)

print("heartbeat_daemon started")
print("running heartbeats:", ", ".join(sorted(hid for hid, hb in server._heartbeats.items() if hb.get("status") == "running")) or "(none)")

while running:
    time.sleep(5)

print("heartbeat_daemon stopped")
