#!/usr/bin/env python3
"""End-to-end sandbox test for list follow-ups. Writes to todo.sandbox; a chain that loses its list lands on
todo.shopping_list, so the run also checks that list for its own stamp, reports a LEAK, and removes it.

Usage:  HASS_TOKEN=... python tests/sandbox_voice_chain.py [http://192.168.68.82:8123] [agent_id]
Creates a fresh chain: first-turn add + three follow-ups ("Yes, add", "Also", "Yes, add"),
then a show, asserts every item landed via the todo API, then removes them. Exit 1 on any miss.
Requires a `Sandbox` local_todo list (todo.sandbox) — create via Settings > Integrations > Local To-do.
"""
import json, os, sys, time, urllib.request

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://192.168.68.82:8123").rstrip("/")
AGENT = sys.argv[2] if len(sys.argv) > 2 else "conversation.purellm_lm_studio_local"
TOK = os.environ.get("HASS_TOKEN") or sys.exit("set HASS_TOKEN")
H = {"Authorization": f"Bearer {TOK}", "Content-Type": "application/json"}
LIST = "todo.sandbox"
LEAK_LIST = "todo.shopping_list"  # where a chain that loses its list lands (manage_list's default)
STAMP = str(int(time.time()))[-4:]
# The 4-digit stamp alone marks the run's items. They used to carry an "sb " prefix; the Qwen4 brains read it as
# short for "sandbox" (2026-12-10 HA log: dropped from the item on turns 1-2, sent as list_name='sb' on turn 3,
# which failed and pushed turn 4 onto the shopping list). A marker must not look like a list name.
ITEMS = [f"bananas {STAMP}", f"oat milk {STAMP}", f"peanut butter {STAMP}", f"coffee filters {STAMP}"]
TURNS = [f"Add {ITEMS[0]} to the sandbox list.", f"Yes, add {ITEMS[1]}.", f"Also {ITEMS[2]}.", f"Yes, add {ITEMS[3]}."]


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers=H, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read() or b"{}")


def raw_items(entity=LIST):
    d = post("/api/services/todo/get_items?return_response", {"entity_id": entity})
    return d["service_response"][entity]["items"]


def items(entity=LIST):
    return [i["summary"] for i in raw_items(entity)]


def stamped(entity):
    """This run's items on a list (anything carrying the stamp), as (uid, summary)."""
    return [(i["uid"], i["summary"]) for i in raw_items(entity) if STAMP in i["summary"]]


ok = True
cid = None
for t in TURNS:
    body = {"text": t, "agent_id": AGENT, "language": "en"}
    if cid:
        body["conversation_id"] = cid
    t0 = time.time()
    d = post("/api/conversation/process", body)
    cid = d.get("conversation_id", cid)
    speech = d["response"]["speech"]["plain"]["speech"].replace("\n", " | ")
    print(f"{time.time()-t0:5.2f}s | {t!r:45} -> {speech[:80]}")
    if "|" in speech or len(speech) > 120:
        print("   !! suspicious long / multi-line reply (loop?)"); ok = False

present = items()
for it in ITEMS:
    hit = it in present
    print(("  ok  " if hit else "  MISS") + " " + it)
    ok &= hit

leaked = stamped(LEAK_LIST)
for _uid, summary in leaked:
    print(f"  LEAK {summary!r} landed on {LEAK_LIST}")
    ok = False

# Remove everything this run created, by uid, from both lists: an item stored under another spelling, or on the
# family list, must not outlive the run. Only items carrying this run's stamp are touched.
for entity in (LIST, LEAK_LIST):
    for uid, _summary in stamped(entity):
        post("/api/services/todo/remove_item", {"entity_id": entity, "item": uid})
print("cleanup done, sandbox now:", items(), "| stamped left on shopping list:", [s for _u, s in stamped(LEAK_LIST)])
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
