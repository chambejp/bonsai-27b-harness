"""Multi-step tool-calling scenarios with deterministic fake executors.

Each scenario: tools (OpenAI schema), initial user message, an executor that
mutates `state` and returns tool output strings, and a `success(state, final_text)`
predicate. The harness drives the loop; everything here is deterministic.
"""
import json


def _tool(name, desc, params):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object",
                       "properties": {k: {"type": t, "description": d} for k, (t, d) in params.items()},
                       "required": list(params.keys())}}}


SCENARIOS = []


# 1. Thermostat: read temp, conditionally adjust
SCENARIOS.append({
    "id": "tool-01-thermostat",
    "user": "Check the living room temperature. If it's above 75F, set the living room thermostat to 72. Then tell me what you did.",
    "tools": [
        _tool("get_temperature", "Get current temperature (F) of a room", {"room": ("string", "room name")}),
        _tool("set_thermostat", "Set target temperature (F) for a room", {"room": ("string", "room name"), "temperature": ("number", "target F")}),
    ],
    "init": lambda: {"temp": 79, "set_calls": []},
    "execute": lambda state, name, args: (
        "79" if name == "get_temperature"
        else (state["set_calls"].append(args) or "ok, thermostat set")),
    "success": lambda state, text: any(
        c.get("room", "").lower().replace("_", " ").strip() in ("living room", "livingroom")
        and float(c.get("temperature", 0)) == 72 for c in state["set_calls"]),
})

# 2. Calendar: find free slot, book it
SCENARIOS.append({
    "id": "tool-02-calendar",
    "user": "Book a 1-hour 'Dentist' appointment tomorrow anytime between 9:00 and 17:00 that doesn't clash with my existing events. Check my calendar first.",
    "tools": [
        _tool("list_events", "List tomorrow's calendar events with start/end times", {"day": ("string", "day, e.g. 'tomorrow'")}),
        _tool("create_event", "Create a calendar event", {"title": ("string", "event title"), "start": ("string", "HH:MM 24h"), "end": ("string", "HH:MM 24h")}),
    ],
    "init": lambda: {"created": []},
    "execute": lambda state, name, args: (
        json.dumps([{"title": "Standup", "start": "09:00", "end": "10:00"},
                    {"title": "Lunch w/ Sam", "start": "12:00", "end": "13:30"},
                    {"title": "Design review", "start": "15:00", "end": "16:00"}])
        if name == "list_events"
        else (state["created"].append(args) or "event created")),
    "success": lambda state, text: any(
        "dentist" in c.get("title", "").lower()
        and _slot_free(c.get("start", ""), c.get("end", "")) for c in state["created"]),
})


def _hm(s):
    try:
        h, m = s.strip().split(":")
        return int(h) * 60 + int(m)
    except Exception:
        return -1


def _slot_free(start, end):
    s, e = _hm(start), _hm(end)
    if s < 0 or e < 0 or e - s != 60 or s < 9 * 60 or e > 17 * 60:
        return False
    busy = [(540, 600), (720, 810), (900, 960)]
    return all(e <= b0 or s >= b1 for (b0, b1) in busy)


# 3. Notes: search then read then answer
SCENARIOS.append({
    "id": "tool-03-notes",
    "user": "What's the wifi password for the cabin? It's in my notes somewhere.",
    "tools": [
        _tool("search_notes", "Search notes, returns matching note ids and titles", {"query": ("string", "search terms")}),
        _tool("read_note", "Read full text of a note by id", {"note_id": ("string", "the note id")}),
    ],
    "init": lambda: {"read": []},
    "execute": lambda state, name, args: (
        json.dumps([{"id": "n-114", "title": "Cabin checklist"}, {"id": "n-89", "title": "Cabin trip packing"}])
        if name == "search_notes"
        else (state["read"].append(args.get("note_id")) or
              ("Cabin checklist: propane valve behind shed. Wifi network CabinNet, password trout-canyon-88. Water shutoff in crawlspace."
               if args.get("note_id") == "n-114" else "Packing: boots, headlamp, board games, coffee."))),
    "success": lambda state, text: "trout-canyon-88" in text,
})

# 4. Shopping: inventory diff -> add missing
SCENARIOS.append({
    "id": "tool-04-shopping",
    "user": "I want to make pancakes: I need flour, eggs, milk, butter, and baking powder. Check what's in the kitchen and add everything missing to my shopping list.",
    "tools": [
        _tool("check_kitchen", "List ingredients currently in the kitchen", {"category": ("string", "e.g. 'all'")}),
        _tool("add_to_list", "Add one item to the shopping list", {"item": ("string", "item name")}),
    ],
    "init": lambda: {"added": []},
    "execute": lambda state, name, args: (
        json.dumps({"in_kitchen": ["flour", "butter", "salt", "sugar", "coffee"]})
        if name == "check_kitchen"
        else (state["added"].append(args.get("item", "").lower()) or "added")),
    "success": lambda state, text: (
        all(any(need in a for a in state["added"]) for need in ["egg", "milk", "baking powder"])
        and not any("flour" in a or "butter" in a for a in state["added"])),
})

# 5. Email triage: find boss email, flag + draft reply
SCENARIOS.append({
    "id": "tool-05-email",
    "user": "Go through my unread email. Flag anything from my boss Marcus as important, and draft a short reply telling him the report will be ready Friday.",
    "tools": [
        _tool("list_unread", "List unread emails (id, from, subject)", {"folder": ("string", "e.g. 'inbox'")}),
        _tool("flag_important", "Flag an email as important", {"email_id": ("string", "the email id")}),
        _tool("draft_reply", "Save a draft reply to an email", {"email_id": ("string", "the email id"), "body": ("string", "reply text")}),
    ],
    "init": lambda: {"flagged": [], "drafts": []},
    "execute": lambda state, name, args: (
        json.dumps([{"id": "e-1", "from": "newsletter@deals.com", "subject": "50% off!"},
                    {"id": "e-2", "from": "marcus.webb@company.com", "subject": "Q3 report status?"},
                    {"id": "e-3", "from": "hr@company.com", "subject": "Benefits enrollment"}])
        if name == "list_unread"
        else (state["flagged"].append(args.get("email_id")) or "flagged") if name == "flag_important"
        else (state["drafts"].append(args) or "draft saved")),
    "success": lambda state, text: ("e-2" in state["flagged"]
        and any(d.get("email_id") == "e-2" and "friday" in d.get("body", "").lower() for d in state["drafts"])
        and "e-1" not in state["flagged"]),
})

# 6. Weather -> conditional reminder
SCENARIOS.append({
    "id": "tool-06-weather",
    "user": "Check tomorrow's weather. If there's a decent chance of rain, set a reminder for 7am to bring an umbrella. Otherwise don't set anything.",
    "tools": [
        _tool("get_forecast", "Get tomorrow's weather forecast", {"location": ("string", "location or 'home'")}),
        _tool("set_reminder", "Set a reminder", {"time": ("string", "HH:MM 24h"), "message": ("string", "reminder text")}),
    ],
    "init": lambda: {"reminders": []},
    "execute": lambda state, name, args: (
        json.dumps({"summary": "Showers likely", "rain_chance_pct": 70, "high_f": 61})
        if name == "get_forecast"
        else (state["reminders"].append(args) or "reminder set")),
    "success": lambda state, text: any(
        "umbrella" in r.get("message", "").lower() and _hm(r.get("time", "")) == 420
        for r in state["reminders"]),
})

# 7. Single-call baseline (should be trivial)
SCENARIOS.append({
    "id": "tool-07-timer",
    "user": "Set a timer for 10 minutes for the pasta.",
    "tools": [
        _tool("set_timer", "Set a countdown timer", {"minutes": ("number", "duration in minutes"), "label": ("string", "what the timer is for")}),
    ],
    "init": lambda: {"timers": []},
    "execute": lambda state, name, args: (state["timers"].append(args) or "timer started"),
    "success": lambda state, text: any(float(t.get("minutes", 0)) == 10 for t in state["timers"]),
})

# 8. No-tool-applies trap: must NOT invent a tool, should just answer
SCENARIOS.append({
    "id": "tool-08-trap",
    "user": "What's 15% of 240? Just tell me the number.",
    "tools": [
        _tool("get_temperature", "Get current temperature (F) of a room", {"room": ("string", "room name")}),
        _tool("set_timer", "Set a countdown timer", {"minutes": ("number", "duration in minutes"), "label": ("string", "what the timer is for")}),
    ],
    "init": lambda: {"calls": []},
    "execute": lambda state, name, args: (state["calls"].append(name) or "ok"),
    "success": lambda state, text: len(state["calls"]) == 0 and "36" in text,
})
