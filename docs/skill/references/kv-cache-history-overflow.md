# Hailo-10H KV-cache history overflow → "Could not connect to my brain"

## Symptom
BMO answers the FIRST question or two, then every later voice turn dies with
`Connection Error to http://127.0.0.1:8000/api/chat: Response ended prematurely`
and BMO speaks "Could not connect to my brain."

This is DISTINCT from the systemd service conflict (references/hailo-service-conflict.md).
That one shows `Couldn't bind. Address already in use` and two hailo-ollama units.
This one has a clean single `bmo-ollama.service` (active, NRestarts=0) yet requests still fail.

## Root cause
The Hailo-10H NPU KV cache is small. `num_ctx: 4096` in BMO's payload does NOT match the
HEF's real, smaller cache. When the sent history (system prompt + ~20 messages) plus the
current turn exceeds the real cache, hailo-ollama's token reader logs
`Conversation context is full ... cache size was reached` and the streaming connection
drops mid-generation.

A single oversized message is enough to tip it: in the Aug 2026 session a 1865-char
assistant reply (the full result of a `use hermes, list skills` delegation) got saved into
`memory.json`, and once history reached ~6.4k chars / 22 messages every request died.

## The diagnostic that nails it
Run the exact same question through a fresh Brain vs one that loads memory.json:
```bash
cd ~/be-more-agent && source venv/bin/activate
python3 -c "from core.llm import Brain; b=Brain(persist=False); [print(c[:80]) for c in b.stream_think('hi')]"
# persist=False (no history)  -> WORKS
python3 -c "from core.llm import Brain; b=Brain(persist=True);  [print(c[:80]) for c in b.stream_think('hi')]"
# persist=True  (loads memory.json history) -> FAILS "Response ended prematurely"
```
Fresh works + loaded fails = history size problem. Not a dead service, not the renderer.

Bisect the trigger: dropping/truncating the one giant message makes the full history pass
(`num_ctx` value then no longer matters). Larger `num_ctx` (8192/16384) ALWAYS fails — the
HEF cache can't grow to match; raising it makes it worse, never better.

## Fix (implemented in core/llm.py)
1. `MAX_HISTORY_CHARS = 4000` constant.
2. `_with_current_context()` caps the non-system tail to `MAX_HISTORY_CHARS`, dropping
   OLDEST messages first while keeping system prompt + at least the last 2 messages.
   Applied at request-build time so it protects both `think()` and `stream_think()`
   before the payload is sent (do NOT rely on `_trim_history`, which runs at save time).
3. `_sanitize_messages()` also strips non-ASCII (`_NONASCII_RE = [^\x00-\x7f]`) — emojis
   and box-drawing are rejected by hailo-ollama's strict nlohmann/json renderer, same
   crash class as the wttr.in tables.

## Prevention
- Delegation uses `hermes -z <prompt>` (one-shot, prints ONLY final response) so verbose
  answers don't get stuffed into BMO's persistent history. The `-z` choice matters here:
  it keeps memory.json lean, which is exactly what avoids re-hitting this bug.
- Watch `memory.json` size; if a turn saves a very long assistant reply, cap or truncate it.

## Verification after fix
`persist=True` question returns a real answer; `pytest tests/unit` passes (86/86).
