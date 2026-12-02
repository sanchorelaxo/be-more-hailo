# "Could not connect to my brain" — dual hailo-ollama service conflict

## Symptom

Any web-search / factual question → BMO says "Could not connect to my brain."
Log line: `Connection Error to http://127.0.0.1:8000/api/chat: Response ended prematurely`.

**Not** a web-search problem, and not necessarily a model problem — the LLM
service is dead or wedged.

## Root cause

The Pi has **two enabled systemd units that both run `hailo-ollama` on :8000**:

| Unit | Origin | Restart policy |
|------|--------|----------------|
| `hailo-ollama.service` | old/upstream install, still enabled | `Restart=on-failure`, `RestartSec=5` |
| `bmo-ollama.service` | the fork's correct service | `Restart=always`, `RestartSec=3` |

The old unit spawns orphaned `hailo-ollama` processes (they reparent to
init, PPID 1) that grab port 8000 + the NPU, then crash mid-request → the
serving instance dies → "Response ended prematurely". Meanwhile the correct
`bmo-ollama.service` can never bind ("Address already in use") and shows a
crash-loop with a climbing restart counter.

There may also be a `hailo-sanitize-proxy.service` pointing at a missing
script (`/usr/local/bin/hailo-sanitize-proxy.py`) that crash-loops as a side
show.

## Diagnosis (in order)

```bash
systemctl list-units --all | grep -i hailo   # BOTH services shown enabled?
systemctl status bmo-ollama                  # crash-loop? "Couldn't bind ... in use"?
ps -eo pid,ppid,cmd | grep "/usr/bin/hailo-ollama"  # stray orphan with PPID 1?
ss -tlnp | grep 8000                          # who owns the port?
```

`pgrep -f hailo-ollama` matches your own shell command string — use
`pgrep -x hailo-ollama` or grep for the exact `/usr/bin/hailo-ollama` path.

## Fix

```bash
# 1. Kill the conflict at the source: disable the OLD service.
sudo systemctl disable --now hailo-ollama.service
# 2. Also disable the broken sanitize proxy if it points at a missing script.
sudo systemctl disable --now hailo-sanitize-proxy.service   # if missing script
# 3. Kill every stray, confirm nothing is left, no respawn.
sudo pkill -9 -f hailo-ollama; sleep 5
pgrep -x hailo-ollama || echo "none"
ss -tlnp | grep 8000 || echo "port free"
lsof /dev/h1x-0 2>/dev/null || echo "npu free"
# 4. Start ONLY the correct service and verify stable + serving.
sudo systemctl start bmo-ollama.service
systemctl is-active bmo-ollama.service            # active
systemctl show bmo-ollama.service -p NRestarts    # stays 0
# 5. Confirm a real generation.
curl -s -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
  -d '{"model":"qwen3:1.7b","messages":[{"role":"user","content":"Say hello"}],"stream":false,"options":{"num_predict":20}}'
```

## Verification

- `bmo-ollama.service` shows `active`, `NRestarts=0`, same PID after ~1 min.
- The LLM returns a real answer (not the connection error).
- Restart BMO after fixing so it reconnects.

## Lesson

When BMO says "Could not connect to my brain," check the **service layer first**
— which hailo-ollama unit is enabled, is there a port conflict — before touching
BMO code. The same error has two different causes on this machine: this service
conflict AND the non-ASCII renderer 500 (see fixes-2026-08.md). Distinguish them
by: service conflict shows a crash-loop + "Address already in use"; renderer 500
shows a clean service but `HTTP 500` on a non-ASCII payload.
