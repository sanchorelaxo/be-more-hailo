# Face ID on the Pi (bmo_face.py → face-recog-web pipeline)

Headless face recognition: `scripts/bmo_face.py` drives the Pi's existing
`~/face-recog-web` GStreamer pipeline (SCRFD detect → tracker → ArcFace embed →
LanceDB lookup) and prints ONE json line.

    ~/hailo-apps/venv_hailo_apps/bin/python3 scripts/bmo_face.py who     --app-dir ~/face-recog-web --timeout 8
    ... enroll --name Robert --app-dir ~/face-recog-web --timeout 12
    ... list | forget --name Robert

Use the **hailo venv** for the CLI (hailo_platform, GStreamer, post-process SOs),
but the repo's own `~/be-more-agent/venv/bin/python` for `tests/unit/`.

## Freeing the device before any run (mandatory)

Two independent owners must be cleared, and stopping the services is not enough
for either one:

    sudo systemctl stop bmo-voice bmo-web
    curl -s -m 20 -X POST 127.0.0.1:8000/api/generate -H 'Content-Type: application/json' \
         -d '{"model":"qwen3:1.7b","keep_alive":0}'      # NPU
    pgrep -af 'rpicam-vid|libcamera'                       # orphan camera children
    sudo kill <pid>                                        # only if one survives
    sudo fuser -v /dev/media0 /dev/video1 /dev/h1x-0       # all three must be empty

- **`bmo-web` owns the camera**, not just `bmo-voice`: `web_app.py` runs
  `rpicam-vid` for its preview. Stopping only `bmo-voice` leaves libcamera busy.
- **The NPU stays busy after `bmo-voice` stops** because `hailo-ollama` keeps the
  model resident; the symptom is `HAILO_OUT_OF_PHYSICAL_DEVICES` (or a raw
  HailoRT traceback / segfault). Always send the `keep_alive: 0` unload.
- **systemd does not reap the camera child**: a `rpicam-vid` started by
  `web_app.py` survives `systemctl stop bmo-web` and holds `/dev/media0` and
  `/dev/video1` while `fuser /dev/video0` looks clean. `fuser -v /dev/media0` and
  `pgrep -af rpicam` are the checks that actually see it.

## Pitfall: a pipeline on port 5000 answers from someone else's camera

The web app streams its capture to UDP **5000**. A pipeline created with the
default `udp_port=5000` will happily decode *that* stream, so `who` returns
plausible detections while its own `rpicam-vid` died at startup — a green result
with a dead capture path. `DEFAULT_UDP_PORT` is therefore **5199**, and
`_start_camera_stream()` waits ~1.5 s and raises `CameraBusy` with the tail of
rpicam's stderr (`ERROR: *** failed to acquire camera ... ***`) instead of
streaming to `/dev/null`. A run is only valid when its own producer is alive:
check `events > 0` AND no `camera_busy` refusal.

Generalises: any diagnostic that consumes a well-known port can silently read
another process's feed. Give the probe its own port and assert the producer.

## Pitfall: sink caps pinned to the frame size stall the aggregator

The Hailo reference graph emits **640x640** (detector square geometry) from
`hailoaggregator`, whatever the camera produced. A subclass that pins
`video/x-raw,width=<w>,height=<h>` on the appsink makes `videoconvert` attempt a
rescale it cannot do; negotiation fails and the aggregator blocks once its
bypass queue fills. Symptoms: `pipeline.start() -> True`, a handful of events
regardless of framerate (constant 5 per 10 s at 30/15/10 fps), and
`GST_DEBUG=hailoaggregator:6,hailocropper:5` showing the 640x640 vs WxH mismatch.
Fix is the CLI's `_appsink()` override: dimension-agnostic caps
(`queue ! videoconvert ! video/x-raw,format=RGB ! appsink ...`). Diagnose stalls
by counting buffers per element stage (source → tracker → cropper → detector →
aggregator) rather than guessing at throughput.

## Pitfall: unknown faces are stamped confidence 1.0

The app reports unrecognised faces with `label="Unknown"` and
`confidence=1.0`, so "pick the highest-confidence event" always selects Unknown
even when a real label was matched. `_dominant_face()` must skip Unknown labels
and report the best *known* label for the track.

## Reading the face DB

Records hold `samples_json` (list of `{id, sample_path, embedding[512]}`),
`avg_embedding`, and `classificaiton_confidence_threshold` (the app's typo; 0.7
by default). Open the DB through the pipeline you already collected from
(`pipe.get_db()`): constructing a second `Pipeline` just to open the DB starts a
second vdevice and the collection then yields **0 events** — collect first, read
the DB afterwards.

## Recognition needs a roughly frontal pose

Detection can be healthy (220/220 frames, conf ≈0.67) while the match is
Unknown: profile/away-from-camera faces fall under the 0.7 threshold. Before
theorising about a broken matcher, pull the saved sample
(`face_db/recognitions/<ts>_<label>.jpg`) and look at the subject's pose. Keep
`who`'s saved sample — it is the evidence for "was anyone even facing the
camera". Enrolling is idempotent for an existing name.

## Wrong name answered? First prove the face app ran at all

An identity answer has two possible authors — the face app (a measurement) or the
1.7B model (a guess from the chat history). Triage BEFORE touching the DB or the
embeddings:

    sudo journalctl -u bmo-voice --since "-20min" --no-pager | \
      grep -E "Transcribed|\[FACE\]|No pre-LLM action matched|\[TTS\] (Mid|Final)"

- `[FACE] recognize requested` + `[FACE] Result: {... 'label': ...}` → the scan
  ran; the label came from LanceDB, so look at the stored samples/pose.
- **`No pre-LLM action matched for: '<text>'` → the model answered and the label
  is confabulation.** It will name a person whose DB record was deleted hours
  ago. Widening the DB work is wasted effort; the bug is the intent gate.

Same read for enrollment: no `[FACE] enroll requested` line after the transcript
means the phrase never reached `_face_action`.

The journal splits a long reply into `[TTS] Mid:` / `[TTS] Final:` chunks, so a
name can sit in the Mid line while Final carries "I'm 89 percent sure." — grep
both, and use `--since "HH:MM"` (bare time); `--since "today HH:MM:SS"` fails
with `Failed to parse timestamp`.

## The intent gate: no word, no scan

`match_face_intent` (`core/face_id.py`) decides whether the camera is used at all:

| utterance | result | camera |
|---|---|---|
| contains `recognize` / `recognise` (any position) | `("recognize", None)` | scans (~11 s) |
| `who am i`, `do you know me`, `who is that`, `what's my name`, `identify me` | `None` | untouched |
| imperative + face verb (`enroll/register/hold/add/memorize … this face`) | `("enroll", name)` | scans |
| same but opening `do you…` / `can you…` (`_QUESTION_OPENER`) | `None` | untouched |
| `do you see me?`, `what is this?` | `None` | camera/VLM route |

A false negative is not a refusal, it is a fabricated answer: the small model
invents a plausible name from the conversation. When a phrasing is missing,
extend the WORD match, never re-add identity paraphrases — that is the rule.

A false positive costs ~11 s of NPU + camera and "I can't see a face", so prefer
the broad word match over clever phrase lists.

## Proving the gate end-to-end on the robot

`scripts/face_trigger_probe.py` (copy to the Pi's `/tmp/`, run with the APP venv)
pushes three turns through the deployed `Brain` + `Camera` + `FaceID` — no wake
word, no STT, no service restart — and prints each answer plus whether the
camera stayed up:

    sudo systemctl stop bmo-voice bmo-web; sleep 3
    cd ~/be-more-agent && RUST_LOG=warn timeout 260 venv/bin/python /tmp/face_trigger_probe.py
    sudo systemctl start bmo-voice bmo-web

Expected: the no-word line shows `No pre-LLM action matched`, the two recognize
lines show `[FACE] Result` carrying the enrolled label, and `camera running`
returns to `False` once the probe stops it. A `camera_busy` here means a leftover
`rpicam-vid` / `bmo-face` still owns the device.

Unit-test the gate in `tests/unit/test_face_id_intents.py` (pure strings, no
hardware) and assert the NEGATIVE side too — a phrase without the word must
return `None`, or the rule silently erodes.

## Result shapes

    {"ok": true,  "known": true,  "label": "Robert", "confidence": 0.93, "events": 38, "sample": "..."}
    {"ok": false, "reason": "agent_running", "hint": "stop bmo-voice first: ..."}
    {"ok": false, "reason": "camera_busy",   "error": "ERROR: *** failed to acquire camera ..."}
    {"ok": false, "reason": "no_face"}      # camera up, nobody detected

Exit status is 0 iff the json says ok, so shells can branch on it. Restore
`sudo systemctl start bmo-voice bmo-web` when the runs are done, and confirm both
report `active` plus a clean journal.
