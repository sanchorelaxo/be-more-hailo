"""Prove the face-recognition gate on the robot through BMO's own Brain.

Pushes utterances through the deployed Brain + Camera + FaceID exactly as
agent_hailo.py wires them — no wake word, no STT, no service restart — and prints
what each turn produced plus whether the camera was left running.

Expected on a healthy robot:
  * a line without "recognize"/"recognise"  -> 'No pre-LLM action matched', camera untouched
  * a line with it                          -> [FACE] Result: {... 'label': <enrolled name>}
  * a trailing 'camera running: False'      -> the probe gave the camera back

    sudo systemctl stop bmo-voice bmo-web; sleep 3
    cd ~/be-more-agent && RUST_LOG=warn timeout 260 \
        venv/bin/python /tmp/face_trigger_probe.py ["custom line" ...]
    sudo systemctl start bmo-voice bmo-web

Stop the services first: they hold /dev/media0 and the NPU. Run with the APP
venv (~/be-more-agent/venv) — the hailo venv is for scripts/bmo_face.py itself.
"""
import json
import os
import sys

REPO = os.environ.get("BMO_REPO", "/home/sanchobot/be-more-agent")
sys.path.insert(0, REPO)

from core.camera import Camera  # noqa: E402
from core.face_id import FaceID  # noqa: E402
from core.llm import Brain  # noqa: E402

# The three turns that catch both regressions: a phrase that must NOT scan, the
# bare imperative that once fell through to the model, and the long-standing one.
DEFAULT_LINES = [
    "hey bmo, who am i",
    "hey bmo, recognize me.",
    "hey bmo, do you recognise me?",
]
LINES = sys.argv[1:] or DEFAULT_LINES

cam = Camera()
print("camera.start():", cam.start(), "running:", cam.running)

brain = Brain(persist=False)
brain.face_id = FaceID(camera=cam)

for line in LINES:
    print(f"\nUSER: {line!r}")
    print("BMO :", json.dumps(brain.think(line)))
    print("camera running:", cam.running)

cam.stop()
print("\ndone, camera running:", cam.running)
