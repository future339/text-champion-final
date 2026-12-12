import json
import os

# replica_soup.py gives each of its two trainers a private state file
STATE_FILE = os.environ.get("SN56_STATE_FILE") or "/tmp/trainer_state.json"


def get_state() -> dict:
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def set_state(state: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)
