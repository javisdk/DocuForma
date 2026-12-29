"""Programación diaria en la hora local del equipo que ejecuta DocuForma."""

from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import tempfile

from entrenar_mistral import TRAIN_DIR
from file_lock import exclusive_file_lock
from guard import InvalidInput, flag

SCHEDULE_FILE = TRAIN_DIR / "horario.json"


def next_run(hour, now):
    h, m = map(int, hour.split(":"))
    due = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if due <= now:
        due += timedelta(days=1)
    return due.isoformat(timespec="minutes")


def read_schedule():
    try:
        data = json.loads(SCHEDULE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data["enabled"], bool) or not valid_time(data["time"]):
            raise ValueError()
        if data["enabled"]:
            due = datetime.fromisoformat(data["next_run"])
            if due.tzinfo or due.strftime("%H:%M") != data["time"]:
                raise ValueError()
        return data
    except FileNotFoundError:
        return {"enabled": False, "time": "22:00", "next_run": None}
    except (OSError, ValueError, TypeError, KeyError):
        return {"enabled": False, "time": "22:00", "next_run": None, "error": "Vuelve a guardar el horario."}


def valid_time(value):
    return isinstance(value, str) and re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value)


def _write(data):
    with tempfile.NamedTemporaryFile("w", dir=SCHEDULE_FILE.parent, encoding="utf-8", delete=False) as tmp:
        json.dump(data, tmp)

    Path(tmp.name).replace(SCHEDULE_FILE)


def configure(enabled, hour, now=None):
    flag(enabled)
    if not valid_time(hour):
        raise InvalidInput("Elige una hora entre las 00:00 y las 23:59.")
    SCHEDULE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(SCHEDULE_FILE.with_suffix(".lock")):
        data = {
            "enabled": enabled,
            "time": hour,
            "next_run": next_run(hour, now or datetime.now()) if enabled else None,
        }
        _write(data)
        return data


def claim_due(now=None):
    """Una reserva por día. Si el servidor estuvo apagado, recupera una sola ejecución."""
    now = now or datetime.now()
    schedule = read_schedule()
    if not schedule["enabled"] or datetime.fromisoformat(schedule["next_run"]) > now:
        return False
    with exclusive_file_lock(SCHEDULE_FILE.with_suffix(".lock")):
        schedule = read_schedule()
        if not schedule["enabled"] or datetime.fromisoformat(schedule["next_run"]) > now:
            return False
        schedule["next_run"] = next_run(schedule["time"], now)
        _write(schedule)
        return True
