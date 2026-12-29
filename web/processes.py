"""Ejecución limitada, seguimiento ligero de telemetría y limpieza de procesos locales."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from threading import Event, RLock, Timer
from time import monotonic

import psutil

_MODEL_RAM_LOCK = RLock()
_ACTIVE_LOCK = RLock()
_CPU_LOCK = RLock()
_ACTIVE_META = None
_LAST_CPU_SAMPLE = None
_LAST_CPU_PCT = 0.0
_PROC_CACHE = {}
_ENGINE_DIR = Path(__file__).resolve().parent.parent / "motor"
_CLI_PROGRESS_PREFIX = "__DOCUFORMA_PROGRESS__:"
_RECOVERABLE_CLI_ERRORS = {
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
    "FileNotFoundError": FileNotFoundError,
}
_FRACTION_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


def _sample_system_cpu_pct():
    """Calcula CPU% global compartido entre hilos (evita ceros en pools de Waitress)."""
    global _LAST_CPU_SAMPLE, _LAST_CPU_PCT
    try:
        times = psutil.cpu_times()
        now = monotonic()
        idle = float(times.idle) + float(getattr(times, "iowait", 0.0))
        total = sum(float(v) for v in times)
    except OSError:
        return _LAST_CPU_PCT
    with _CPU_LOCK:
        if _LAST_CPU_SAMPLE is None:
            _LAST_CPU_SAMPLE = (now, idle, total)
            return _LAST_CPU_PCT
        prev_at, prev_idle, prev_total = _LAST_CPU_SAMPLE
        if now - prev_at < 0.2:
            return _LAST_CPU_PCT
        d_total = total - prev_total
        d_idle = idle - prev_idle
        _LAST_CPU_SAMPLE = (now, idle, total)
        if d_total > 0:
            _LAST_CPU_PCT = round(max(0.0, min(100.0, ((d_total - d_idle) / d_total) * 100.0)), 1)
        return _LAST_CPU_PCT


_sample_system_cpu_pct()


def _stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            pass
        if process.poll() is None:
            process.kill()
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


@contextmanager
def exclusive_model_ram():
    """Evita que convivan dos modelos pesados de IA en RAM a la vez."""
    if str(_ENGINE_DIR) not in sys.path:
        sys.path.insert(0, str(_ENGINE_DIR))
    import entrenar_mistral
    from file_lock import exclusive_file_lock

    entrenar_mistral.ensure_dirs()
    with _MODEL_RAM_LOCK, exclusive_file_lock(entrenar_mistral.TRAIN_DIR / ".ram.lock", blocking=True):
        yield


def _set_active(pid, kind="", label=""):
    global _ACTIVE_META
    with _ACTIVE_LOCK:
        if pid is None:
            _ACTIVE_META = None
            return
        _ACTIVE_META = {
            "pid": pid,
            "kind": kind,
            "label": label,
            "started_at": monotonic(),
            "done": None,
            "total": None,
            "phase": "",
            "note": "",
        }


def update_active_progress(done=None, total=None, phase=None, note=None):
    with _ACTIVE_LOCK:
        if not _ACTIVE_META:
            return
        if done is not None:
            _ACTIVE_META["done"] = int(done)
        if total is not None and int(total) > 0:
            _ACTIVE_META["total"] = int(total)
        if phase is not None:
            _ACTIVE_META["phase"] = str(phase)[:80]
        if note is not None:
            _ACTIVE_META["note"] = str(note)[:180]


def parse_progress(line):
    """Extrae texto legible y fracción done/total desde la salida de los motores."""
    parts = line.split()
    if not parts:
        return None
    if parts[0] == "DECIDER_PROGRESS" and len(parts) > 1:
        frac = _FRACTION_RE.search(parts[1])
        done = int(frac.group(1)) if frac else None
        total = int(frac.group(2)) if frac else None
        msg = f"Decider está revisando las fotos ({parts[1]})…"
        return {"message": msg, "done": done, "total": total, "phase": "decider"}
    if parts[0] == "VALIDATOR_PROGRESS":
        values = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
        item = values.get("item", "")
        frac = _FRACTION_RE.search(item)
        done = int(frac.group(1)) if frac else None
        total = int(frac.group(2)) if frac else None
        msg = f"Validando fotos · ronda {values.get('ronda', '')} · {item}…"
        return {"message": msg, "done": done, "total": total, "phase": "decider"}
    return None


def progress_message(line):
    parsed = parse_progress(line)
    return parsed["message"] if parsed else None


def _collect_tree_stats(pid):
    """Suma RSS, hilos y CPU% del árbol de procesos sin bloquear entre hilos."""
    rss = 0
    threads = 0
    cpu = 0.0
    alive = 0
    seen_pids = set()
    with _CPU_LOCK:
        try:
            root = _PROC_CACHE.get(pid)
            if root is None or not root.is_running():
                root = psutil.Process(pid)
                _PROC_CACHE[pid] = root
            children = root.children(recursive=True)
            procs = []
            for candidate in (root, *children):
                cpid = candidate.pid
                seen_pids.add(cpid)
                cached = _PROC_CACHE.get(cpid)
                if cached is None or not cached.is_running():
                    cached = candidate
                    _PROC_CACHE[cpid] = cached
                procs.append(cached)
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            _PROC_CACHE.pop(pid, None)
            return 0, 0, 0.0, 0
        for stale in list(_PROC_CACHE):
            if stale not in seen_pids and stale != os.getpid():
                _PROC_CACHE.pop(stale, None)
        for proc in procs:
            try:
                with proc.oneshot():
                    rss += proc.memory_info().rss
                    threads += proc.num_threads()
                    cpu += proc.cpu_percent(interval=None)
                    alive += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                _PROC_CACHE.pop(proc.pid, None)
                continue
    return rss, threads, cpu, alive


def system_telemetry(model_max_gb=None):
    """Telemetría ligera de RAM y CPU del equipo y del proceso de IA activo."""
    vm = psutil.virtual_memory()
    cpu_pct = _sample_system_cpu_pct()
    cores = os.cpu_count() or 1
    try:
        load_1m = round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        load_1m = None

    with _ACTIVE_LOCK:
        active = dict(_ACTIVE_META) if _ACTIVE_META else None

    if active:
        rss_bytes, proc_threads, proc_cpu, proc_count = _collect_tree_stats(active["pid"])
        elapsed = max(0, int(monotonic() - active["started_at"]))
        done = active["done"]
        total = active["total"]
        pct = round((done / total) * 100.0, 1) if (done is not None and total) else None
        workload = {
            "active": proc_count > 0,
            "kind": active["kind"],
            "label": active["label"],
            "pid": active["pid"],
            "processes": proc_count,
            "threads": proc_threads,
            "cpu_percent": round(min(proc_cpu, cores * 100.0), 1),
            "rss_gb": round(rss_bytes / (1024**3), 2),
            "elapsed_s": elapsed,
            "phase": active["phase"],
            "done": done,
            "total": total,
            "percent": pct,
        }
        process_gb = workload["rss_gb"]
    else:
        rss_bytes, proc_threads, _, _ = _collect_tree_stats(os.getpid())
        process_gb = round(rss_bytes / (1024**3), 2)
        workload = {
            "active": False,
            "kind": "idle",
            "label": "En espera",
            "pid": os.getpid(),
            "processes": 1,
            "threads": proc_threads,
            "cpu_percent": 0.0,
            "rss_gb": process_gb,
            "elapsed_s": 0,
            "phase": "idle",
            "done": None,
            "total": None,
            "percent": None,
        }

    ram = {
        "used_gb": round((vm.total - vm.available) / (1024**3), 2),
        "total_gb": round(vm.total / (1024**3), 2),
        "available_gb": round(vm.available / (1024**3), 2),
        "percent": round(float(vm.percent), 1),
        "process_gb": process_gb,
        "model_max_gb": round(float(model_max_gb), 2) if model_max_gb is not None else None,
    }
    cpu = {
        "percent": cpu_pct,
        "cores": cores,
        "load_1m": load_1m,
    }
    return {"ram": ram, "cpu": cpu, "workload": workload}


def execute(command, progress=None, env=None, timeout=7200, kind="classify", label=""):
    expired = Event()
    options = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
        env=env,
        **options,
    ) as process:
        _set_active(process.pid, kind=kind, label=label)

        def stop():
            if process.poll() is None:
                expired.set()
                _stop_process(process)

        timer = Timer(timeout, stop)
        timer.start()
        try:
            for line in process.stdout:
                text = line.strip()
                parsed = parse_progress(text)
                if parsed:
                    update_active_progress(
                        done=parsed["done"],
                        total=parsed["total"],
                        phase=parsed["phase"],
                        note=parsed["message"],
                    )
                if progress:
                    progress(text)
            result = process.wait()
        finally:
            timer.cancel()
            _stop_process(process)
            _set_active(None)
        if expired.is_set():
            raise subprocess.TimeoutExpired(command, timeout)
        if result:
            raise RuntimeError("Falló la clasificación.")


def _run_entrenar_cli(subcommand, cli_args, progress_cb=None, timeout=7200):
    if str(_ENGINE_DIR) not in sys.path:
        sys.path.insert(0, str(_ENGINE_DIR))
    import entrenar_mistral

    entrenar_mistral.ensure_dirs()
    script = entrenar_mistral.PROJECT_ROOT / "motor" / "entrenar_mistral.py"
    env = os.environ.copy()
    env["DOCUFORMA_TRAIN_DIR"] = str(entrenar_mistral.TRAIN_DIR)
    env.setdefault("HF_HUB_OFFLINE", "1")
    kind = "train" if subcommand == "train" else "test"
    label = "Entrenamiento de modelos" if subcommand == "train" else "Prueba de clasificación"
    with tempfile.TemporaryDirectory(dir=entrenar_mistral.TRAIN_DIR) as tmpdir:
        result_path = Path(tmpdir) / "result.json"
        command = [
            sys.executable,
            "-u",
            str(script),
            subcommand,
            *cli_args,
            "--result-file",
            str(result_path),
        ]

        def on_line(line):
            if progress_cb and line.startswith(_CLI_PROGRESS_PREFIX):
                progress_cb(line[len(_CLI_PROGRESS_PREFIX) :].strip())

        with exclusive_model_ram():
            try:
                execute(command, progress=on_line, env=env, timeout=timeout, kind=kind, label=label)
            except RuntimeError as error:
                if result_path.is_file():
                    try:
                        payload = json.loads(result_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError, json.JSONDecodeError):
                        payload = None
                    if isinstance(payload, dict) and not payload.get("ok"):
                        exc_cls = _RECOVERABLE_CLI_ERRORS.get(payload.get("error_type"), RuntimeError)
                        raise exc_cls(payload.get("error") or str(error)) from error
                raise
        if not result_path.is_file():
            raise RuntimeError("El proceso terminó sin generar resultados.")
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not payload.get("ok"):
            exc_cls = _RECOVERABLE_CLI_ERRORS.get(
                payload.get("error_type") if isinstance(payload, dict) else None,
                RuntimeError,
            )
            message = payload.get("error") if isinstance(payload, dict) else None
            raise exc_cls(message or "No se pudo completar la operación con Mistral 1B.")
        return payload["payload"]


def train_adapter_subprocess(resolution=336, threads=6, epochs=80, source="web", progress_cb=None):
    """Entrena los tres modelos secuencialmente en un subproceso aislado."""
    return _run_entrenar_cli(
        "train",
        [
            "--resolution",
            str(int(resolution)),
            "--epochs",
            str(int(epochs)),
            "--threads",
            str(int(threads)),
            "--source",
            str(source),
        ],
        progress_cb=progress_cb,
        timeout=86400,
    )


def test_classify_image_subprocess(
    image_path, template_path=None, top_k=5, resolution=336, threads=6, trained_weight=0.35
):
    """Evalúa una fotografía en un subproceso aislado para no retener Mistral 1B en el servidor."""
    args = [
        "--image",
        str(image_path),
        "--top-k",
        str(int(top_k)),
        "--resolution",
        str(int(resolution)),
        "--threads",
        str(int(threads)),
        "--trained-weight",
        str(float(trained_weight)),
    ]
    if template_path is not None:
        args.extend(["--template", str(template_path)])
    return _run_entrenar_cli("test", args)
