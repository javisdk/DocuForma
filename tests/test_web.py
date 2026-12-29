"""Pruebas con documentos e imágenes sintéticos. Ninguna escribe en el almacén activo."""

import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import unittest
from datetime import datetime
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
SANDBOX = tempfile.TemporaryDirectory(prefix="docuforma-test-")
BASE = Path(SANDBOX.name)
os.environ.update(
    DOCUFORMA_TRAIN_DIR=str(BASE / "training"),
    HF_HUB_OFFLINE="1",
)

import app as web  # noqa: E402
import aprendizaje_decision as decision  # noqa: E402
import numpy as np  # noqa: E402
import entrenar_mistral as engine  # noqa: E402
import pymupdf  # noqa: E402
from docx import Document  # noqa: E402
from processes import execute, train_adapter_subprocess  # noqa: E402
from file_lock import exclusive_file_lock  # noqa: E402
import subprocess  # noqa: E402

from PIL import Image  # noqa: E402

os.environ["DOCUFORMA_MCP_DIRS"] = str(BASE)
PHOTOS = []
for index, color in enumerate(("red", "blue", "green")):
    photo = BASE / f"imagen-{index}.jpg"
    Image.new("RGB", (180, 160), color).save(photo)
    PHOTOS.append(photo)
TEMPLATE = BASE / "ejemplo.docx"
example = Document()
example.add_paragraph("{{Paisaje}}")
example.add_paragraph("{{Retrato}}")
example.save(TEMPLATE)


def upload(path):
    return io.BytesIO(path.read_bytes()), path.name


def wait(client, url, expected, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(url)
        assert response.status_code == 200, response.status_code
        data = response.get_json()
        if data["status"] in expected:
            return data
        if data["status"] == "error" or data.get("export_error"):
            raise AssertionError(data["message"])
        time.sleep(0.25)
    raise AssertionError("Tiempo de proceso agotado")


class WebTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(engine.TRAIN_DIR, BASE / "training")
        self.client = web.app.test_client()
        self.client.get("/").close()
        engine.save_dataset({"version": 1, "samples": []})


    def test_model_status_serializable(self):
        overlay = engine.TrainedModelOverlay(BASE / "sin-adaptador.pt")
        self.assertIsInstance(overlay.active, bool)
        json.dumps({"active": overlay.active})

    def test_lightweight_start(self):
        subprocess.run(
            [sys.executable, "-c", "import app,sys; assert not {'torch','transformers'} & sys.modules.keys()"],
            cwd=ROOT / "web",
            check=True,
            timeout=30,
        )

    def test_static_references(self):
        static = ROOT / "web/static"
        html = (static / "index.html").read_text(encoding="utf-8")
        app_js = (static / "app.js").read_text(encoding="utf-8")
        ids = re.findall(r' id="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)))
        refs = re.findall(r'\$\("([a-z0-9_-]+)"\)', app_js)
        self.assertFalse(set(refs) - set(ids))
        self.assertFalse(set(re.findall(r'href="#([^"]+)"', html)) - set(ids))
        self.assertIn(
            '<option value="decider" selected>Mistral + Decider XHigh · máx. 5,1 GB RAM</option>', html
        )
        self.assertIn('<option value="decider_low">Mistral + Decider Low · máx. 3,9 GB RAM</option>', html)
        self.assertNotIn('value="mistral"', html)
        self.assertNotIn('value="cloud"', html)
        self.assertNotIn('id="decider_strictness"', html)
        self.assertNotIn('id="decider_allow_empty"', html)
        self.assertNotIn('id="adv-cloud-group"', html)
        self.assertIn('id="engine-ram-indicator"', html)
        self.assertIn('id="telemetry-grid"', html)
        self.assertIn('id="spark-ram-line"', html)
        self.assertIn('id="spark-cpu-line"', html)
        self.assertIn("docuforma.engine", app_js)
        self.assertIn("/api/jobs/decision-low", app_js)
        self.assertIn("/api/system/telemetry", app_js)
        self.assertIn("#preview-working", app_js)

    def test_local_origin_and_headers(self):
        response = self.client.get("/")
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        response.close()
        link = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}
        with self.client.get("/", headers=link) as result:
            self.assertEqual(result.status_code, 200)
        self.assertEqual(self.client.get("/api/training/state", headers=link).status_code, 403)
        for url in ("/mcp", "/api/mcp/toggle", "/api/jobs"):
            response = self.client.post(url, headers={"Origin": "https://example.invalid"}, json={})
            self.assertEqual(response.status_code, 403)
            self.assertTrue(response.is_json)
            self.assertNotIn("Access-Control-Allow-Origin", response.headers)

    def test_invalid_requests(self):
        for url, data in [
            ("/api/training/process", {"epochs": 0}),
            ("/api/training/process", {"threads": True}),
            ("/api/mcp/toggle", {"enabled": "false"}),
        ]:
            with self.subTest(url=url, data=data):
                response = self.client.post(url, json=data)
                self.assertEqual(response.status_code, 400)
                self.assertNotIn(str(ROOT), response.text)
        for removed in ("/api/cloud/config", "/api/cloud/test", "/api/jobs/cloud"):
            self.assertIn(self.client.post(removed, json={}).status_code, (404, 405))
        self.assertEqual(self.client.get("/api/cloud/config").status_code, 404)
        self.assertEqual(self.client.get("/api/jobs/unknown").status_code, 404)
        self.assertEqual(self.client.post("/api/training/process", data="bad").status_code, 415)
        self.assertEqual(self.client.get("/api/mcp/toggle").status_code, 405)

    def test_limits_and_options(self):
        for args in (
            {"decider_weight": 0.25},
            {"threads": "20"},
            {"use_trained": "false"},
            {"resolution": 225},
            {"family": float("nan")},
            {"chain": []},
            {"decider_strictness": "flexible"},
            {"decider_allow_empty": False},
        ):
            with self.assertRaises(ValueError):
                web.options(args)
        opts = web.options({"resolution": "336", "decider_weight": "0.30"})
        self.assertEqual(opts["resolution"], 336)
        self.assertEqual(opts["decider_strictness"], "estricto")
        self.assertTrue(opts["decider_allow_empty"])
        for query in (
            "limit=0",
            "offset=-3",
            "filter=x",
            "q=a&q=b",
            "brief=2",
            "brief=1&limit=-1",
            "limit=201",
        ):
            self.assertEqual(self.client.get("/api/training/state?" + query).status_code, 400)

    def test_empty(self):
        data = self.client.get("/api/training/state?limit=48").get_json()
        self.assertEqual(data["total"], 0)
        self.assertEqual(data["catalog"], [])
        self.assertNotIn("samples", self.client.get("/api/training/state?brief=1").get_json())
        self.assertEqual(self.client.post("/api/training/process", json={}).status_code, 400)

    def test_requires_template(self):
        with patch.object(web.QUEUE, "submit") as submit:
            r = self.client.post("/api/jobs", data={"photos": upload(PHOTOS[0])})
            self.assertEqual(r.status_code, 400)
            self.assertIn("plantilla", r.get_json()["error"].lower())
            submit.assert_not_called()
        import mcp_server
        tool = next(t for t in mcp_server.TOOLS if t["name"] == "crear_trabajo_clasificacion")
        self.assertIn("ruta_documento", tool["inputSchema"].get("required", []))

    def test_invalid_document_and_photos(self):
        before = set(web.WORK.iterdir())
        for data in (
            {"document": (io.BytesIO(b""), "empty.pdf")},
            {"document": upload_as_invalid_doc(PHOTOS[0])},
            {"photos": (io.BytesIO(b"bad"), "photo.jpg")},
            {"photos": upload(PHOTOS[0]), "settings": "[]"},
        ):
            self.assertEqual(self.client.post("/api/jobs", data=data).status_code, 400)
        self.assertEqual(
            self.client.post(
                "/api/jobs/decision-low", data={"photos": upload(PHOTOS[0]), "settings": "[]"}
            ).status_code,
            400,
        )
        self.assertEqual(set(web.WORK.iterdir()), before)

    def test_protected_document_message(self):
        pdf = BASE / "ejemplo.pdf"
        with pymupdf.open() as doc:
            doc.new_page().insert_text((50, 50), "Paisaje")
            doc.save(pdf)
        with pymupdf.open(pdf) as original:
            encrypted = original.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw=os.urandom(8).hex(),
                user_pw=os.urandom(8).hex(),
            )
        result = self.client.post(
            "/api/jobs", data={"document": (io.BytesIO(encrypted), pdf.name), "action": "convert"}
        )
        self.assertEqual(result.status_code, 202)
        url = "/api/jobs/" + result.get_json()["id"]
        state = wait(self.client, url, {"error"})
        self.assertIn("sin contraseña", state["message"])
        self.assertNotIn(str(ROOT), state["message"])
        self.assertEqual(self.client.delete(url).status_code, 200)

    def test_daily_training(self):
        clock = web.training_clock
        self.addCleanup(clock.SCHEDULE_FILE.unlink, missing_ok=True)
        url = "/api/training/schedule"
        for value in ("24:00", "12:60", "8:15", "12:45Z", None):
            self.assertEqual(self.client.put(url, json={"enabled": True, "time": value}).status_code, 400)
        self.assertEqual(self.client.put(url, json={"enabled": 1, "time": "10:00"}).status_code, 400)
        data = {"enabled": True, "time": "21:45"}
        saved = self.client.put(url, json=data)
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(
            self.client.get("/api/training/state?brief=1").get_json()["schedule"], saved.get_json()
        )
        clock.configure(True, "21:45", datetime(2026, 12, 12, 21, 44))
        with (
            patch.object(web.TRAIN_QUEUE, "submit") as submit,
            patch.object(web, "TRAINING_JOB", {"status": "idle"}),
        ):
            self.assertFalse(web.check_training_schedule(datetime(2026, 12, 12, 21, 45)))
            submit.assert_not_called()
            engine.add_sample(PHOTOS[0], "Retrato")
            self.assertFalse(web.check_training_schedule(datetime(2026, 12, 13, 21, 44)))
            web.TRAINING_JOB["status"] = "running"
            self.assertFalse(web.check_training_schedule(datetime(2026, 12, 13, 21, 45)))
            web.TRAINING_JOB["status"] = "idle"
            now = datetime(2026, 12, 15, 8)
            self.assertTrue(web.check_training_schedule(now))
            web.TRAINING_JOB["status"] = "idle"
            self.assertFalse(web.check_training_schedule(now))
            self.assertEqual(clock.read_schedule()["next_run"], "2026-12-15T21:45")
            submit.assert_called_once_with(web._run_training, 336, 80, 6, "scheduled")
            self.client.put(url, json=dict(data, enabled=False))
            self.assertFalse(web.check_training_schedule(datetime(2026, 12, 18)))

    def test_learn_after_pdf(self):
        key = "a" * 32
        url = "/api/jobs/" + key
        with self.client.session_transaction() as session:
            session["owner"] = "test"
        job = dict(
            id=key,
            owner="test",
            status="review",
            lock=web.RLock(),
            path=BASE,
            settings={"dedupe": False},
            names={},
            photos={"a": PHOTOS[0], "b": PHOTOS[1]},
            identities={},
            slots=[{"id": 1, "title": "Retrato"}, {"id": 2, "title": "Paisaje"}],
        )
        web.JOBS[key] = job
        self.addCleanup(web.JOBS.pop, key)
        reply = self.client.post(url + "/feedback", json={"slot_id": 1, "photo_id": "a"})
        self.assertEqual(reply.status_code, 200)
        self.assertIsNone(reply.get_json()["sample_id"])
        selection = {"1": "a", "2": "b"}
        with (
            patch.object(web.QUEUE, "submit") as submit,
            patch.object(web, "export"),
            patch.object(web, "export_pdf") as pdf,
        ):

            def generate(confirmed):
                result = self.client.post(url + "/export", json=dict(selection=selection, confirmed=confirmed))
                self.assertEqual(result.status_code, 202)
                fn, *args = submit.call_args.args
                fn(*args)

            invalid = dict(selection=selection, confirmed={"1": "b"})
            self.assertEqual(self.client.post(url + "/export", json=invalid).status_code, 400)
            submit.assert_not_called()
            generate({})
            self.assertEqual(job["learning"]["status"], "off")
            with self.assertLogs(web.app.logger, level="ERROR"):
                pdf.side_effect = OSError()
                generate({"1": "a"})
                self.assertEqual(job["status"], "review")
                pdf.side_effect = None
                with patch.object(web, "add_samples", side_effect=OSError()):
                    generate({"1": "a"})
            self.assertEqual(engine.load_dataset()["samples"], [])
            self.assertEqual(job["status"], "exported")
            self.assertEqual(job["learning"]["status"], "error")
            retry = self.client.post(url + "/retry-training")
            self.assertEqual(retry.get_json(), {"count": 1, "status": "saved"})
            self.assertEqual(self.client.post(url + "/retry-training").status_code, 409)
            generate({"1": "a"})
            samples = engine.load_dataset()["samples"]
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0]["review_refs"], [key + ":1"])

    def test_repeated_confirmation_preserves_training(self):
        engine.add_sample(PHOTOS[0], "Retrato", review_ref="first:1")
        data = engine.load_dataset()
        data["samples"][0]["trained_in_version"] = 7
        engine.save_dataset(data)
        engine.add_sample(PHOTOS[0], "Retrato", review_ref="second:1")
        self.assertEqual(engine.load_dataset()["samples"][0]["trained_in_version"], 7)

    def test_decision_heads(self):
        for dimension in (2, 8):
            x = np.eye(2, dimension, dtype=np.float32)
            x = np.repeat(x, 2, axis=0)
            targets = np.array([0, 0, 1, 1])
            center, weights = decision.fit_head(x, targets, 2)
            self.assertEqual(weights.shape, (dimension, 2))
            self.assertTrue(np.array_equal(((x - center) @ weights).argmax(axis=1), targets))
        scores = np.array([[0.0, 0.1, 0.2]])
        with patch.object(decision, "support", return_value=(np.array([[0.9, 0.8, 0.0]]), 3)):
            self.assertEqual(decision.apply_support(scores, "decider-4b", [], [], 1), 3)
        self.assertEqual(scores[0, 0], 0.0)
        self.assertGreater(scores[0, 1], 0.1)
        self.assertEqual(scores[0, 2], 0.2)

    def test_legacy_training_requires_deciders(self):
        sample = engine.add_sample(PHOTOS[0], "Paisaje")
        previous = {"active": True, "version": 1}
        sample["trained_in_version"] = 1
        with patch.object(engine, "load_model_meta", return_value=previous):
            status = engine.dataset_summary({"samples": [sample]})
        self.assertFalse(status["training_complete"])
        self.assertEqual(status["pending_samples"], 1)
        self.assertFalse(any(m["active"] for m in status["models"][1:]))

    def test_batch_rollback(self):
        data = {"photos": [upload(PHOTOS[0]), (io.BytesIO(b"bad"), "invalid.jpg")], "label": "Retrato"}
        self.assertEqual(self.client.post("/api/training/samples", data=data).status_code, 400)
        self.assertEqual(engine.load_dataset()["samples"], [])

    def test_training_photo_page_and_edits(self):
        r = self.client.post(
            "/api/training/samples", data={"label": "Retrato", "photos": [upload(p) for p in PHOTOS]}
        )
        self.assertEqual(r.status_code, 201)
        first = self.client.get("/api/training/state?limit=1&filter=pending").get_json()
        second = self.client.get("/api/training/state?limit=1&offset=1").get_json()
        item = first["samples"][0]
        self.assertNotIn("image_path", item)
        self.assertNotEqual(item["id"], second["samples"][0]["id"])
        for suffix in ("", "?full=1"):
            with self.client.get(item["preview_url"] + suffix) as image:
                self.assertEqual(image.mimetype, "image/jpeg")
        url = "/api/training/samples/" + item["id"]
        self.assertEqual(self.client.patch(url, json={"label": []}).status_code, 400)
        self.assertEqual(self.client.patch(url, json={"label": "Armario técnico"}).status_code, 200)
        self.assertEqual(self.client.get("/api/training/state?q=armario").get_json()["total"], 1)
        self.assertEqual(self.client.delete(url).status_code, 200)
        self.assertEqual(self.client.delete(url).status_code, 404)
        self.assertEqual(self.client.get(item["preview_url"]).status_code, 404)

    def test_concurrent_reviews(self):
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda p: engine.add_sample(p, "Retrato", review_ref="review:1"), PHOTOS))
        self.assertEqual(len(engine.load_dataset()["samples"]), 1)

    def test_telemetry_endpoint(self):
        r = self.client.get("/api/system/telemetry?engine=decider")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertIn("ram", data)
        self.assertIn("cpu", data)
        self.assertIn("workload", data)
        self.assertGreater(data["ram"]["total_gb"], 0)
        self.assertEqual(data["ram"]["model_max_gb"], 5.1)
        r_low = self.client.get("/api/system/telemetry?engine=decider_low")
        self.assertEqual(r_low.get_json()["ram"]["model_max_gb"], 3.9)
        self.assertEqual(self.client.get("/api/system/telemetry?engine=cloud").status_code, 400)
        self.assertEqual(self.client.get("/api/system/telemetry?engine=mistral").status_code, 400)

    @unittest.skipIf(os.name == "nt", "Permisos POSIX")
    def test_private_stdio(self):
        import stat
        target = BASE / "stdio"
        query = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                 "params": {"name": "listar_catalogo", "arguments": {}}}
        p = subprocess.run([sys.executable, "iniciar_mcp.py"], cwd=ROOT, timeout=30,
                           input=json.dumps(query)+"\n", capture_output=True, text=True,
                           env=dict(os.environ, DOCUFORMA_TRAIN_DIR=str(target)), check=True)
        self.assertIn("result", json.loads(p.stdout))
        self.assertEqual(stat.S_IMODE(target.stat().st_mode) & 0o077, 0)

    def test_private_defaults(self):
        self.assertFalse(self.client.get("/api/mcp/status").get_json()["enabled"])
        self.assertFalse((ROOT / "motor/clasificar_cloud.py").exists())

    def test_mcp(self):
        self.addCleanup(web.MCP_STATE.update, enabled=False)
        web.MCP_STATE.update(enabled=True)
        def rpc(method, params):
            return self.client.post(
                "/mcp", json={"jsonrpc": "2.0", "method": method, "id": 1, "params": params}
            )

        tools = rpc("tools/list", {}).get_json()["result"]["tools"]
        tool_names = {t["name"] for t in tools}
        self.assertGreaterEqual(len(tools), 24)
        for expected in (
            "listar_catalogo",
            "editar_muestra_entrenamiento",
            "obtener_muestra_preview",
            "gestionar_horario_entrenamiento",
            "estado_sistema",
            "listar_trabajos",
            "crear_trabajo_clasificacion",
            "crear_trabajo_conversion",
            "estado_trabajo",
            "sugerir_asignacion_trabajo",
            "exportar_trabajo",
            "importar_trabajo_a_entrenamiento",
            "registrar_feedback_decision",
            "eliminar_trabajo",
            "listar_logs_mcp",
            "obtener_resumen_completo",
        ):
            self.assertIn(expected, tool_names)

        r = rpc("tools/call", {"name": "listar_catalogo", "arguments": {}})
        self.assertTrue(r.get_json()["result"]["content"])
        r = rpc("tools/call", {"name": "obtener_foto_preview", "arguments": {"ruta_foto": str(PHOTOS[0])}})
        self.assertEqual(r.get_json()["result"]["content"][1]["type"], "image")
        self.assertTrue(
            rpc("tools/call", {"name": "listar_fotos_disponibles", "arguments": {"limite": -1}}).get_json()[
                "result"
            ]["isError"]
        )
        engine.add_samples([{"image_path": p, "label": "Retrato"} for p in PHOTOS])
        r = rpc(
            "tools/call",
            {"name": "listar_dataset_entrenamiento", "arguments": {"limite": 1, "desplazamiento": 1, "filtro": "pending"}},
        )
        page = json.loads(r.get_json()["result"]["content"][0]["text"])
        self.assertEqual(page["total"], len(PHOTOS))
        self.assertEqual(len(page["muestras"]), 1)
        sid = page["muestras"][0]["id"]
        edited = rpc(
            "tools/call",
            {"name": "editar_muestra_entrenamiento", "arguments": {"sample_id": sid, "etiqueta": "Paisaje"}},
        ).get_json()["result"]
        self.assertFalse(edited.get("isError", False))
        prev = rpc(
            "tools/call",
            {"name": "obtener_muestra_preview", "arguments": {"sample_id": sid}},
        ).get_json()["result"]
        self.assertEqual(prev["content"][1]["type"], "image")
        sys_res = json.loads(
            rpc("tools/call", {"name": "estado_sistema", "arguments": {}}).get_json()["result"]["content"][0]["text"]
        )
        self.assertIn("telemetry", sys_res)
        self.assertEqual(set(sys_res["engines"]), {"decider", "decider_low"})
        summary = json.loads(
            rpc("tools/call", {"name": "obtener_resumen_completo", "arguments": {}}).get_json()["result"]["content"][0]["text"]
        )
        self.assertIn("sistema", summary)
        self.assertIn("trabajos", summary)
        resources = {res["uri"] for res in rpc("resources/list", {}).get_json()["result"]["resources"]}
        self.assertIn("docuforma://estado-sistema", resources)
        self.assertIn("docuforma://trabajos", resources)
        self.assertEqual(
            rpc("resources/read", {"uri": "docuforma://estado-sistema"}).get_json()["result"]["contents"][0]["mimeType"],
            "application/json",
        )
        prompts = {p["name"] for p in rpc("prompts/list", {}).get_json()["result"]["prompts"]}
        self.assertIn("flujo_completo_informe", prompts)
        self.assertIn("auditar_y_mejorar_dataset", prompts)
        self.assertIn("error", rpc("tools/call", []).get_json())
        self.assertEqual(self.client.post("/api/mcp/toggle", json={"enabled": False}).status_code, 200)
        self.assertEqual(rpc("ping", {}).status_code, 503)

    def test_portable_file_lock(self):
        lock_path = BASE / "portable.lock"
        with exclusive_file_lock(lock_path):
            self.assertTrue(lock_path.is_file())
            self.assertEqual(lock_path.stat().st_size, 1 if os.name == "nt" else 0)
        with exclusive_file_lock(lock_path, blocking=False):
            self.assertTrue(lock_path.is_file())

    def test_timeout(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            execute([sys.executable, "-c", "import time; time.sleep(2)"], timeout=0.1)

    @unittest.skipUnless(shutil.which("soffice"), "Requiere LibreOffice")
    def test_convert_and_session(self):
        result = self.client.post("/api/jobs", data={"document": upload(TEMPLATE), "action": "convert"})
        self.assertEqual(result.status_code, 202)
        url = "/api/jobs/" + result.get_json()["id"]
        self.assertEqual(web.app.test_client().get(url).status_code, 404)
        wait(self.client, url, {"exported"})
        with self.client.get(url + "/download/pdf") as r, pymupdf.open(stream=r.data, filetype="pdf") as pdf:
            self.assertGreater(len(pdf), 0)
            self.assertFalse(pdf.permissions & pymupdf.PDF_PERM_MODIFY)
        with self.client.get(url + "/download/docx") as r:
            converted = Document(io.BytesIO(r.data))
            self.assertEqual([slot.title for slot in web.collect_slots(converted)], ["Paisaje", "Retrato"])
        self.assertEqual(self.client.post(url + "/suggest", json={"selection": {}}).status_code, 409)

        path = web.JOBS[result.get_json()["id"]]["path"]
        self.assertEqual(web.app.test_client().delete(url).status_code, 404)
        self.assertTrue(path.is_dir())
        self.assertEqual(self.client.delete(url).status_code, 200)
        self.assertFalse(path.exists())
        self.assertEqual(self.client.get(url).status_code, 404)

    @unittest.skipUnless(os.getenv("DOCUFORMA_TEST_MODELS") == "1", "Requiere modelos locales")
    def test_local_engines(self):
        engine.add_sample(PHOTOS[0], "Paisaje")
        engine.add_sample(PHOTOS[1], "Retrato")
        clock = web.training_clock
        for path in (
            clock.SCHEDULE_FILE,
            engine.META_FILE,
            engine.CHECKPOINT_FILE,
            engine.DECISION_FILE,
            engine.HISTORY_FILE,
        ):
            self.addCleanup(path.unlink, missing_ok=True)
        clock.configure(True, "14:00", datetime(2026, 12, 14, 13))
        self.assertTrue(web.check_training_schedule(datetime(2026, 12, 14, 14)))
        web.TRAIN_QUEUE.submit(lambda: None).result(timeout=300)
        state = self.client.get("/api/training/state?brief=1").get_json()
        self.assertEqual(state["job"]["status"], "done", state["job"]["message"])
        summary = state["summary"]
        self.assertTrue(summary["training_complete"])
        self.assertEqual(summary["model"]["source"], "scheduled")
        self.assertEqual(set(summary["model"]["deciders"]), {"decider-4b", "decider-2b"})
        self.assertEqual(summary["pending_samples"], 0)
        self.assertEqual(len([m for m in summary["models"] if m["active"]]), 3)
        self.assertFalse({"torch", "transformers"} & sys.modules.keys())
        version = summary["model"]["version"]
        for endpoint in ("/api/jobs", "/api/jobs/decision", "/api/jobs/decision-low"):
            result = self.client.post(
                endpoint, data={"document": upload(TEMPLATE), "photos": upload(PHOTOS[0]), "settings": json.dumps({"pdf_protect": False})}
            )
            self.assertEqual(result.status_code, 202)
            url = "/api/jobs/" + result.get_json()["id"]
            review = wait(self.client, url, {"review"}, 300)
            self.assertTrue(review["slots"])
            status = review["decider_summary"] or review["validation_summary"]
            self.assertEqual(status["version_aprendida"], version)
            photo_id = self.client.post(url + "/photos", data={"photo": upload(PHOTOS[1])}).get_json()["id"]
            self.assertEqual(
                self.client.post(
                    url + "/feedback", json={"slot_id": 1, "photo_id": photo_id, "save_training": False}
                ).status_code,
                200,
            )
            self.assertEqual(
                self.client.post(url + "/export", json={"selection": {"1": photo_id}}).status_code, 202
            )
            self.assertEqual(
                self.client.post(url + "/export", json={"selection": {"1": photo_id}}).status_code, 409
            )
            wait(self.client, url, {"exported"})
            self.assertEqual(
                self.client.post(url + "/suggest", json={"selection": {"1": photo_id}}).status_code, 200
            )
            self.assertEqual(
                self.client.post(url + "/photos", data={"photo": upload(PHOTOS[2])}).status_code, 200
            )
            with (
                self.client.get(url + "/download/pdf") as r,
                pymupdf.open(stream=r.data, filetype="pdf") as pdf,
            ):
                self.assertTrue(pdf.permissions & pymupdf.PDF_PERM_MODIFY)
            key = result.get_json()["id"]
            self.assertEqual(self.client.post("/api/training/from-job/" + key, json={}).status_code, 200)
            web.JOBS[key]["touched"] -= 86401
            web.expire_jobs()
            self.assertEqual(self.client.get(url).status_code, 404)
        r = self.client.post("/api/training/test", data={"photo": upload(PHOTOS[0])})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["top_predictions"])
        self.assertEqual(r.get_json()["decision_versions"], dict.fromkeys(decision.DECIDERS, version))
        engine.DECISION_FILE.write_bytes(b"bad")
        state = self.client.get("/api/training/state?brief=1").get_json()
        self.assertFalse(state["summary"]["training_complete"])
        self.assertGreater(state["summary"]["pending_samples"], 0)
        self.assertEqual(engine._EMBEDDER_CACHE, {})
        self.assertFalse({"torch", "transformers"} & sys.modules.keys())

    def test_unload_mistral_clears_cache(self):
        engine._EMBEDDER_CACHE["dummy"] = object()
        engine.unload_mistral()
        self.assertEqual(engine._EMBEDDER_CACHE, {})

    def test_isolated_training_subprocess_preserves_lightweight_host(self):
        with self.assertRaises(ValueError):
            train_adapter_subprocess(resolution=336, epochs=10, threads=2, source="test")
        self.assertEqual(engine._EMBEDDER_CACHE, {})
        self.assertFalse({"torch", "transformers"} & sys.modules.keys())


def upload_as_invalid_doc(photo):
    return io.BytesIO(photo.read_bytes()), "incorrect.docx"