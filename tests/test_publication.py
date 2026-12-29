"""Comprueba la selección de ficheros sin añadir nada al índice real."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PublicationTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("git"), "Requiere Git")
    def test_private_paths_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "-q"], cwd=tmp, check=True)
            shutil.copy(ROOT / ".gitignore", tmp)
            private = ["datos/entrenamiento/dataset.json", "modelos/config.json", "weights/model.pt",
                       "plantillas/origen.docx", "web/static/assets/imagen.webp", "web/clave.env",
                       "web/static/privado.pdf", "datos/foto.jpg", "resultados/prueba.py", ".env"]
            paths = [*private, "web/app.py", "descargar_modelos.py", "motor/procesar_mistral.py"]
            result = subprocess.run(["git", "check-ignore", *paths], cwd=tmp, text=True,
                                    capture_output=True, check=True)
            self.assertEqual(result.stdout.splitlines(), private)
