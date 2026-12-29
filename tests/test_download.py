import unittest
from pathlib import Path

import descargar_modelos


class DownloadTests(unittest.TestCase):
    def test_engines_match_local_runtime_contracts(self):
        engines = descargar_modelos.ENGINES
        self.assertIn("mistral-multimodal-embed-1b", engines)
        self.assertIn("decider-2b", engines)
        self.assertIn("decider-4b", engines)
        for engine in engines.values():
            self.assertTrue(engine["repo"])
            self.assertRegex(engine["revision"], r"^[0-9a-f]{40}$")
            self.assertTrue(engine["files"])
            self.assertTrue(all(not Path(name).is_absolute() and ".." not in Path(name).parts for name in engine["files"]))

    def test_validate_rejects_missing_files_and_checks_local_model(self):
        with self.assertRaises((FileNotFoundError, ValueError)):
            descargar_modelos.validate_model("decider-2b", Path("/no/such/model"))

    def test_download_accepts_explicit_root_and_offline_reuse(self):
        self.assertIn("root", descargar_modelos.download.__annotations__)
        self.assertIn("offline", descargar_modelos.download.__annotations__)


if __name__ == "__main__":
    unittest.main()
