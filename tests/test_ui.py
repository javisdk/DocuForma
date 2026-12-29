from pathlib import Path
import unittest

ROOT = Path(__file__).parents[1] / "web" / "static"


def test_template_is_required_and_no_default_is_offered():
    html = (ROOT / "index.html").read_text()
    js = (ROOT / "app.js").read_text()
    assert 'id="document"' in html and "required" in html.split('id="document"', 1)[1].split(">", 1)[0]
    assert "Plantilla A3" not in html + js
    assert 'id="start"' in html


def test_training_retention_is_opt_in():
    html = (ROOT / "index.html").read_text()
    js = (ROOT / "app.js").read_text()
    assert 'id="save-default" type="checkbox"' in html
    assert 'id="save-job-training" type="checkbox"' in html
    assert "saveJobTraining = true" not in js
    assert 'if (!append) catalogItems = data.catalog || [];' in js
    assert 'checked>' not in html[html.index('id="save-default"') - 32:html.index('id="save-default"') + 100]


def test_sector_examples_and_project_photos_are_removed():
    html = (ROOT / "index.html").read_text()
    assets = ROOT / "assets"
    assert "Carrier Box" not in html
    assert "Rack abierto" not in html
    assert "Usar fotos del proyecto" not in html
    assert not any(assets.glob("*.webp"))


def test_frontend_explains_local_first_and_cloud_opt_in():
    html = (ROOT / "index.html").read_text().lower()
    assert "local" in html or "este equipo" in html
    assert "nube" in html and "opt" in html


class UiContractTests(unittest.TestCase):
    def test_template_required(self):
        test_template_is_required_and_no_default_is_offered()

    def test_retention_opt_in(self):
        test_training_retention_is_opt_in()

    def test_no_sector_assets_or_project_photos(self):
        test_sector_examples_and_project_photos_are_removed()

    def test_local_first_cloud_opt_in(self):
        test_frontend_explains_local_first_and_cloud_opt_in()


if __name__ == "__main__":
    unittest.main()
