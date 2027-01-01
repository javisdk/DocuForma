# DocuForma

**Turn a folder of photos into an editable report.** DocuForma reads the headings in a document you provide, suggests an image for each section, and leaves the final decision to the person preparing the report. Classification and learning run locally on your computer; documents are not sent to an external API.

[![Demo](docs/button-demo.svg)](#demo) [![Install](docs/button-install.svg)](#installation) [![Architecture](docs/button-architecture.svg)](#architecture) [![Tests](docs/button-tests.svg)](#tests) [![Privacy](docs/button-privacy.svg)](PRIVACY.md)

## Demo

Upload your own DOCX or PDF and your own photos. DocuForma adapts to the headings and content of that document; it does not ship with a default template. The two example photos below are synthetic AI-generated illustrations, not customer work. They show plausible installation-inspection subjects; use your own files for actual reports.

| Synthetic network-rack example | Synthetic electrical-closet example |
| :---: | :---: |
| ![Synthetic AI-generated demonstration photo of an organized network rack with patch panels, switches, and cabling; not a customer site](docs/demo-network-rack.png) | ![Synthetic AI-generated demonstration photo of an electrical power closet with distribution panels and conduit; not a customer site](docs/demo-power-closet.png) |
| Example subject for a user-defined **network equipment** section. | Example subject for a user-defined **electrical installation** section. |

### Workflow overview

The graphic below is a static documentation diagram, not a screenshot of the running app. It shows the real user-directed workflow: bring your own document and photos, review and correct suggestions, then export; optional local learning uses examples you choose to save. DocuForma does not bundle a report template or seed a learning library.

[![Static workflow diagram showing user file selection, human review of photo suggestions, and editable report export with optional user-directed local learning](docs/demo-workflow.svg)](docs/demo-workflow.svg)

## Architecture

**Python 3.13 · Flask · PyTorch · llama.cpp · JavaScript · PyMuPDF · python-docx**

- **Import.** [The converter](web/conversion.py) identifies markers, headings, and images and creates an editable representation. Models are not required to convert documents.
- **Multimodal classification.** [Mistral](motor/procesar_mistral.py) compares text and images in a shared vector space. [Decider](motor/decision_visual.py) reviews candidate matches and can leave a section empty when nothing fits.
- **Supervised learning.** [Training](motor/entrenar_mistral.py) fits an adapter and two classifiers using your own labels. Base models remain unchanged.
- **Local execution.** [The server](web/app.py) separates jobs by session. [Inference processes](web/processes.py) take turns to limit concurrent memory use. MCP over HTTP is disabled by default.

**Design principle:** the software suggests; a person confirms. You can correct an assignment before export, and an automatic suggestion does not become a training example on its own.

## Installation

Tested on Linux x86-64 with 64-bit Python 3.13. Install [uv](https://docs.astral.sh/uv/), LibreOffice (`soffice` on `PATH`), and, for classification and learning, a recent [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) build with `llama-server`, multimodal, and embeddings support. Put its executable and libraries in `bin/` or on `PATH`. For scanned documents, install Tesseract with the required languages, preferably English and Spanish.

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install --index-strategy unsafe-best-match -r requirements.txt
uv pip check
python descargar_modelos.py
python iniciar_web.py
```

The uv option resolves packages from PyPI and the official PyTorch CPU index declared in `requirements.txt`; use only those trusted indexes. In Windows PowerShell, replace the activation line with `.\\.venv\\Scripts\\Activate.ps1`. The Windows launchers have not been verified on native Windows.

Open http://127.0.0.1:6767/ (configure the port with `DOCUFORMA_PORT`). On Linux, after installation, you can also start the app with `./iniciar_web.sh`. Use one instance per data store. To convert without classification, you can skip the model download step.

### Models

The installer downloads approximately 8 GB from pinned Hugging Face revisions; documents are not uploaded. It reuses valid files and verifies content before replacing them. If a download is interrupted, run the command again. `python descargar_modelos.py --offline` checks the installation without network access. To install engines separately, add the engine name:

- `mistral-multimodal-embed-1b`: [Mistral Multimodal Embed](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B), including its local processing code.
- `decider-2b`: [GGUF and vision projector](https://huggingface.co/mindchain/decider-2b-vision-GGUF).
- `decider-4b`: [GGUF](https://huggingface.co/Mapika/decider-4b-GGUF) and [BF16 projector](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF).

Training uses all three. Review provider licenses and code before using the models. Do not add unverified third-party files to `modelos/`.

## Create a report

1. Choose your own document. To control photo placement, add one marker per paragraph or table cell in Word, for example `{{Garden view}}`, `{{Flower}}`, and `{{Fruit}}`. Titles may be repeated. Text and styles outside markers are best preserved in DOCX.
2. Without markers, the app looks for images, headings, and, as a last resort, paragraphs. For PDF, it reads text, markers, and images and reconstructs an editable Word document. **A replica of the PDF layout is not guaranteed.** Scans, floating shapes, complex tables, and protected documents may require an editable copy with explicit markers.
3. Add your photos or use photos already present in a compatible document. Select **Classify photos**, then review suggestions before generating Word and PDF output. You can also select **Convert document only**. Classification limits: 500 slots, 2,000 photos, 256 MiB per document, and 1 GiB per request.

## Local learning

In **Learning**, add photos with one label per group. Use titles consistent with your report. You can also authorize saving confirmed selections when exporting. Saving examples is not required to generate a report. Resolve contradictory labels in the library; conflicting photos are excluded until the conflict is fixed.

Select **Train now** or set a training time while the server is running. Training fits an adapter and classifiers on visual vectors, not the base weights. You can add classes and retrain. One class cannot distinguish alternatives; use multiple classes and varied photos, then evaluate with new images. In Settings, enable **Use locally saved examples** to apply learning to a report. Results depend on the examples and how clearly the headings describe the categories.

Read [Privacy and publication](PRIVACY.md) before using sensitive data or publishing changes. MCP over HTTP starts disabled; for local STDIO, run `python iniciar_mcp.py`.

## Tests

```sh
uv pip install pytest
python -m pytest -q
DOCUFORMA_TEST_MODELS=1 python -m pytest -q
```

The second run includes training and inference and requires the models, llama-server, and LibreOffice. Tests generate their own images and documents.
