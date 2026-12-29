![DocuForma · Informes fotográficos con IA local](docs/portada.png)

<p align="center"><a href="#demostración">Demostración</a> · <a href="#arquitectura">Arquitectura</a> · <a href="#instalación">Instalación</a> · <a href="#pruebas">Pruebas</a> · <a href="PRIVACIDAD.md">Privacidad</a></p>

# DocuForma

**De una carpeta de fotos a un informe editable.** DocuForma lee los títulos de una plantilla, propone una imagen para cada sección y deja la decisión final en manos de quien prepara el informe. La clasificación y el aprendizaje se ejecutan en el equipo, sin enviar los documentos a una API externa.

## Demostración

Una guía de paisajes necesita una fotografía de montaña, un lago, unas dunas y un bosque. La plantilla define esas cuatro categorías. Si el siguiente informe es un inventario, basta con cambiar los títulos.

[![Revisión de la imagen propuesta para la ficha Montaña](docs/revision.png)](docs/revision.png)

| 01 · Preparar el documento | 02 · Aprender de la revisión |
| :--- | :--- |
| [![Carga de una plantilla y cuatro imágenes](docs/inicio.png)](docs/inicio.png) | [![Biblioteca local con cuatro etiquetas de paisaje](docs/aprendizaje.png)](docs/aprendizaje.png) |
| Los marcadores como `{{Montaña}}` indican dónde insertar cada foto. | El usuario elige qué ejemplos conservar y cuándo entrenar. |

*Capturas de la aplicación con ilustraciones de demostración. Pulsa en una imagen para ampliarla.*

## Arquitectura

**Python 3.13 · Flask · PyTorch · llama.cpp · JavaScript · PyMuPDF · python-docx**

- **Importación.** [El conversor](web/conversion.py) identifica marcadores, encabezados e imágenes y genera una representación editable. Para convertir documentos no hace falta cargar los modelos.
- **Clasificación multimodal.** [Mistral](motor/procesar_mistral.py) compara texto e imagen en un espacio vectorial común. [Decider](motor/decision_visual.py) revisa las candidatas y puede dejar una ficha vacía si ninguna encaja.
- **Aprendizaje supervisado.** [El entrenamiento](motor/entrenar_mistral.py) ajusta un adaptador y dos clasificadores a partir de etiquetas propias. Los modelos base se mantienen intactos.
- **Ejecución local.** [El servidor](web/app.py) separa los trabajos por sesión. [Los procesos de inferencia](web/processes.py) se turnan para limitar el uso simultáneo de memoria. El acceso MCP por HTTP está desactivado de inicio.

**Decisión de diseño:** el programa propone y la persona confirma. Así se puede corregir una asignación antes de exportar y evitar que una sugerencia automática se convierta por sí sola en un ejemplo de entrenamiento.

## Instalación

Probado en Linux x86-64 con Python 3.13 (64 bits). Instala [uv](https://docs.astral.sh/uv/), LibreOffice (`soffice` en el PATH) y, para clasificación y aprendizaje, una versión reciente de [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) con `llama-server`, soporte multimodal y embeddings. Pon el ejecutable y sus bibliotecas en `bin/` o el PATH. Para escaneos instala Tesseract con los idiomas necesarios, preferentemente español e inglés.

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install --index-strategy unsafe-best-match -r requirements.txt
uv pip check
python descargar_modelos.py
python iniciar_web.py
```

La opción de uv selecciona versiones de PyPI y del índice oficial PyTorch CPU de `requirements.txt`; utiliza solo esos índices de confianza. En Windows PowerShell, sustituye la segunda línea por `.\.venv\Scripts\Activate.ps1`. Los lanzadores de Windows no están verificados en Windows nativo.

Entra en http://127.0.0.1:6767/ (puerto configurable con `DOCUFORMA_PORT`). En Linux, tras instalar, también puedes arrancar con `./iniciar_web.sh`. Usa una sola instancia por almacén. Para convertir sin clasificar puedes omitir el paso de descarga.

### Modelos

El instalador descarga aproximadamente 8 GB desde revisiones fijas de Hugging Face, sin enviar los documentos. Reutiliza archivos válidos y verifica el contenido antes de reemplazarlo. Si se corta una descarga, repite el comando. `python descargar_modelos.py --offline` comprueba la instalación sin red. Para instalar por separado, añade el nombre del motor:

- `mistral-multimodal-embed-1b`: [Mistral Multimodal Embed](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B), incluido su código de procesamiento local.
- `decider-2b`: [GGUF y proyector de visión](https://huggingface.co/mindchain/decider-2b-vision-GGUF).
- `decider-4b`: [GGUF](https://huggingface.co/Mapika/decider-4b-GGUF) y [proyector BF16](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF).

El entrenamiento utiliza los tres. Revisa las licencias y el código de los proveedores antes de usar los modelos. No añadas archivos de terceros no verificados a `modelos/`.

## Crear un informe

1. Elige un documento. Para controlar dónde se insertan las fotos, escribe en Word un marcador por párrafo o celda, por ejemplo `{{Vista del jardín}}`, `{{Flor}}` y `{{Fruto}}`. Puedes repetir títulos. El texto y los estilos fuera de los marcadores se conservan mejor en DOCX.
2. Sin marcadores, la aplicación busca imágenes, encabezados y, en último término, párrafos. En PDF se interpreta el texto, los marcadores y las imágenes y se reconstruye un Word editable. **No se garantiza una réplica del diseño del PDF**. Los escaneos, formas flotantes, tablas complejas y documentos protegidos pueden requerir una copia editable con marcadores explícitos.
3. Añade fotos o utiliza las incluidas en un documento compatible. Pulsa **Clasificar fotos** y revisa las sugerencias antes de generar el Word y el PDF. También puedes usar **Solo convertir documento**. Límites de clasificación: 500 huecos, 2.000 fotos, 256 MiB por documento y 1 GiB por solicitud.

## Aprendizaje local

En **Aprendizaje**, añade fotos con una etiqueta por grupo. Usa títulos consistentes con los del informe. También puedes autorizar el guardado de selecciones confirmadas al exportar. No es necesario guardar ejemplos para generar un informe. Corrige etiquetas contradictorias en la biblioteca: esas fotos se excluyen hasta resolver el conflicto.

Pulsa **Entrenar ahora** o configura una hora con el servidor en marcha. Se ajustan un adaptador y clasificadores sobre vectores visuales, no los pesos base. Puedes añadir clases y volver a entrenar. Una clase no permite distinguir alternativas; usa varias clases y fotos variadas y evalúa con imágenes nuevas. En Ajustes activa **Usar ejemplos guardados localmente** para aplicar lo aprendido al informe. La calidad depende de los ejemplos y la claridad de los títulos.

Lee [Privacidad y publicación](PRIVACIDAD.md) antes de usar datos sensibles o publicar cambios. MCP por HTTP está desactivado al inicio; para STDIO local usa `python iniciar_mcp.py`.

## Pruebas

```sh
uv pip install pytest
python -m pytest -q
DOCUFORMA_TEST_MODELS=1 python -m pytest -q
```

La segunda ejecución incluye entrenamiento e inferencia y necesita los modelos, llama-server y LibreOffice. Las pruebas generan sus propias imágenes y documentos.