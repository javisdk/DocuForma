# Privacidad y publicación

DocuForma se ejecuta en el equipo del usuario. La aplicación web escucha en `127.0.0.1`, no incluye un proveedor de IA en la nube y no necesita una cuenta para abrir la interfaz. La instalación de paquetes y la descarga de pesos sí usan Internet: el proveedor recibe metadatos de red como la IP y los archivos solicitados. No hace falta enviar fotos, documentos ni ejemplos para descargar los modelos.

## Qué se conserva

- Las copias de trabajo, miniaturas y exportaciones son temporales. Descarga los resultados antes de cerrar. Los trabajos finalizados o en revisión caducan tras 24 horas de inactividad con el servidor en marcha. Un cierre forzado puede dejar archivos temporales.
- Añadir ejemplos o autorizar el aprendizaje guarda fotos, nombres, etiquetas y datos de revisión en `datos/entrenamiento/` (configurable con `DOCUFORMA_TRAIN_DIR`). Los archivos y modelos no están cifrados por la aplicación. La biblioteca es común a quienes accedan al mismo servidor. Usa una cuenta privada y almacenamiento cifrado si lo necesitas.
- Eliminar un ejemplo no borra lo aprendido por versiones anteriores. Para retirar todo el aprendizaje, detén la aplicación, revisa si necesitas copia y retira el almacén completo, incluidas versiones y registros. Los vectores en caché también pueden ser sensibles: revisa y elimina las cachés de `modelos/` sin confundirlas con los pesos descargados.
- No expongas el puerto a la red. MCP HTTP empieza pausado; al habilitarlo, un cliente local puede leer datos y modificar la biblioteca. STDIO se ejecuta con tus permisos. Conecta solo clientes de confianza: pueden reenviar lo que lean. No compartas el directorio con otros usuarios.
- Word y PDF pueden conservar metadatos, texto e imágenes del documento original. La protección de edición del PDF no oculta su contenido. Revisa cada resultado antes de enviarlo.

## Antes de publicar código

Usa un repositorio nuevo, sin el historial de proyectos privados. `.gitignore` solo admite las rutas de código y recursos previstas. No protege archivos ya rastreados ni el contenido de un script. No uses `git add -f`, no subas la carpeta entera y no publiques capturas o registros reales.

```sh
git status --short --untracked-files=all
git ls-files
git diff --cached --check
git diff --cached
```

Comprueba también los nombres y correos de autor configurados en Git. No redistribuyas modelos o bibliotecas sin revisar sus licencias. Esta distribución no incluye pesos, datos de entrenamiento ni documentos de ejemplo privados.
