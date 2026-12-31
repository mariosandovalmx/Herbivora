# Preparación de la próxima versión de Herbivora

La referencia es la etiqueta `v1.4.5` (commit `0c2c14b`). La próxima versión sigue en `Unreleased`. El texto en inglés para GitHub Releases está en el [changelog](../CHANGELOG.md#unreleased). Esta nota reúne las comprobaciones y los archivos que requieren atención al preparar la publicación.

## Cambios por área

| Área | Cambios | Referencia |
|---|---|---|
| Project | Lotes de una carpeta, reanudación por foto, tres conjuntos de ejemplo independientes, elección de escala del lote | [Guía](../USER_GUIDE.md), [registro de muestras](DEV-0003-sample-datasets.md) |
| Segmentation | Revisión MobileSAM desde Run segmentation, ventana maximizada, devolución al carrusel, zoom y borradores, trabajo con hoja y escala, reemplazo por foto, corrección manual del círculo en modo azul | [Guía de revisión](../USER_GUIDE.md#interactive-mobilesam-review), [registro técnico](SCIENTIFIC_DEVELOPMENT_LOG.md) |
| Máscaras | Corrección de selección de componentes Otsu + LAB y recuperación conservadora de tejido interior con BiRefNet + MobileSAM | [Pruebas de Otsu](../tests/test_segment_intact.py), [pruebas de tejido](../tests/test_enclosed_leaf_tissue.py) |
| Analysis y CSV | Necrosis separada cuando el checkpoint la admite, normalización de etiquetas Rust, herbivoría de borde y lámina, estado de calibración y áreas físicas según disponibilidad | [Clases](../damage_classes.py), [pruebas de calibración](../tests/test_mixed_calibration.py) |
| Rendimiento | Progreso durante Contour, refinamiento de contornos más rápido, ajustes en la carga de vistas previas y selección de CPU, CUDA o Metal | [Cambios de Contour](DEV-0001-run-contour.md), [mediciones](benchmarks/BENCH-0002-contour.md) |
| Interfaz | Escalado general del 25 % y menú Use sample images de 18 puntos | [Registro de desarrollo](SCIENTIFIC_DEVELOPMENT_LOG.md) |
| Distribución | Correcciones de instalación de PyTorch con CUDA, manifiesto de fotos compartido entre plataformas y conservación de resultados de muestra al actualizar en macOS | [Instalación](../INSTALL.md), [registro de muestras](DEV-0003-sample-datasets.md) |

## Evidencia y comprobaciones pendientes

- Las mediciones de Contour abarcan dos fotos. Las máscaras y las vistas superpuestas evaluadas coincidieron en las pruebas de CPU y CUDA. Consulta el alcance en la [validación de Contour](validation/VAL-0003-contour.md).
- En DEV-0003 se registraron 68 pruebas aprobadas y cinco opcionales omitidas entre dos entornos de Python. Windows compiló el instalador y se comprobaron los dos filtros de Git usados para el archivo Linux mediante una simulación. Las seis pruebas de muestras volvieron a pasar tras ajustar la fuente a 18 puntos.
- Antes de etiquetar, repite las pruebas con el contenido exacto de la versión, verifica la legibilidad del menú en instalaciones reales y comprueba los paquetes Windows, PyInstaller, macOS y Linux. La compilación previa de Windows no incluye la verificación de instalación.
- Comprueba Analysis con el checkpoint que acompañará a la versión. Para validar necrosis, utiliza una foto de referencia y compara tabla y CSV. El registro de entrenamiento describe preparación y controles, con alcance independiente del checkpoint que se publique. Consulta el [registro de reentrenamiento](../analysis_model_retraining/DECISIONS.md).

## Archivos para revisar antes de etiquetar

- Agrega las 23 fotos originales que enumera DEV-0003. La compilación Linux toma sus archivos de la etiqueta de Git. Incluye los módulos, pruebas y documentación nuevos que correspondan a la versión. Consulta las [rutas y los hashes exactos](DEV-0003-sample-datasets.md#exact-original-photos).
- Revisa con `git status --short` los archivos sin seguimiento antes de prepararlos. Mantén fuera `sample_runs/`, resultados generados junto a las muestras, artefactos locales de pruebas y nuevas fotos añadidas a la carpeta histórica `test_imgs/`. Revisa los registros seleccionados de `benchmark_runs/` por separado.
- Una vez verificada la versión, asigna el número y la fecha de publicación en el changelog y sincroniza `VERSION` con la etiqueta.


## Actualización del flujo de trabajo y de la interfaz

- **Inicio y carga.** Pantalla de inicio centrada, más grande y con mayor contraste. Muestra **Starting Herbivora…**. Los modelos se cargan bajo demanda y la interfaz indica cuál se está cargando.
- **Lotes.** **Review current batch** abre el progreso de las carpetas seleccionadas en Project. **Reopen last batch** recupera las carpetas y los ajustes del último lote y abre su panel. Ninguno inicia el procesamiento automáticamente.
- **Segmentación.** La revisión interactiva usa la carpeta de Project y ya no muestra Choose photos ni Use folder.
- **Analysis.** Panel más compacto, cuatro filas visibles, total en negrita y círculos con los colores de las imágenes analizadas. El porcentaje de herbivoría aparece en la tabla. El selector permite comparar la imagen analizada, Contour / ROI y la hoja segmentada sobre fondo blanco. La tabla conserva los resultados guardados de la foto seleccionada al cambiar de vista.
- **CSV.** El reporte para Excel agrupa las columnas por daño y sigue las unidades de Project. Las áreas sin calibración quedan en blanco y el archivo interno results.csv conserva su función de reanudación.
- **Corrección de inicio.** Se corrigió el error que impedía abrir la ventana principal al inicializar el selector de Analysis.

Los archivos, las pruebas y los límites de la verificación están en el [registro DEV-0006](DEV-0006-analysis-and-workflow.md). El [changelog en inglés](../CHANGELOG.md#unreleased) contiene las entradas de publicación.
