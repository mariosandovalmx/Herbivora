# Plan de implementación para la IA ejecutora

La implementación ya está en `analysis_retrain/`. La tarea de la IA ejecutora es completar las rutas y la metadata, correr los comandos en orden y detenerse ante el primer código de salida distinto de cero. No debe reescribir el criterio de partición, la pérdida ni la selección del checkpoint para mejorar un resultado.

## Fase 0 — comprobar librerías

`preflight` verifica las firmas instaladas de Segmentation Models PyTorch 0.5.0, PyTorch 2.6, torchvision, SciPy, scikit-learn y Pillow. Si falta un parámetro usado por el código, la fase se detiene. No se inventa un argumento alternativo.

## Fase 1 — inventario

Editar `configs/config.yaml` y sustituir cada `PENDING` por un directorio existente. Las fuentes previstas son Flavia, el conjunto real con frass, JP, CornellBG, ClemenceMaiz y el benchmark de Mimosa. Omitir una fuente exige su nombre en `omitted_sources` y una nota de al menos 20 caracteres. Omitir Flavia o Mimosa no produce un entrenamiento citable, porque los conteos esperados seguirán sin cumplirse.

`inventory` escribe tres archivos:

- `audit/discovered_images.csv`: todas las imágenes, ignorando cualquier carpeta llamada `output`.
- `audit/metadata_template.csv`: filas con identificadores y rutas; especie, planta, sesión, grupo y autorización quedan `PENDING`.
- `audit/needs_review.csv`: imágenes anotables sin un único JSON.

## Fase 2 — metadata

Copiar la plantilla a `audit/metadata.csv`. Completar cada celda `PENDING` o aportar `audit/metadata_map.csv` con las columnas `image_id,species,plant_id,session_id,group_id,use_authorized,notes` y aplicar el mapa. El mapa no puede reemplazar un valor ya escrito por otro distinto.

Para una hoja suelta de Flavia, el usuario puede decidir explícitamente que `group_id`, `plant_id` y `session_id` sean iguales a `leaf_id`. Esa decisión se escribe en la metadata; el descubrimiento no la aplica solo. En las fotografías reales, `group_id` debe representar la sesión o la planta que no puede separarse. Todas las hojas de `DSC_0001`, por ejemplo, comparten sesión y grupo.

`validate-metadata` rechaza pendientes, rutas ausentes, una planta o sesión en dos grupos, un grupo con dos especies y un conteo de Flavia distinto de 1,823. También exige 30 imágenes externas. Cambiar uno de esos conteos requiere `allow_unexpected_count: true` y una nota de decisión; no se eliminan imágenes en silencio. Las imágenes descubiertas que no entren en metadata deben estar en `audit/exclusions.csv` con `image_path,reason` y una razón de al menos 5 caracteres.

## Fase 3 — máscaras humanas

`audit-annotations` rasteriza polígonos de AnyLabeling. El orden es tejido no dañado, daño y frass; la clase posterior sobrescribe a la anterior. Una etiqueta desconocida, un tipo de forma distinto de `polygon`, una dimensión discrepante o la ausencia de tejido no dañado rechazan la imagen. Las fallas quedan en `annotation_failures.csv` y ningún split se crea.

## Fase 4 — partición

`make-splits` separa primero las 1,823 hojas de Flavia, cada hoja como un grupo, con semilla 42. Después separa los grupos reales con semilla 43. Los tres primeros grupos reales con frass, después de una permutación reproducible, entran uno en entrenamiento, uno en validación y uno en prueba. El resto se asigna completo al déficit más grande respecto de 70/15/15. El archivo `locks/split_manifest_sha256.txt` queda fijado.

## Fase 5 — variantes sintéticas

`generate-synthetic` solo corre si el hash del manifiesto no cambió. Crea tres variantes por hoja, dentro de la carpeta de su partición. Los agujeros se pintan con el color del fondo y el frass sintético se pinta y se etiqueta como `frass_origin = synthetic`. Un fallo de una hoja se reporta y bloquea el entrenamiento; la hoja no se mueve a otra partición.

## Fase 6 — auditoría de fuga

`audit-leakage` calcula SHA-256 y un dHash con las ocho orientaciones de rotación y reflejo. Falla si una hoja, un grupo o un hash exacto cruza particiones, si una variante no conserva la partición de su hoja, si un par de hojas distintas en particiones distintas tiene distancia de Hamming mínima menor o igual a 4, o si un nombre normalizado del benchmark externo coincide con otro conjunto. El entrenamiento exige `locks/leakage_audit.json` con estado `PASS`.

Una colisión visual de hojas distintas solo puede documentarse en `audit/near_duplicate_review.csv`, con `left_id,right_id,type,reason`, razón de al menos 20 caracteres y `accept_reviewed_near_duplicates: true`. Un duplicado exacto o una coincidencia con Mimosa no se pueden aprobar.

## Fase 7 — entrenamiento

`train --stage pretrain` usa solo las variantes sintéticas de entrenamiento y validación. `train --stage finetune` inicia desde `checkpoints/pretrain/best.pth` y usa solo las máscaras humanas de entrenamiento y validación. Ambos usan 1024 × 1024, normalización de ImageNet, entropía cruzada con pesos 0.5, 4.0, 2.0 y 1.0, AdamW con tasa 1 × 10⁻⁴ y coseno. El aumento es un reflejo horizontal con probabilidad 0.5 y una rotación de 0, 90, 180 o 270 grados.

Si CUDA no está disponible, el comando se detiene. La alternativa es cambiar `device` a `cpu`; no hay cambio automático. Si falta memoria, se reduce `batch_size` o se aumenta `grad_accumulation`, sin cambiar 1024. El mejor estado se conserva solo cuando mejora la media de IoU de daño y frass, con el IoU de daño como desempate. La paciencia es 10 épocas. Cada época queda en `history/*.jsonl`.

## Fase 8 — evaluación y reporte

`evaluate` abre el candado de la prueba, calcula métricas en la cuadrícula nativa y en la cuadrícula de 1024, y no guarda pesos. La métrica biológica principal es la cuadrícula nativa; la cuadrícula de 1024 documenta el punto de operación del modelo. Se reportan IoU, Dice, precisión, recall, especificidad, F de borde, HD95, matriz de confusión, precisión media, error absoluto, RMSE, mediana, sesgo, CCC de Lin y Bland–Altman. `write-methods` solo escribe el párrafo si el estado es `COMPLETE`.

## Qué no se hace

No se reutiliza el modelo publicado como inicialización del ajuste fino, no se elige el checkpoint con el conjunto de prueba y no se escribe en el manuscrito un número que no esté en `metrics.json`.
