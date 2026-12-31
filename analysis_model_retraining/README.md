# Six-class Analysis retraining

This package prepares an `analysis-v6` U-Net. The published four-class model remains the default until a completed checkpoint is deliberately selected. Read `ANNOTATION_PROTOCOL.md` and `RUN_COMMANDS.md` before running a command.

# Reentrenamiento del modelo Analysis

Este paquete prepara, entrena y evalúa un U-Net con encoder ResNet-34 y cuatro clases: fondo (0), daño (1), frass (2) y tejido no dañado (3). Sustituye el entrenamiento anterior, cuya partición se hizo por muestra aumentada y permitió que la misma hoja apareciera en entrenamiento y validación.

El código no rellena tamaños de muestra, especies ni métricas. Un comando termina con código 2 cuando falta una condición obligatoria. Las métricas del manuscrito solo pueden copiarse desde `evaluation/metrics.json` después de que su estado sea `COMPLETE`.

## Reglas que el entrenamiento no puede saltarse

- La hoja de Flavia se asigna a entrenamiento, validación o prueba antes de generar sus tres variantes.
- Las fotografías reales se asignan por `group_id`. Una planta o una sesión no puede aparecer en dos grupos.
- El aumento geométrico ocurre dentro del cargador y solo en entrenamiento.
- Validación y prueba no se rotan ni se reflejan.
- Hacen falta grupos humanos con frass en las tres particiones reales. El frass sintético no cuenta como anotación humana.
- La selección del checkpoint usa solo la validación. La prueba y *M. pudica* permanecen cerradas hasta `evaluate`.
- IoU y Dice se calculan por imagen. Una clase ausente en la imagen y en la predicción produce un valor indefinido, no 1.
- El porcentaje de daño es `100 × píxeles de daño / (daño + frass + tejido no dañado)`. El frass no entra en el numerador.
- El intervalo de confianza es un bootstrap por planta o sesión, con 2,000 réplicas y percentiles 2.5 y 97.5.

## Entradas que no deben usarse

No uses particiones antiguas, copias aumentadas previas, pseudoetiquetas ni `Anylabeling- labeled_leaves&software/train/output`. Esas carpetas conservan la mezcla de hojas entre particiones.

## Orden

El orden de ejecución está en [RUN_COMMANDS.md](RUN_COMMANDS.md). El prompt para una IA que deba ejecutar o revisar el flujo, sin rediseñarlo, está en [MASTER_PROMPT.md](MASTER_PROMPT.md).
