# Decisiones fijadas antes de escribir el código

1. La metadata de todos los conjuntos se audita antes del entrenamiento. Si falta especie, planta, sesión, grupo o autorización, el comando se detiene. No se infieren esos campos a partir del nombre del archivo.
2. El checkpoint se selecciona por la media del IoU de daño y del IoU de frass en validación. El IoU de daño solo desempata. El texto de Métodos debe decir exactamente esto.
3. Las variantes sintéticas se crean después de asignar cada hoja a una sola partición. La carpeta antigua `train/output` no es una entrada válida.
4. El benchmark de *M. pudica* permanece en `locked_external`. Abrir su evaluación bloquea cualquier entrenamiento posterior del mismo `run_id`.
5. Este paquete todavía no ha entrenado un modelo ni ha calculado métricas. Todo valor ausente permanece `PENDING`.
