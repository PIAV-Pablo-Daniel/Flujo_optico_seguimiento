# Flujo óptico y seguimiento de la mano

Trabajo final de **Procesamiento de Imágenes, Audio y Vídeo** (Grado en Ciencia e Ingeniería de Datos, ULPGC).

Comparamos métodos clásicos de flujo óptico con uno basado en aprendizaje profundo y los aplicamos al seguimiento de una muñeca en vídeo:

| Parte | Contenido |
|---|---|
| Flujo óptico | Lucas–Kanade *sparse* (implementación propia, piramidal e iterativo), Farnebäck (OpenCV) y RAFT-small (torchvision) |
| Evaluación | EPE (*End-Point Error*) de Farnebäck y RAFT-small sobre FlyingChairs con su *ground truth* |
| Seguimiento | Muñeca izquierda en `people2`: YOLO + LK, YOLO en cada fotograma (referencia) y YOLO + RAFT |
| Póster | Póster A1 horizontal (`Pablo_Martinez_Daniel_Rodriguez.pdf`) con la misma estética que el de verificación de firmas |

## Resultados principales

**Flujo óptico (FlyingChairs, media de 5 parejas)**

| Método | EPE (px) |
|---|---|
| Farnebäck | 2.39 |
| RAFT-small | **0.94** |

**Seguimiento (people2, desviación respecto a YOLO en cada fotograma)**

| Estrategia | Desv. media (px) | ms/fotograma |
|---|---|---|
| YOLO + Lucas–Kanade | **5.0** | **7** |
| YOLO + RAFT | 196.5 | 550 |
| YOLO en todos los fotogramas | referencia | 1409 |

RAFT gana en FlyingChairs pero falla en `people2`. Trabaja a 1/8 de resolución, y una persona pequeña y clara sobre un suelo blanco se confunde con el fondo, así que el movimiento sale infravalorado.

## Estructura

```
Pablo_Martinez_Daniel_Rodriguez.ipynb   notebook principal (explicado y ejecutado)
Pablo_Martinez_Daniel_Rodriguez.pdf     póster científico A1
poster/poster.html                      maquetación del póster (HTML + CSS)
poster/figuras.py                       figuras del póster, calculadas con el código del notebook
poster/construir.py                     imprime el póster a PDF con Chrome
figuras/                                figuras y CSV de métricas generados por el notebook
requirements.txt                 dependencias
```

## Cómo reproducirlo

1. Crear el entorno (probado con Python 3.12):
   ```bash
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Descargar los datos del Campus Virtual de la asignatura (no se incluyen en el repositorio):
   ```
   data/people2.mp4                       (carpeta "Videos")
   data/FlyingChairs/0000{1..5}_img1.ppm  (carpeta "Ejemplos de la base de datos Flying Chairs")
   data/FlyingChairs/0000{1..5}_img2.ppm
   data/FlyingChairs/0000{1..5}_flow.flo
   ```
3. Ejecutar el notebook y generar el póster (desde la carpeta del repositorio):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace Pablo_Martinez_Daniel_Rodriguez.ipynb
   python poster/figuras.py
   python poster/construir.py   # necesita Google Chrome
   ```
   La primera ejecución descarga los pesos de `yolov8x-pose-p6` y RAFT-small y guarda los resultados de YOLO y RAFT en `cache/`. Las ejecuciones siguientes tardan 1–2 minutos.

## Referencias

Lucas & Kanade (1981) · Bouguet (2000) · Shi & Tomasi (1994) · Farnebäck (2003) · Teed & Deng, *RAFT* (ECCV 2020) · Dosovitskiy et al., *FlowNet* (ICCV 2015) · Baker et al. (IJCV 2011) · Wang et al., *SEA-RAFT* (ECCV 2024) · Ultralytics YOLO · OpenCV · torchvision. La lista completa está al final del notebook.
