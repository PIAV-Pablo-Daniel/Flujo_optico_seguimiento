# Flujo óptico y seguimiento de la mano

Trabajo final de **Procesamiento de Imágenes, Audio y Vídeo** (Grado en Ciencia e Ingeniería de Datos, ULPGC).

Comparamos métodos clásicos de flujo óptico con uno basado en aprendizaje profundo y los aplicamos al seguimiento de una muñeca en vídeo:

| Parte | Contenido |
|---|---|
| Flujo óptico | Lucas–Kanade *sparse* (implementación propia, piramidal e iterativo), Farnebäck (OpenCV) y RAFT-small (torchvision) |
| Evaluación | EPE, Fl-all y % de píxeles con error < 1 px y < 3 px sobre FlyingChairs con su *ground truth* |
| Seguimiento | Muñeca izquierda en `people2`: YOLO + LK, YOLO en cada fotograma (referencia), YOLO + RAFT y, como extra, RAFT sobre ROI ampliada ×2 |
| Póster | Póster A1 (`poster_A1.pdf`) generado a partir de las figuras del notebook |

## Resultados principales

**Flujo óptico (FlyingChairs, media de 5 parejas)**

| Método | EPE (px) | Fl-all (%) |
|---|---|---|
| Farnebäck (curso) | 2.39 | 14.7 |
| Farnebäck (ajustado) | 2.35 | 14.4 |
| RAFT-small | **0.94** | **6.0** |

**Seguimiento (people2, desviación respecto a YOLO en cada fotograma)**

| Estrategia | Desv. media (px) | ms/fotograma |
|---|---|---|
| YOLO + Lucas–Kanade | **5.0** | **9** |
| YOLO + RAFT | 196.5 | 550 |
| YOLO + RAFT en ROI ×2 (extra) | 19.5 | 64 |
| YOLO en todos los fotogramas | referencia | 1409 |

RAFT gana en FlyingChairs pero falla en `people2`. Trabaja a 1/8 de resolución, y una persona pequeña y clara sobre un suelo blanco se confunde con el fondo, así que el movimiento sale infravalorado. Al ampliar una ROI alrededor del punto, RAFT vuelve a funcionar.

## Estructura

```
Flujo_optico_seguimiento.ipynb   notebook principal (explicado y ejecutado)
poster.py                        genera poster_A1.pdf a partir de figuras/
poster_A1.pdf                    póster científico A1
figuras/                         figuras y CSV de métricas generados por el notebook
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
3. Ejecutar el notebook y generar el póster:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace Flujo_optico_seguimiento.ipynb
   python poster.py
   ```
   La primera ejecución descarga los pesos de `yolov8x-pose-p6` y RAFT-small y guarda los resultados de YOLO y RAFT en `cache/`. Las ejecuciones siguientes tardan 1–2 minutos.

## Referencias

Lucas & Kanade (1981) · Bouguet (2000) · Shi & Tomasi (1994) · Farnebäck (2003) · Teed & Deng, *RAFT* (ECCV 2020) · Dosovitskiy et al., *FlowNet* (ICCV 2015) · Baker et al. (IJCV 2011) · Wang et al., *SEA-RAFT* (ECCV 2024) · Kalal et al., *Forward–Backward Error* (ICPR 2010) · Ultralytics YOLO · OpenCV · torchvision. La lista completa está al final del notebook.
