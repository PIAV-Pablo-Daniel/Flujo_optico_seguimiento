"""
Genera el póster científico A1 (594 x 841 mm, vertical) a partir de las figuras y CSV de `figuras/`.
Ejecutar después del notebook:  python poster.py  ->  poster_A1.pdf (+ poster_A1.png de vista previa)

Los textos están en el diccionario TXT: editadlos para que reflejen vuestras conclusiones.
"""
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

BASE = Path(__file__).parent
FIG = BASE / "figuras"

AUTORES = "Nombre Apellido · Nombre Apellido"
TITULO = "Flujo óptico clásico vs. aprendizaje profundo\npara el seguimiento de la mano"
SUB = "Procesamiento de Imágenes, Audio y Vídeo · Grado en Ciencia e Ingeniería de Datos · ULPGC · 2026-27"

AZUL, GRIS, FONDO = "#12355b", "#4a4a4a", "#f4f6f9"
COL = {"LK": "#1f77b4", "Farnebäck": "#ff7f0e", "RAFT": "#2ca02c", "YOLO": "#d62728"}

dense = pd.read_csv(FIG / "metricas_flujo_denso.csv")
sparse = pd.read_csv(FIG / "metricas_flujo_sparse.csv")
track = pd.read_csv(FIG / "metricas_seguimiento.csv").set_index("estrategia")
d = dense.groupby("método", sort=False).mean(numeric_only=True)
s = sparse.groupby("método", sort=False).mean(numeric_only=True)

TXT = {
    "hipotesis": [
        "H1 · RAFT-small tendrá un EPE claramente menor que Farnebäck, sobre todo en desplazamientos grandes, "
        "a costa de mayor coste computacional.",
        "H2 · YOLO en cada fotograma no acumula error pero dará la trayectoria más ruidosa y la perderá "
        "cuando la muñeca no sea visible.",
        "H3 · Las estrategias basadas en flujo (YOLO+LK, YOLO+RAFT) darán trayectorias suaves pero con deriva; "
        "LK derivará antes que RAFT.",
    ],
    "conclusiones": [
        f"H1 ✔ · En FlyingChairs RAFT-small reduce el EPE de Farnebäck de {d.loc['Farnebäck (ajustado)', 'EPE']:.2f} a "
        f"{d.loc['RAFT-small', 'EPE']:.2f} px; el error de Farnebäck crece con el desplazamiento. "
        "Ajustar Farnebäck apenas ayuda: el límite es su modelo local. (Sesgo: RAFT se entrenó en FlyingChairs.)",
        f"Nuestro LK coincide con el de OpenCV (Δ mediana 0,07 px): error mediano {s.loc['LK propio', 'EPE mediana']:.2f} px, "
        "pero outliers en oclusiones y desplazamientos grandes.",
        f"H2 ✔ · YOLO en cada fotograma no deriva, pero es el más ruidoso y el más caro "
        f"({track.loc['YOLO (todos los fotogramas)', 'ms/fotograma']:.0f} ms/f).",
        f"H3 ✘ · YOLO+LK es la mejor estrategia ({track.loc['YOLO + Lucas–Kanade', 'desv. media (px)']:.0f} px de desviación media, "
        f"{track.loc['YOLO + Lucas–Kanade', 'ms/fotograma']:.0f} ms/f). YOLO+RAFT falla en people2: a 1/8 de resolución la "
        "persona pequeña y clara se funde con el suelo y el flujo se infravalora; con una ROI ampliada ×2 se recupera "
        f"({track.loc['YOLO + RAFT en ROI ×2 (extra)', 'desv. media (px)']:.0f} px).",
        "El mejor método en un benchmark no es el mejor en cualquier dominio. Propuesta: LK + re-detección con YOLO "
        "cuando el error forward–backward supere un umbral.",
    ],
    "metodo_flujo": "Flujo óptico · LK propio (piramidal, iterativo, Shi–Tomasi) · Farnebäck (OpenCV, parámetros ajustados por barrido) · "
                    "RAFT-small (torchvision) → EPE y Fl-all con el GT de FlyingChairs (5 parejas).",
    "metodo_track": "Seguimiento (people2, 341 f, 1280×720) · muñeca izquierda (COCO 9) de YOLOv8x-pose-p6 "
                    "(imgsz 1280) en t=0 · A: YOLO+LK propio (con error forward–backward) · B: YOLO en cada fotograma "
                    "(ByteTrack, referencia) · C: YOLO+RAFT  p(t+1) = p(t) + f(p(t)) con interpolación bilineal · "
                    "Extra: RAFT sobre ROI 128 px ampliada ×2.",
    "metrica": "EPE = ‖f_est − f_gt‖₂ medio por píxel (Baker et al., IJCV 2011; usado en RAFT y SEA-RAFT, ECCV 2024).",
    "refs": "Lucas & Kanade 1981 · Bouguet 2000 · Shi & Tomasi 1994 · Farnebäck 2003 · Teed & Deng, RAFT, ECCV 2020 · "
            "Dosovitskiy et al., FlowNet, ICCV 2015 · Wang et al., SEA-RAFT, ECCV 2024 · Kalal et al., FB error, ICPR 2010 · "
            "Ultralytics YOLO · OpenCV · torchvision.",
}

W, H = 23.39, 33.11  # pulgadas (A1)
fig = plt.figure(figsize=(W, H), facecolor="white")


BAR = 0.016  # alto de la barra de título (fracción de la figura)
LINE = 0.0113  # alto de una línea de texto de 20 pt (fracción de la figura)


def box(x, y, w, h, title, color=AZUL):
    ax = fig.add_axes([x, y, w, h])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0", fc=FONDO, ec=color, lw=2.5,
                                transform=ax.transAxes))
    b = BAR / h
    ax.add_patch(plt.Rectangle((0, 1 - b), 1, b, fc=color, ec=color, transform=ax.transAxes))
    ax.text(0.012, 1 - b / 2, title, color="white", fontsize=30, weight="bold", va="center", transform=ax.transAxes)
    ax._h = h
    return ax


def img(path, x, y, w, h, title=None):
    ax = fig.add_axes([x, y, w, h])
    ax.imshow(mpimg.imread(path)); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=19, color=GRIS, weight="bold", pad=6)
    return ax


def bullets(ax, items, size=20, x=0.02, wrap=95, gap=0.6):
    import textwrap
    line = LINE * size / 20 / ax._h          # alto de línea en fracción del eje
    y = 1 - BAR / ax._h - line * 1.2
    for it in items:
        lines = textwrap.wrap(it, wrap)
        ax.text(x, y, "• " + "\n   ".join(lines), fontsize=size, va="top", color="#222", transform=ax.transAxes,
                linespacing=1.35)
        y -= line * (len(lines) + gap)
    return y


def table(ax_pos, df, fmt, title, colw=None):
    ax = fig.add_axes(ax_pos); ax.axis("off")
    cells = [[fmt.get(c, "{:.2f}").format(v) for c, v in r.items()] for _, r in df.iterrows()]
    t = ax.table(cellText=cells, rowLabels=list(df.index), colLabels=list(df.columns), loc="center",
                 cellLoc="center", colWidths=colw)
    t.auto_set_font_size(False); t.set_fontsize(17); t.scale(1, 2.6)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if r == 0:
            cell.set_facecolor(AZUL); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
    ax.set_title(title, fontsize=19, color=GRIS, weight="bold")


# ---------- Cabecera ----------
hd = fig.add_axes([0, 0.915, 1, 0.085]); hd.axis("off")
hd.add_patch(plt.Rectangle((0, 0), 1, 1, color=AZUL, transform=hd.transAxes))
hd.text(0.5, 0.64, TITULO, color="white", fontsize=50, weight="bold", ha="center", va="center", linespacing=1.15)
hd.text(0.5, 0.2, AUTORES + "\n" + SUB, color="#dfe7f1", fontsize=22, ha="center", va="center")

M, G = 0.02, 0.012  # margen y separación

# ---------- Hipótesis (izq) + Metodología (dcha) ----------
import textwrap
y_top = 0.905
h1 = 0.17
a = box(M, y_top - h1, 0.36, h1, "1 · Hipótesis")
bullets(a, TXT["hipotesis"], size=20, wrap=50)

wm = 1 - 2 * M - 0.36 - G
m = box(M + 0.36 + G, y_top - h1, wm, h1, "2 · Metodología")
steps = [("Shi–Tomasi\n+ LK propio", COL["LK"]), ("Farnebäck\n(OpenCV)", COL["Farnebäck"]),
         ("RAFT-small\n(torchvision)", COL["RAFT"])]
for k, (t_, c) in enumerate(steps):
    m.text(0.03 + k * 0.2, 0.69, t_, fontsize=19, ha="left", va="center", color="white", weight="bold",
           bbox=dict(boxstyle="round,pad=0.5", fc=c, ec="none"))
m.annotate("", xy=(0.70, 0.69), xytext=(0.63, 0.69), arrowprops=dict(arrowstyle="-|>", lw=3, color=GRIS),
           xycoords="axes fraction")
m.text(0.715, 0.69, "EPE · Fl-all\nFlyingChairs GT", fontsize=19, va="center", color=AZUL, weight="bold",
       bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=AZUL, lw=2))
m.text(0.02, 0.50, "\n".join(textwrap.wrap(TXT["metodo_track"], 100)), fontsize=17, va="top", color="#222",
       linespacing=1.4)
m.text(0.02, 0.10, "\n".join(textwrap.wrap(TXT["metrica"], 105)), fontsize=17, va="center", color=AZUL,
       style="italic")

# ---------- Resultados ----------
y_r = y_top - h1 - G
h_r = 0.50
box(M, y_r - h_r, 1 - 2 * M, h_r, "3 · Resultados")
x0, wR = M + 0.012, 1 - 2 * M - 0.024
img(FIG / "flujo_flyingchairs_00001.png", x0, y_r - 0.215, wR * 0.56, 0.175,
    "Flujo óptico de los tres métodos (FlyingChairs 00001, misma escala de color)")
img(FIG / "evaluacion_epe.png", x0 + wR * 0.58, y_r - 0.125, wR * 0.42, 0.09, "Evaluación cuantitativa (EPE)")
tab = d.loc[["Farnebäck (curso)", "Farnebäck (ajustado)", "RAFT-small"],
            ["EPE", "Fl-all (%)", "<1px (%)", "tiempo (s)"]]
tab.index = ["Farnebäck (curso)", "Farnebäck (ajust.)", "RAFT-small"]
table([x0 + wR * 0.69, y_r - 0.215, wR * 0.30, 0.065], tab, {"tiempo (s)": "{:.3f}"},
      "Media de 5 parejas (flujo denso)")

img(FIG / "xy_t.png", x0, y_r - 0.488, wR * 0.47, 0.235, "Seguimiento de la muñeca: x(t), y(t)")
img(FIG / "trayectorias.png", x0 + wR * 0.50, y_r - 0.395, wR * 0.50, 0.15, "Trayectorias sobre el último fotograma")
tk = track[["válidos (%)", "desv. media (px)", "desv. final (px)", "suavidad (px/f²)", "ms/fotograma"]]
tk.columns = ["válidos %", "desv. media", "desv. final", "suavidad", "ms/f"]
tk.index = ["YOLO + LK", "YOLO (todos)", "YOLO + RAFT", "RAFT ROI×2 (extra)"]
table([x0 + wR * 0.60, y_r - 0.49, wR * 0.38, 0.07], tk, {"ms/f": "{:.0f}", "válidos %": "{:.0f}"},
      "Comparación frente a la referencia YOLO (px)")

# ---------- Conclusiones ----------
y_c = y_r - h_r - G
h_c = y_c - 0.05
c = box(M, y_c - h_c, 1 - 2 * M, h_c, "4 · Conclusiones")
bullets(c, TXT["conclusiones"], size=20, wrap=135, gap=0.45)

ft = fig.add_axes([M, 0.008, 1 - 2 * M, 0.035]); ft.axis("off")
ft.text(0, 0.5, "\n".join(textwrap.wrap("Referencias: " + TXT["refs"], 210)), fontsize=13, color=GRIS, va="center")

fig.savefig(BASE / "poster_A1.pdf")
fig.savefig(BASE / "poster_A1.png", dpi=40)
print("poster_A1.pdf generado")
