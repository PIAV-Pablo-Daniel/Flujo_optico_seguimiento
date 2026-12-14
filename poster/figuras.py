"""Genera las figuras del póster a partir de ../Pablo_Martinez_Daniel_Rodriguez.ipynb (ejecuta su código, no copia números).
Uso, desde la carpeta del notebook:  .venv/bin/python poster/figuras.py
Necesita data/ y, para ir rápido, cache/ (resultados de YOLO y RAFT que guarda el notebook)."""
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

FIG = Path("poster/fig")
FIG.mkdir(exist_ok=True)
import pandas as pd

# Se ejecuta el código del notebook sin sobrescribir sus figuras ni sus CSV.
_csv, _fig = pd.DataFrame.to_csv, plt.Figure.savefig
pd.DataFrame.to_csv = plt.Figure.savefig = lambda *a, **k: None
plt.savefig = lambda *a, **k: None
g = {"display": lambda *a, **k: None}
for c in json.load(open("Pablo_Martinez_Daniel_Rodriguez.ipynb"))["cells"]:
    if c["cell_type"] == "code":
        exec("".join(c["source"]), g)
plt.close("all")
pd.DataFrame.to_csv, plt.Figure.savefig = _csv, _fig

# Paleta del póster de firmas: crema, rojo, naranja, pizarra y azul oscuro.
CREMA, ROJO, NARANJA, PIZARRA, AZUL = "#F9F5EB", "#EA5455", "#F07B3F", "#2D4059", "#002B5B"
CLARO, REJA, SUAVE = "#B6B9BA", "#DFDDD7", "#A8ADB1"
C = {"LK": NARANJA, "Farnebäck": SUAVE, "RAFT": AZUL, "YOLO": ROJO}
TINTA, GRIS = AZUL, PIZARRA
ANCHO_COL = 197
MM = 1 / 25.4
plt.rcdefaults()
plt.rcParams.update({"svg.fonttype": "none", "font.family": "Ubuntu Sans", "font.size": 21, "text.color": TINTA,
                     "axes.labelcolor": TINTA, "axes.edgecolor": CLARO, "axes.linewidth": 1.5, "xtick.color": GRIS,
                     "ytick.color": GRIS, "xtick.major.size": 0, "ytick.major.size": 0, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "none", "axes.facecolor": "none",
                     "savefig.facecolor": "none", "svg.hashsalt": "flujo"})
coma = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")


def guardar(fig, nombre):
    plt.rcParams["svg.hashsalt"] = nombre  # ids únicos: las figuras se incrustan juntas en el HTML
    fig.savefig(FIG / f"{nombre}.svg")
    plt.close(fig)


def png(im_rgb, nombre, ancho=520):
    h, w = im_rgb.shape[:2]
    im = cv2.resize(im_rgb, (ancho, round(h * ancho / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(FIG / f"{nombre}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))


# ---------- FlyingChairs, pareja 1: imágenes, flujo real y los tres métodos ----------
a, b, gt = g["load_pair"](1)
vmax = np.percentile(np.hypot(gt[..., 0], gt[..., 1]), 99)
png(a, "img1"); png(b, "img2"); png(g["flow_to_color"](gt, vmax), "real")
png(g["flow_to_color"](g["store"][1]["fb"], vmax), "farneback")
png(g["flow_to_color"](g["store"][1]["raft"], vmax), "raft")

p0, d_lk = g["lk_sparse_flow"](a, b)
fig = plt.figure(figsize=(a.shape[1] / 100, a.shape[0] / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.imshow((a * 0.55 + 255 * 0.45).astype(np.uint8)); ax.axis("off")
ax.quiver(p0[:, 0], p0[:, 1], d_lk[:, 0], d_lk[:, 1], color=NARANJA, angles="xy", scale_units="xy", scale=1,
          width=0.009, headwidth=2.6, headlength=3, minlength=0.5)
fig.savefig(FIG / "lk.png", dpi=100 * 520 / a.shape[1], facecolor="white"); plt.close(fig)

# mapas de error (EPE por píxel), con la escala de grises azulados del póster de firmas
from matplotlib.colors import LinearSegmentedColormap
mapa = LinearSegmentedColormap.from_list("v", ["#FFFFFF", "#ECE8DF", "#8F9AA8", PIZARRA, AZUL])
for k, nom in [("fb", "mapa_farneback"), ("raft", "mapa_raft")]:
    e = np.clip(np.linalg.norm(g["store"][1][k] - gt, axis=-1) / 10, 0, 1)
    png((mapa(e)[..., :3] * 255).astype(np.uint8), nom)
fig = plt.figure(figsize=(92 * MM, 16 * MM))
ax = fig.add_axes([.06, .55, .80, .32])
ax.imshow(np.linspace(0, 1, 256)[None], cmap=mapa, aspect="auto"); ax.set_yticks([])
ax.set_xticks([0, 127, 255], ["0 px", "5 px", "≥ 10 px"], fontsize=17); ax.spines[:].set_visible(False)
guardar(fig, "escala_error")

# ---------- EPE por pareja ----------
df = g["df"].iloc[:-1]
fig, ax = plt.subplots(figsize=(ANCHO_COL * MM, 58 * MM))
x = np.arange(len(df))
for k, (col, nom) in enumerate([("EPE Farnebäck (px)", "Farnebäck"), ("EPE RAFT-small (px)", "RAFT")]):
    ax.bar(x + (k - 0.5) * 0.38, df[col], 0.36, color=C[nom])
ax.set_xticks(x, [f"pareja {i}" for i in range(1, 6)], fontsize=18)
ax.set_ylabel("EPE (px)", fontsize=19); ax.set_yticks([0, 1, 2, 3, 4])
ax.grid(axis="y", color=REJA, lw=1.2); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
fig.subplots_adjust(left=.1, right=.99, top=.97, bottom=.16)
guardar(fig, "epe")

# ---------- seguimiento: x(t) e y(t) ----------
traj, FPS, T = g["traj"], g["FPS"], g["T"]
tt = np.arange(T) / FPS
fig, axs = plt.subplots(2, 1, figsize=(ANCHO_COL * MM, 112 * MM), sharex=True)
for ax, j, lab in [(axs[0], 0, "x (px)"), (axs[1], 1, "y (px)")]:
    for k, lw in [("YOLO", 3.5), ("LK", 3), ("RAFT", 3)]:
        ax.plot(tt, traj[k][:, j], color=C[k], lw=lw, alpha=.85 if k == "YOLO" else 1)
    ax.set_ylabel(lab, fontsize=19); ax.grid(color=REJA, lw=1.2); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
axs[0].set_ylim(630, 720); axs[0].set_yticks([640, 680, 720])
axs[1].set_yticks([200, 400, 600])
axs[1].axvline(259 / FPS, color=GRIS, lw=1.5, ls="--")
axs[1].text(259 / FPS + .2, 560, "sale de\nla imagen", fontsize=17, color=GRIS, va="center")
axs[1].text(12.9, 230, "RAFT", fontsize=18, color=AZUL, ha="right", weight="bold")
axs[1].set_xlabel("tiempo (s)", fontsize=19)
fig.subplots_adjust(left=.13, right=.99, top=.98, bottom=.14, hspace=.18)
guardar(fig, "xy")

# ---------- barra lateral: trayectorias sobre el último fotograma ----------
x0, x1, y0, y1 = 455, 905, 95, 720
im = cv2.cvtColor(g["frames"][-1], cv2.COLOR_BGR2RGB)[y0:y1, x0:x1]
fig = plt.figure(figsize=((x1 - x0) / 100, (y1 - y0) / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(im); ax.axis("off")
import matplotlib.patheffects as pe
borde = [pe.Stroke(linewidth=12, foreground=CREMA), pe.Normal()]
ax.plot(traj["LK"][:, 0] - x0, traj["LK"][:, 1] - y0, color=C["LK"], lw=9, solid_capstyle="round")
ax.plot(traj["YOLO"][:, 0] - x0, traj["YOLO"][:, 1] - y0, color=C["YOLO"], lw=3.5, solid_capstyle="round")
r = traj["RAFT"][np.isfinite(traj["RAFT"][:, 0])]
ax.plot(r[:, 0] - x0, r[:, 1] - y0, color=C["RAFT"], lw=8, solid_capstyle="round", path_effects=borde)
ax.plot(*(r[-1] - [x0, y0]), "o", ms=14, color=C["RAFT"], mec=CREMA, mew=3)
ax.plot(*(g["P0"] - [x0, y0]), "o", ms=16, color=CREMA, mec=AZUL, mew=3)
ax.set_xlim(0, x1 - x0); ax.set_ylim(y1 - y0, 0)
fig.savefig(FIG / "trayectorias.png", dpi=200); plt.close(fig)

print("Figuras en", FIG)
