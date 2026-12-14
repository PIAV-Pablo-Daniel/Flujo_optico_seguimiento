"""Genera el PDF del póster: incrusta las figuras SVG en el HTML (para que usen la tipografía Ubuntu Sans
de Google Fonts) e imprime con Chrome sin cabecera.
Uso, desde la carpeta del notebook:  .venv/bin/python poster/construir.py"""
import re
import subprocess
from pathlib import Path

POSTER = Path("poster")
SALIDA = Path("Pablo_Martinez_Daniel_Rodriguez.pdf")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def incrustar(m):
    svg = (POSTER / m.group(1)).read_text()
    return svg[svg.index("<svg"):]


html = re.sub(r'<img src="(fig/[^"]+\.svg)"[^>]*>', incrustar, (POSTER / "poster.html").read_text())
tmp = POSTER / "_poster_incrustado.html"
tmp.write_text(html)
subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=10000",
                f"--print-to-pdf={SALIDA.resolve()}", tmp.resolve().as_uri()], check=True, capture_output=True)
tmp.unlink()
print("Póster:", SALIDA)
