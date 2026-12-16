"""Render the report's key formulas as transparent PNGs (matplotlib mathtext)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "results" / "formulas"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["mathtext.fontset"] = "cm"

FORMULAS = {
    "f5_welch": [
        r"$t=\dfrac{\bar{x}_1-\bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1}+\dfrac{s_2^2}{n_2}}}$",
        r"$d=\dfrac{\bar{x}_1-\bar{x}_2}{s_p}$",
    ],
    "f6_chi2": [
        r"$\chi^2=\sum_{i,j}\dfrac{(O_{ij}-E_{ij})^2}{E_{ij}}$",
        r"$V=\sqrt{\dfrac{\chi^2}{n\,(k-1)}}$",
    ],
    "f7_hill_gini": [
        r"$\hat{\alpha}=1+n\left[\sum_{i=1}^{n}\ln\dfrac{x_i}{x_{\min}}\right]^{-1}$",
        r"$G=\dfrac{\sum_{i=1}^{n}\sum_{j=1}^{n}|x_i-x_j|}{2n\sum_{i=1}^{n}x_i}$",
    ],
    "f8_ols": [
        r"$\log(y_t+1)=\beta_0+\beta_1\,\mathrm{hour}_t+\beta_2\,\mathrm{weekend}_t+\beta_3\,t+\varepsilon_t$",
        r"$\mathrm{MAPE}=\dfrac{100\%}{n}\sum_{i=1}^{n}\left|\dfrac{y_i-\hat{y}_i}{y_i}\right|$",
    ],
}

from io import BytesIO
from PIL import Image

def render_line(tex):
    fig = plt.figure(figsize=(1, 1))
    fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=26, color="#111111")
    buf = BytesIO()
    fig.savefig(buf, dpi=220, transparent=True, bbox_inches="tight", pad_inches=0.04, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")

HSTACK = {"f5_welch", "f6_chi2", "f7_hill_gini"}  # tall formulas sit side by side

for name, lines in FORMULAS.items():
    imgs = [render_line(t) for t in lines]
    gap = 80 if name in HSTACK else 40
    if name in HSTACK:
        w = sum(i.width for i in imgs) + gap * (len(imgs) - 1)
        h = max(i.height for i in imgs)
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        x = 0
        for i in imgs:
            canvas.paste(i, (x, (h - i.height) // 2), i)
            x += i.width + gap
    else:
        w = max(i.width for i in imgs)
        h = sum(i.height for i in imgs) + gap * (len(imgs) - 1)
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        y = 0
        for i in imgs:
            canvas.paste(i, ((w - i.width) // 2, y), i)
            y += i.height + gap
    canvas.save(OUT / f"{name}.png")
    print("wrote", OUT / f"{name}.png", canvas.size)
