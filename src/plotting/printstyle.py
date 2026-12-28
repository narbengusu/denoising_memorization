"""Print-size style: figures drawn at the width they print, so sizes in code are sizes on the page.

The paper is 11 pt article with 1 in margins (6.5 in text width, 10.9 pt body text). wsstyle draws at 16 in or 7.8 in
and the figure is shrunk in LaTeX, which makes text and lines print at an unpredictable size. Here text prints at
9-10 pt and axes at 0.6 pt, whatever the figure. Colours still come from wsstyle.

Usage:
    from plotting import printstyle as ps, wsstyle
    ps.use(data_lw=1.1)
    fig, ax = ps.figure(width=3.45, aspect=1.18)     # include with \\includegraphics at this width, unscaled
    ...
    wsstyle.save(fig, "name")                        # never cropped: the PDF is exactly width x width/aspect
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

from plotting.wsstyle import OKABE_ITO

TEXT_WIDTH_IN = 6.5
SIZES = {"label": 10, "title": 10, "tick": 9, "legend": 9}
LINES = {"axis": 0.6, "grid": 0.35, "tick_len": 2.5}
NEUTRALS = {"text": "#1A1A1A", "axis": "#333333", "grid": "#E8E8E8", "muted": "#8C8C8C"}


def rc(data_lw=1.1, marker=3.0):
    """rcParams for print-size figures; data_lw and marker are the data line width and marker size in points."""
    return {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": SIZES["label"],
        "axes.labelsize": SIZES["label"],
        "axes.titlesize": SIZES["title"],
        "figure.titlesize": SIZES["title"],
        "xtick.labelsize": SIZES["tick"],
        "ytick.labelsize": SIZES["tick"],
        "legend.fontsize": SIZES["legend"],
        "legend.title_fontsize": SIZES["legend"],
        "text.color": NEUTRALS["text"],
        "axes.labelcolor": NEUTRALS["text"],
        "axes.edgecolor": NEUTRALS["axis"],
        "xtick.color": NEUTRALS["axis"],
        "ytick.color": NEUTRALS["axis"],
        "xtick.labelcolor": NEUTRALS["text"],
        "ytick.labelcolor": NEUTRALS["text"],
        "axes.linewidth": LINES["axis"],
        "xtick.major.width": LINES["axis"],
        "ytick.major.width": LINES["axis"],
        "xtick.minor.width": LINES["axis"] * 0.7,
        "ytick.minor.width": LINES["axis"] * 0.7,
        "xtick.major.size": LINES["tick_len"],
        "ytick.major.size": LINES["tick_len"],
        "xtick.minor.size": LINES["tick_len"] * 0.6,
        "ytick.minor.size": LINES["tick_len"] * 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "both",
        "grid.color": NEUTRALS["grid"],
        "grid.linewidth": LINES["grid"],
        "grid.alpha": 1.0,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=list(OKABE_ITO.values())),
        "lines.linewidth": data_lw,
        "lines.markersize": marker,
        "patch.linewidth": LINES["axis"],
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0.3,
        "axes.titlepad": 4.0,
        "axes.labelpad": 2.5,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "standard",   # never crop: the saved page is the printed size
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }


def use(data_lw=1.1, marker=3.0):
    """Apply the print-size rcParams."""
    mpl.rcParams.update(rc(data_lw, marker))


def figure(rows=1, cols=1, width=TEXT_WIDTH_IN, aspect=1.6, **kw):
    """Figure at its printed width in inches, height width/aspect, constrained layout with tight pads."""
    kw.setdefault("constrained_layout", True)
    fig, axes = plt.subplots(rows, cols, figsize=(width, width / aspect), squeeze=False, **kw)
    if fig.get_constrained_layout():
        fig.get_layout_engine().set(w_pad=1 / 72, h_pad=1 / 72, wspace=0.02, hspace=0.02)
    return fig, (axes[0, 0] if rows == cols == 1 else axes.ravel())


def plain_log(axis, fmt="{:g}"):
    """Label a log axis with plain numbers (0.001, 0.01): exponents would print at 0.7 of the tick size."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v)))
    axis.set_minor_formatter(NullFormatter())
    return axis
