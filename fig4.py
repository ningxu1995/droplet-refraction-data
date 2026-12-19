#!/usr/bin/env python3
"""
Figure 4. Use of the laws. (a) Fluorescence radius over the true radius, as measured and after division by the width law.
(b) Fluorescence volume over the true volume, as measured and after division by the volume law with the flat-interface factor KAPPA. (c) Refractive index of
the oil retrieved from the width ratio of each measurement.

Run:   python fig4.py        (needs numpy and matplotlib; reads data/figdata.pkl and data/droplets.csv; writes fig4.png)
"""
import os, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon, FancyBboxPatch, Patch
from matplotlib.lines import Line2D

# ------------------------------------------------------------------ parameters to adjust
FONT = 'Arial'                     # falls back to Liberation Sans / DejaVu Sans where Arial is missing
BASE, SMALL = 9, 8                 # font sizes (pt)
WIDTH_IN, HEIGHT_IN, DPI = 6.69, 2.30, 500
GROUPS = ('10X', '20X', '40XWI', '100X')
COLORS = {'10X': '#0072B2', '20X': '#009E73', '40XWI': '#D55E00', '100X': '#CC79A7'}
MARKERS = {'10X': 'o', '20X': 's', '40XWI': '^', '100X': 'D'}
LABELS = {'10X': '10\u00d7', '20X': '20\u00d7', '40XWI': '40\u00d7', '100X': '100\u00d7'}
N_OIL, N_WATER = 1.51, 1.333       # nominal indices
Q_STAR = 2.0/3.0                   # tangential compression at the half-maximum radius (width law)
V_EXP = 3.4                        # exponent of the volume law
KAPPA = 0.95                       # flat-interface factor in the volume law
SPREAD = 0.50                      # horizontal spread of the points
# ------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))

def style():
    from matplotlib import font_manager
    matplotlib.rcdefaults()
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((f for f in (FONT, 'Arial', 'Liberation Sans', 'DejaVu Sans') if f in have), 'DejaVu Sans')
    plt.rcParams.update({'font.family': fam, 'font.size': BASE, 'axes.titlesize': BASE, 'axes.labelsize': BASE, 'legend.fontsize': SMALL,
                         'xtick.labelsize': SMALL, 'ytick.labelsize': SMALL, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'mathtext.fontset': 'custom', 'mathtext.rm': fam, 'mathtext.it': fam + ':italic',
                         'mathtext.bf': fam + ':bold', 'mathtext.cal': fam, 'mathtext.sf': fam, 'mathtext.tt': fam,
                         'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'pdf.fonttype': 42})

def load():
    d = pickle.load(open(os.path.join(HERE, 'data', 'figdata.pkl'), 'rb'))
    t = np.genfromtxt(os.path.join(HERE, 'data', 'droplets.csv'), delimiter=',', names=True, dtype=None, encoding='utf-8')
    return d, t

def width_law(m, q=Q_STAR): return m*np.sqrt((1 - q*q)/(1 - q*q*m*m))
def volume_law(m): return KAPPA*m**V_EXP
def index_ratio_from_width(s, q=Q_STAR): return s/np.sqrt((1 - q*q) + q*q*s*s)      # inverse of the width law

def spread(n, width, seed):
    """fixed pseudo-random horizontal offsets, so that the order of the points carries no meaning"""
    return (np.random.default_rng(seed).permutation(n) - 0.5*(n - 1))/max(n - 1, 1)*width if n > 1 else np.zeros(1)

def strip(ax, x0, t, values, seed):
    off = spread(len(values), SPREAD, seed)
    for g in GROUPS:
        sel = t['grp'] == g; ax.plot(x0 + off[sel], values[sel], MARKERS[g], ms=4.4, color=COLORS[g], mec='w', mew=0.4, zorder=3)

def panel_ratio(ax, t, values, law, law_label, ylabel, ylim, yticks, seeds):
    """measured ratio and the ratio after division by the law; the dashed line is the true value"""
    ax.plot([-0.6, 1.6], [1, 1], color='k', lw=0.9, ls=(0, (4, 3)), zorder=1); ax.plot([-0.42, 0.42], [law, law], color='k', lw=1.3, zorder=2)
    strip(ax, 0.0, t, values, seeds[0]); strip(ax, 1.0, t, values/law, seeds[1])
    ax.set_xlim(-0.6, 1.6); ax.set_xticks([0, 1]); ax.set_xticklabels(['measured', 'corrected']); ax.tick_params(axis='x', length=0, labelsize=BASE)
    ax.set_ylim(*ylim); ax.set_yticks(yticks); ax.set_ylabel(ylabel); ax.text(0.48, law, law_label, ha='left', va='center', fontsize=SMALL)

def panel_index(ax, t):
    n = N_WATER/index_ratio_from_width(t['RF_over_RTD']); mu, sd = n.mean(), n.std(ddof=1)
    ax.fill_between([-0.5, len(GROUPS) - 0.5], mu - sd, mu + sd, color='0.88', lw=0, zorder=1)
    ax.plot([-0.5, len(GROUPS) - 0.5], [N_OIL, N_OIL], color='k', lw=0.9, ls=(0, (4, 3)), zorder=2)
    for k, g in enumerate(GROUPS):
        y = n[t['grp'] == g]; ax.plot(k + spread(len(y), SPREAD, 30 + k), y, MARKERS[g], ms=4.4, color=COLORS[g], mec='w', mew=0.4, zorder=3)
    ax.set_xlim(-0.5, len(GROUPS) - 0.5); ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels([LABELS[g] for g in GROUPS]); ax.tick_params(axis='x', length=0, labelsize=BASE)
    ax.set_ylim(1.43, 1.60); ax.set_yticks([1.45, 1.50, 1.55, 1.60]); ax.set_ylabel('retrieved $n_o$')
    ax.legend([Line2D([], [], color='k', lw=0.9, ls=(0, (4, 3))), Patch(fc='0.88', ec='none')], ['nominal', 'mean \u00b1 SD'], loc='upper left', ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)

def make_figure():
    style(); d, t = load(); m = N_WATER/N_OIL
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH_IN, HEIGHT_IN), gridspec_kw=dict(left=0.078, right=0.992, bottom=0.115, top=0.895, wspace=0.42, width_ratios=[1, 1, 1.25]))
    panel_ratio(axs[0], t, t['RF_over_RTD'], width_law(m), 'Eq. (4)', 'radius / $R$', (0.70, 1.10), [0.7, 0.8, 0.9, 1.0, 1.1], (1, 2))
    panel_ratio(axs[1], t, t['V_ratio'], volume_law(m), 'Eq. (5)', 'volume / $V$', (0.45, 1.20), [0.6, 0.8, 1.0, 1.2], (3, 4))
    panel_index(axs[2], t)
    h = [Line2D([], [], marker=MARKERS[g], ls='none', ms=4.4, color=COLORS[g], mec='w', mew=0.4) for g in GROUPS]
    axs[0].legend(h, [LABELS[g] for g in GROUPS], loc='lower right', ncol=2, handletextpad=0.1, columnspacing=0.6, labelspacing=0.3, borderaxespad=0.2)
    for a_, L_ in zip(axs, ('(a)', '(b)', '(c)')): fig.text(a_.get_position().x0 - 0.068, 0.925, L_, fontsize=BASE + 1, fontweight='bold', va='bottom', ha='left')
    return fig

def main():
    fig = make_figure(); out = os.path.join(HERE, 'fig4.png'); fig.savefig(out, dpi=DPI); print('saved', out)

if __name__ == '__main__':
    main()
