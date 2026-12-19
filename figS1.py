#!/usr/bin/env python3
"""
Figure S1. Apparent outline of the droplets: half-maximum fluorescence radius against the fraction of the apparent
height, measured (mean and SD per objective) and ray model (one representative droplet per objective).

Run:   python figS1.py       (needs numpy and matplotlib; reads data/figdata.pkl and data/droplets.csv; writes figS1.png)
"""
import os, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ------------------------------------------------------------------ parameters to adjust
FONT = 'Arial'                     # falls back to Liberation Sans / DejaVu Sans where Arial is missing
BASE, SMALL = 9, 8                 # font sizes (pt)
WIDTH_IN, HEIGHT_IN, DPI = 6.69, 2.35, 500
GROUPS = ('10X', '20X', '40XWI', '100X')
MODEL_KEY = {'10X': '10x', '20X': '20x', '40XWI': '40x', '100X': '100x'}
COLORS = {'10X': '#0072B2', '20X': '#009E73', '40XWI': '#D55E00', '100X': '#CC79A7'}
MARKERS = {'10X': 'o', '20X': 's', '40XWI': '^', '100X': 'D'}
LABELS = {'10X': '10\u00d7', '20X': '20\u00d7', '40XWI': '40\u00d7', '100X': '100\u00d7'}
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

def make_figure():
    style(); d, t = load(); mod = d['model']; fg = np.asarray(d['outlines']['fg'])
    fig, axs = plt.subplots(1, 4, figsize=(WIDTH_IN, HEIGHT_IN), sharey=True, gridspec_kw=dict(left=0.075, right=0.985, bottom=0.205, top=0.875, wspace=0.10))
    for ax, g in zip(axs, GROUPS):
        o = d['outlines']['groups'][g]; mu, sd = np.asarray(o['mean'], float), np.asarray(o['sd'], float)
        if (t['grp'] == g).sum() > 1: ax.fill_betweenx(fg, mu - sd, mu + sd, color=COLORS[g], alpha=0.30, lw=0, zorder=2)
        ax.plot(mu, fg, color=COLORS[g], lw=1.5, zorder=3); q = mod['outline'][MODEL_KEY[g]]; ax.plot(q['RF'], q['f'], color='k', lw=0.9, ls=(0, (4, 2)), zorder=4)
        ax.set_title(LABELS[g], loc='left', pad=3); ax.set_xlim(0.30, 0.95); ax.set_xticks([0.4, 0.6, 0.8]); ax.set_xlabel('$r_F/R$')
    axs[0].set_ylim(0, 1); axs[0].set_yticks([0, 0.5, 1.0]); axs[0].set_ylabel('height fraction $f$')
    axs[0].legend([Line2D([], [], color='0.35', lw=1.5), Line2D([], [], color='k', lw=0.9, ls=(0, (4, 2)))], ['measured', 'ray model'], loc='center left', handlelength=1.6, labelspacing=0.3, borderaxespad=0.3)
    return fig

def main():
    fig = make_figure(); out = os.path.join(HERE, 'figS1.png'); fig.savefig(out, dpi=DPI); print('saved', out)

if __name__ == '__main__':
    main()
