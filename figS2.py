#!/usr/bin/env python3
"""
Figure S2. Ray model with index-matched immersion: (a) half-maximum radius and (b) tangential compression at the
half-maximum radius against the pinhole parameter, with the pinhole radius or the aperture varied.

Run:   python figS2.py       (needs numpy and matplotlib; reads data/figdata.pkl and data/droplets.csv; writes figS2.png)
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
WIDTH_IN, HEIGHT_IN, DPI = 6.69, 2.60, 500
GROUPS = ('10X', '20X', '40XWI', '100X')
MODEL_KEY = {'10X': '10x', '20X': '20x', '40XWI': '40x', '100X': '100x'}
COLORS = {'10X': '#0072B2', '20X': '#009E73', '40XWI': '#D55E00', '100X': '#CC79A7'}
MARKERS = {'10X': 'o', '20X': 's', '40XWI': '^', '100X': 'D'}
LABELS = {'10X': '10\u00d7', '20X': '20\u00d7', '40XWI': '40\u00d7', '100X': '100\u00d7'}
Q_STAR = 2.0/3.0                   # value used in the width law
SERIES = (('a', 'o', '#0072B2', 'pinhole varied'), ('NA', 's', '#D55E00', 'aperture varied'), ('NAPi', '^', '#009E73', 'aperture varied, fixed $\\Pi$'))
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
def compression(s, m): return np.sqrt((1 - (s/m)**2)/(1 - s*s))      # cos(beta)/cos(alpha) at the radius s (units of R)

def make_figure():
    style(); d, t = load(); mod = d['model']; sw = [q for q in mod['sweeps'] if abs(q['m'] - 0.883) < 1e-6 and q['kind'] != 'noF']
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH_IN, HEIGHT_IN), gridspec_kw=dict(left=0.085, right=0.985, bottom=0.185, top=0.90, wspace=0.27))
    for ax, what in zip(axs, ('RF', 'q')):
        ax.axvspan(np.min(t['Pi']), np.max(t['Pi']), color='0.90', lw=0, zorder=0)
        ref = width_law(0.883) if what == 'RF' else Q_STAR; ax.plot([0.005, 0.5], [ref, ref], color='k', lw=0.9, ls=(0, (4, 3)), zorder=1)
        for kind, mk, col, lab in SERIES:
            pts = sorted([(q['Pi'], q['RF']) for q in sw if q['kind'] in (kind, 'base') or (kind == 'NAPi' and q['kind'] == 'base')]); x = np.array([p_[0] for p_ in pts]); y = np.array([p_[1] for p_ in pts])
            if what == 'q': y = compression(y, 0.883)
            ax.plot(x, y, mk, ls='-' if kind != 'NAPi' else 'none', lw=0.9, ms=4.8, color=col, mec='w', mew=0.4, zorder=3, label=lab)
        ax.set_xscale('log'); ax.set_xlim(0.005, 0.5); ax.set_xticks([0.01, 0.03, 0.1, 0.3]); ax.set_xticklabels(['0.01', '0.03', '0.1', '0.3']); ax.set_xticks([], minor=True); ax.set_xlabel('pinhole parameter $\\Pi$')
    axs[0].set_ylim(0.74, 0.87); axs[0].set_yticks([0.75, 0.80, 0.85]); axs[0].set_ylabel('$R_F/R$'); axs[0].text(0.0055, width_law(0.883) + 0.003, 'Eq. (4)', ha='left', va='bottom', fontsize=SMALL)
    axs[1].set_ylim(0.50, 0.90); axs[1].set_yticks([0.5, 0.6, 0.7, 0.8]); axs[1].set_ylabel('compression $q^*$'); axs[1].text(0.0055, Q_STAR - 0.008, '2/3', ha='left', va='top', fontsize=SMALL)
    h, l = axs[0].get_legend_handles_labels(); h.append(Patch(fc='0.90', ec='0.55', lw=0.5)); l.append('measured range')
    axs[1].legend(h, l, loc='upper right', handlelength=1.6, labelspacing=0.3, borderaxespad=0.1)
    for a_, L_ in zip(axs, ('(a)', '(b)')): fig.text(a_.get_position().x0 - 0.075, 0.93, L_, fontsize=BASE + 1, fontweight='bold', va='bottom', ha='left')
    return fig

def main():
    fig = make_figure(); out = os.path.join(HERE, 'figS2.png'); fig.savefig(out, dpi=DPI); print('saved', out)

if __name__ == '__main__':
    main()
