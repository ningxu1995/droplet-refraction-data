#!/usr/bin/env python3
"""
Figure S3. Ray model at the settings of the four objectives against the depth of the droplet below the cover glass:
(a) apparent height after axial rescaling and (b) half-maximum radius, with the measured mean and SD of all droplets.

Run:   python figS3.py       (needs numpy and matplotlib; reads data/figdata.pkl and data/droplets.csv; writes figS3.png)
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
    style(); d, t = load(); mod = d['model']; m0 = mod['m']
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH_IN, HEIGHT_IN), gridspec_kw=dict(left=0.085, right=0.985, bottom=0.185, top=0.90, wspace=0.27))
    for ax, key, col in zip(axs, ('H2R_resc', 'RF'), ('H2R_resc', 'RF_over_RTD')):
        mu, sd = np.mean(t[col]), np.std(t[col], ddof=1); ax.axhspan(mu - sd, mu + sd, color='0.88', lw=0, zorder=0)
        for g in GROUPS:
            runs = sorted([(q['gap'], q[key]) for q in mod['runs'] if q['obj'] == MODEL_KEY[g]])
            ax.plot([p_[0] for p_ in runs], [p_[1] for p_ in runs], MARKERS[g], ms=4.8, mfc='none', mec=COLORS[g], mew=0.9, zorder=3)
        ax.set_xscale('log'); ax.set_xlim(0.35, 35); ax.set_xticks([1, 3, 10, 30]); ax.set_xticklabels(['1', '3', '10', '30']); ax.set_xticks([], minor=True); ax.set_xlabel('depth of the lower pole / $R$')
    axs[0].plot([0.35, 35], [1/(2 - m0)]*2, color='k', lw=0.9, ls=(0, (4, 3)), zorder=1); axs[0].text(0.38, 1/(2 - m0) + 0.004, '$1/(2-m)$', ha='left', va='bottom', fontsize=SMALL)
    axs[0].set_ylim(0.80, 0.96); axs[0].set_yticks([0.80, 0.85, 0.90, 0.95]); axs[0].set_ylabel("$H'/2R$")
    axs[1].set_ylim(0.76, 0.86); axs[1].set_yticks([0.76, 0.80, 0.84]); axs[1].set_ylabel('$R_F/R$')
    h = [Line2D([], [], marker=MARKERS[g], ls='none', ms=4.8, mfc='none', mec=COLORS[g], mew=0.9) for g in GROUPS] + [Patch(fc='0.88', ec='none')]
    axs[1].legend(h, [LABELS[g] + ' ray model' for g in GROUPS] + ['measured, mean \u00b1 SD'], loc='lower left', ncol=2, handletextpad=0.3, columnspacing=0.8, labelspacing=0.3, borderaxespad=0.3)
    for a_, L_ in zip(axs, ('(a)', '(b)')): fig.text(a_.get_position().x0 - 0.075, 0.93, L_, fontsize=BASE + 1, fontweight='bold', va='bottom', ha='left')
    return fig

def main():
    fig = make_figure(); out = os.path.join(HERE, 'figS3.png'); fig.savefig(out, dpi=DPI); print('saved', out)

if __name__ == '__main__':
    main()
