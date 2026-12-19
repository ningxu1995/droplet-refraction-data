#!/usr/bin/env python3
"""
Figure 3. Ray model against measurement.
(a) Section of one droplet: measured (left half) and ray model (right half).
(b) Radial fluorescence profiles at the widest plane, by objective.
(c) Fluorescence radius over true radius against the pinhole parameter.
(d) Apparent height after axial rescaling, by objective.

Run:   python fig3.py        (needs numpy and matplotlib; reads data/figdata.pkl and data/droplets.csv; writes fig3.png)
"""
import os, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ------------------------------------------------------------------ parameters to adjust
FONT = 'Arial'                     # falls back to Liberation Sans / DejaVu Sans where Arial is missing
BASE, SMALL = 9, 8                 # font sizes (pt)
WIDTH_IN, HEIGHT_IN, DPI = 6.69, 5.10, 500
GROUPS = ('10X', '20X', '40XWI', '100X')
MODEL_KEY = {'10X': '10x', '20X': '20x', '40XWI': '40x', '100X': '100x'}
N_OIL = 1.51
N_IMM = {'10X': 1.0, '20X': 1.0, '40XWI': 1.333, '100X': 1.406}
NA = {'10x': 0.45, '20x': 0.75, '40x': 1.15, '100x': 1.35}
PINHOLE_UM = {'10x': 0.96, '20x': 0.607, '40x': 0.75, '100x': 0.338}   # pinhole radius referred to the object (um)
COLORS = {'10X': '#0072B2', '20X': '#009E73', '40XWI': '#D55E00', '100X': '#CC79A7'}
MARKERS = {'10X': 'o', '20X': 's', '40XWI': '^', '100X': 'D'}
LABELS = {'10X': '10\u00d7', '20X': '20\u00d7', '40XWI': '40\u00d7', '100X': '100\u00d7'}
SECTION_ID = 2                     # droplet shown in panel a (a 10x stack)
SECTION_VMAX = 1.10                # upper grey level of panel a (interior level = 1)
PROFILE_OFFSET = 1.0               # vertical offset between the profiles of panel b
SPREAD = 0.24                      # horizontal spread of the points of panel d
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

def pinhole_parameter(key, radius_um):
    """Pi = a / (R tan(theta_o)), with sin(theta_o) = NA / n_oil"""
    s = NA[key]/N_OIL
    return PINHOLE_UM[key]/(radius_um*s/np.sqrt(1 - s*s))

def spread(n, width, seed):
    """fixed pseudo-random horizontal offsets, so that the order of the points carries no meaning"""
    return (np.random.default_rng(seed).permutation(n) - 0.5*(n - 1))/max(n - 1, 1)*width if n > 1 else np.zeros(1)

def panel_section(ax, d):
    mod = d['model']; m0 = mod['m']; M = d['maps'][SECTION_ID]; Mo = mod['map_10x']; RT = M['RT']; s = N_OIL/N_IMM[M['grp']]
    F = np.nan_to_num(np.asarray(M['F'], float))
    xm = M['rc']/RT; zm = (M['z'] - M['zlo'])*s/RT + Mo['lo']          # height rescaled by n_oil/n_immersion, lower edges aligned
    S = np.asarray(Mo['S'], float); xs, zs = np.asarray(Mo['x']), np.asarray(Mo['z'])
    def level(A, x, z): sel = (z > -0.5) & (z < 0.2); return np.nanmedian(A[sel][:, x < 0.4])
    F = F/level(F, xm, zm); S = S/level(S, xs, zs)
    dxm, dzm, dxs, dzs = xm[1] - xm[0], zm[1] - zm[0], xs[1] - xs[0], zs[1] - zs[0]
    ax.set_facecolor('k')
    ax.imshow(F[:, ::-1], origin='lower', cmap='gray', vmin=0, vmax=SECTION_VMAX, extent=[-xm[-1] - dxm/2, -xm[0] + dxm/2, zm[0] - dzm/2, zm[-1] + dzm/2], aspect='equal', interpolation='bilinear')
    ax.imshow(S, origin='lower', cmap='gray', vmin=0, vmax=SECTION_VMAX, extent=[xs[0] - dxs/2, xs[-1] + dxs/2, zs[0] - dzs/2, zs[-1] + dzs/2], aspect='equal', interpolation='bilinear')
    th = np.linspace(0, 2*np.pi, 400); ax.plot(np.cos(th), np.sin(th), color='w', lw=0.9, ls=(0, (4, 3)))
    zc = np.sqrt(1 - m0**2)
    for sgn in (-1, 1): ax.plot([sgn*m0, sgn*m0], [-zc, zc], color='w', lw=1.0, ls=':')
    ax.plot([0, 0], [-1.26, 1.02], color='w', lw=0.6)
    ax.text(-1.13, -1.20, 'measured', color='w', fontsize=SMALL, ha='left', va='bottom'); ax.text(1.13, -1.20, 'ray model', color='w', fontsize=SMALL, ha='right', va='bottom')
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.26, 1.02); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_xlabel('$x/R$'); ax.set_ylabel('$z/R$', labelpad=1)

def panel_profiles(ax, d, t):
    mod = d['model']; m0 = mod['m']; r = np.asarray(d['rgrid']); top = (len(GROUPS) - 1)*PROFILE_OFFSET + 1.25
    ax.plot([m0, m0], [0, top], color='0.3', lw=0.9, ls=':', zorder=1); ax.text(m0 + 0.025, top - 0.02, '$m$', ha='left', va='top', fontsize=BASE)
    for k, g in enumerate(GROUPS):
        off = (len(GROUPS) - 1 - k)*PROFILE_OFFSET
        P = np.array([d['profiles'][int(i)] for i in t['id'][t['grp'] == g]]); mu = P.mean(axis=0)
        ax.plot([0, 1.2], [off, off], color='0.8', lw=0.5, zorder=1)
        if len(P) > 1:
            sd = P.std(axis=0, ddof=1); ax.fill_between(r, off + mu - sd, off + mu + sd, color=COLORS[g], alpha=0.30, lw=0, zorder=2)
        ax.plot(r, off + mu, color=COLORS[g], lw=1.5, zorder=3)
        x, y, f = mod['profile'][MODEL_KEY[g]]; ax.plot(x, off + np.asarray(y), color='k', lw=0.9, ls=(0, (4, 2)), zorder=4)
        ax.text(0.04, off + 0.58, LABELS[g], color=COLORS[g], fontsize=BASE, ha='left', va='center')
    ax.legend([Line2D([], [], color='0.35', lw=1.5), Line2D([], [], color='k', lw=0.9, ls=(0, (4, 2)))], ['measured', 'ray model'], loc='upper left', ncol=2, handlelength=1.8, columnspacing=1.2, borderaxespad=0.1)
    ax.set_xlim(0, 1.2); ax.set_ylim(-0.08, top + 0.62); ax.set_xticks([0, 0.5, 1.0]); ax.set_yticks(np.arange(len(GROUPS) + 1)*PROFILE_OFFSET); ax.set_xlabel('$r/R$'); ax.set_ylabel('signal (offset)')

def panel_width(ax, d, t):
    mod = d['model']; sec = np.array(mod['sec'], float); o = np.argsort(sec[:, 0]); ax.plot(sec[o, 0], sec[o, 1], color='k', lw=1.1, zorder=2)
    for g in GROUPS:
        sel = t['grp'] == g; k = MODEL_KEY[g]; runs = [q for q in mod['runs'] if q['obj'] == k]
        ax.plot([pinhole_parameter(k, q['R_um']) for q in runs], [q['RF'] for q in runs], MARKERS[g], ms=4.6, mfc='none', mec=COLORS[g], mew=0.9, zorder=3)
        ax.plot(t['Pi'][sel], t['RF_over_RTD'][sel], MARKERS[g], ms=4.8, color=COLORS[g], mec='w', mew=0.4, zorder=4)
    h1 = [Line2D([], [], marker=MARKERS[g], ls='none', ms=4.8, color=COLORS[g], mec='w', mew=0.4) for g in GROUPS]
    lg1 = ax.legend(h1, [LABELS[g] for g in GROUPS], loc='lower right', ncol=2, handletextpad=0.1, columnspacing=0.6, labelspacing=0.3, borderaxespad=0.2); ax.add_artist(lg1)
    h2 = [Line2D([], [], marker='o', ls='none', ms=4.8, color='0.35', mec='w', mew=0.4), Line2D([], [], marker='o', ls='none', ms=4.6, mfc='none', mec='0.35', mew=0.9), Line2D([], [], color='k', lw=1.1)]
    ax.legend(h2, ['measured', 'ray model', 'index-matched'], loc='upper left', handletextpad=0.4, handlelength=1.4, labelspacing=0.3, borderaxespad=0.2)
    ax.set_xscale('log'); ax.set_xlim(0.006, 0.22); ax.set_ylim(0.74, 0.90); ax.set_xticks([0.01, 0.03, 0.1]); ax.set_xticklabels(['0.01', '0.03', '0.1']); ax.set_xticks([], minor=True)
    ax.set_yticks([0.75, 0.80, 0.85, 0.90]); ax.set_xlabel('pinhole parameter $\\Pi$'); ax.set_ylabel('$R_F/R$')

def panel_height(ax, d, t):
    mod = d['model']; m0 = mod['m']; h0 = 1.0/(2 - m0)
    ax.plot([-0.5, len(GROUPS) - 0.5], [h0, h0], color='k', lw=1.0, ls=(0, (4, 3)), zorder=1); ax.text(-0.44, h0 + 0.004, '$1/(2-m)$', ha='left', va='bottom', fontsize=SMALL)
    for k, g in enumerate(GROUPS):
        y = t['H2R_resc'][t['grp'] == g]; ym = np.array([q['H2R_resc'] for q in mod['runs'] if q['obj'] == MODEL_KEY[g]])
        ax.plot(k - 0.19 + spread(len(y), SPREAD, 10 + k), y, MARKERS[g], ms=4.8, color=COLORS[g], mec='w', mew=0.4, zorder=4)
        ax.plot(k + 0.19 + spread(len(ym), SPREAD, 20 + k), ym, MARKERS[g], ms=4.6, mfc='none', mec=COLORS[g], mew=0.9, zorder=3)
    ax.set_xlim(-0.5, len(GROUPS) - 0.5); ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels([LABELS[g] for g in GROUPS]); ax.tick_params(axis='x', length=0, labelsize=BASE)
    ax.set_ylim(0.79, 0.97); ax.set_yticks([0.80, 0.85, 0.90, 0.95]); ax.set_xlabel('objective'); ax.set_ylabel("$H'/2R$")

def make_figure():
    style(); d, t = load()
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.985, bottom=0.085, top=0.945, wspace=0.26, hspace=0.38, width_ratios=[1.0, 1.0])
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    panel_section(axs[0], d); panel_profiles(axs[1], d, t); panel_width(axs[2], d, t); panel_height(axs[3], d, t)
    fig.canvas.draw(); x_left = [axs[0].get_position().x0, axs[1].get_position().x0]
    for a_, L_, col in zip(axs, ('(a)', '(b)', '(c)', '(d)'), (0, 1, 0, 1)):
        p = a_.get_position(); x0 = min(axs[col].get_position().x0, axs[col + 2].get_position().x0) if col + 2 < len(axs) else p.x0
        fig.text(x0 - 0.075, p.y1 + 0.012, L_, fontsize=BASE + 1, fontweight='bold', va='bottom', ha='left')
    return fig

def main():
    fig = make_figure(); out = os.path.join(HERE, 'fig3.png'); fig.savefig(out, dpi=DPI); print('saved', out)

if __name__ == '__main__':
    main()
