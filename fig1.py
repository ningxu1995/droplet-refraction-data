#!/usr/bin/env python3
"""
Figure 1. (a) Optical path of the two-channel confocal measurement. (b) Fluorescence and
transmitted-light images at the widest plane and a side view of the fluorescence, for one droplet at 10x, 40x and 100x.
(c) Fluorescence radius against transmitted-light radius.

Run:   python fig1.py        (needs numpy and matplotlib; reads data/figdata.pkl and data/droplets.csv; writes fig1.png)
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
WIDTH_IN, HEIGHT_IN, DPI = 6.69, 3.75, 500
ROWS = [('10X', 3, 50), ('40XWI', 12, 20), ('100X', 27, 10)]      # objective group, droplet id, scale bar (um)
N_OIL = 1.51
N_IMM = {'10X': 1.0, '20X': 1.0, '40XWI': 1.333, '100X': 1.406}
COLORS = {'10X': '#0072B2', '20X': '#009E73', '40XWI': '#D55E00', '100X': '#CC79A7'}
MARKERS = {'10X': 'o', '20X': 's', '40XWI': '^', '100X': 'D'}
LABELS = {'10X': '10\u00d7', '20X': '20\u00d7', '40XWI': '40\u00d7', '100X': '100\u00d7'}
C_RT = '#56B4E9'                   # transmitted-light radius (dashed circles)
C_EXC, C_FLU = '#7CB518', '#E8590C'  # excitation light, fluorescence
C_GLASS, C_OIL, C_WATER, C_LENS = '#C9D6E2', '#FFF1C2', '#CFE3F7', '#DCE9F5'
RATIO = 0.81                       # line R_F = RATIO * R_T in panel c
SMOOTH_PX = 1.0                    # Gaussian smoothing of the displayed images (pixels); 0 switches it off
SIDE_VMAX = 0.80                   # upper grey level of the side views (fraction of the stack maximum)
SIDE_SMOOTH_PX = 1.5               # Gaussian smoothing of the side views along x (pixels)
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

def smooth(img, sigma, axes=(0, 1)):
    """separable Gaussian smoothing for display"""
    n = max(1, int(3*sigma)); k = np.exp(-0.5*(np.arange(-n, n + 1)/sigma)**2); k /= k.sum(); out = np.asarray(img, float)
    for ax_ in axes:
        out = np.apply_along_axis(lambda v: np.convolve(np.pad(v, n, mode='edge'), k, mode='valid'), ax_, out)
    return out

def lens(ax, x, y, w, t, edge=0.035, **kw):
    """biconvex lens centred at (x, y): width w, centre thickness t"""
    u = np.linspace(-1, 1, 61); sag = edge/2 + (t - edge)/2*(1 - u*u)
    ax.add_patch(Polygon(np.c_[np.r_[x + u*w/2, x + u[::-1]*w/2], np.r_[y + sag, y - sag[::-1]]], closed=True, **kw))

def box(ax, x, y, w, h, text, **kw):
    """rounded box with a centred label"""
    ax.add_patch(FancyBboxPatch((x - w/2 + 0.04, y - h/2 + 0.04), w - 0.08, h - 0.08, boxstyle='round,pad=0.04,rounding_size=0.07', **kw))
    ax.text(x, y, text, ha='center', va='center', fontsize=SMALL, zorder=9)

def optical_path(ax):
    """inverted confocal microscope with a transmitted-light detector"""
    ax.set_xlim(-1.80, 1.76); ax.set_ylim(-0.02, 6.56); ax.set_aspect('equal'); ax.axis('off')
    part = dict(fc='0.90', ec='0.25', lw=0.7, zorder=5); glass = dict(fc=C_LENS, ec='0.25', lw=0.7, zorder=5)
    exc = dict(fc=C_EXC, ec='none', alpha=0.50, zorder=2); flu = dict(fc=C_FLU, ec='none', alpha=0.90, zorder=3)
    yF, be, bf = 4.80, 0.13, 0.062                                                                # focus height, half-widths of the two beams
    # sample: cover glass, oil layer, water droplet, immersion medium
    ax.add_patch(Rectangle((-1.62, 4.10), 3.24, 0.10, fc=C_GLASS, ec='0.35', lw=0.6, zorder=1))
    ax.add_patch(Rectangle((-1.62, 4.20), 3.24, 1.16, fc=C_OIL, ec='none', zorder=0))
    ax.add_patch(Circle((0, yF), 0.43, fc=C_WATER, ec='#2B6CB0', lw=0.9, zorder=1))
    ax.add_patch(Polygon([(-0.25, 3.95), (0.25, 3.95), (0.36, 4.10), (-0.36, 4.10)], closed=True, fc='#E6F0FA', ec='none', zorder=0))
    # excitation: laser, dichroic mirror, objective, focus, condenser, transmitted-light detector
    ax.add_patch(Polygon([(-0.90, 2.05 - be), (-be, 2.05 - be), (be, 2.05 + be), (-0.90, 2.05 + be)], closed=True, **exc))
    ax.add_patch(Polygon([(-be, 2.05 - be), (be, 2.05 + be), (be, 3.10), (-be, 3.10)], closed=True, **exc))
    ax.add_patch(Polygon([(-0.21, 3.95), (0.21, 3.95), (0, yF)], closed=True, **exc))
    ax.add_patch(Polygon([(0, yF), (0.42, 5.74), (-0.42, 5.74)], closed=True, **exc))
    ax.add_patch(Polygon([(-0.42, 5.74), (0.42, 5.74), (0.10, 6.08), (-0.10, 6.08)], closed=True, **exc))
    ax.add_patch(Polygon([(-0.62, 2.05 - 0.10), (-0.62, 2.05 + 0.10), (-0.46, 2.05)], closed=True, fc='#4F7A0A', ec='none', zorder=4))
    # fluorescence: focus, objective, dichroic mirror, filter, lens, pinhole, detector
    ax.add_patch(Polygon([(-0.10, 3.95), (0.10, 3.95), (0, yF)], closed=True, **flu))
    ax.add_patch(Polygon([(-bf, 3.10), (bf, 3.10), (bf, 1.30), (-bf, 1.30)], closed=True, **flu))
    ax.add_patch(Polygon([(-bf, 1.30), (bf, 1.30), (0, 0.86)], closed=True, **flu))
    ax.add_patch(Polygon([(0, 0.86), (0.08, 0.48), (-0.08, 0.48)], closed=True, **flu))
    ax.add_patch(Polygon([(-0.12, 1.555), (0.12, 1.555), (0, 1.425)], closed=True, fc='#B03A00', ec='none', zorder=4))
    # components
    box(ax, 0, 6.26, 0.84, 0.38, 'TD', **part)
    lens(ax, 0, 5.74, 1.04, 0.17, **glass); ax.text(0.64, 5.74, 'condenser', va='center', ha='left', fontsize=SMALL)
    ax.add_patch(Polygon([(-0.46, 3.05), (0.46, 3.05), (0.46, 3.58), (0.25, 3.95), (-0.25, 3.95), (-0.46, 3.58)], closed=True, **part))
    ax.add_patch(Rectangle((-0.46, 3.15), 0.92, 0.11, fc='0.70', ec='0.25', lw=0.5, zorder=6))
    lens(ax, 0, 3.895, 0.40, 0.085, fc=C_LENS, ec='0.25', lw=0.5, zorder=6); ax.text(0.58, 3.42, 'objective', va='center', ha='left', fontsize=SMALL)
    box(ax, 0, 2.66, 1.06, 0.36, 'scanner', fc='white', ec='0.25', lw=0.7, zorder=5)
    c, s = 0.36/np.sqrt(2), 0.022/np.sqrt(2)
    ax.add_patch(Polygon([(-c + s, 2.05 - c - s), (c + s, 2.05 + c - s), (c - s, 2.05 + c + s), (-c - s, 2.05 - c + s)], closed=True, fc='#AFC3DB', ec='0.25', lw=0.6, zorder=5))
    ax.text(0.40, 1.99, 'dichroic', va='center', ha='left', fontsize=SMALL)
    box(ax, -1.33, 2.05, 0.90, 0.38, '561 nm', **part)
    ax.add_patch(Rectangle((-0.34, 1.60), 0.68, 0.06, fc='#F6C6A8', ec='0.25', lw=0.6, zorder=5)); ax.text(0.44, 1.63, 'filter', va='center', ha='left', fontsize=SMALL)
    lens(ax, 0, 1.30, 0.70, 0.14, **glass)
    for x0, x1 in ((-0.36, -0.05), (0.05, 0.36)): ax.plot([x0, x1], [0.86, 0.86], color='0.15', lw=2.0, solid_capstyle='butt', zorder=6)
    ax.text(0.46, 0.86, 'pinhole', va='center', ha='left', fontsize=SMALL)
    box(ax, 0, 0.29, 0.84, 0.38, 'PMT', **part)
    # media
    ax.text(-1.54, 5.16, 'oil, $n_o$', va='center', ha='left', fontsize=SMALL)
    ax.plot([0.45, 0.60], [yF, yF], color='0.3', lw=0.6, zorder=4); ax.text(0.64, yF, 'water, $n_d$', va='center', ha='left', fontsize=SMALL)
    ax.text(-1.54, 3.94, 'glass', va='center', ha='left', fontsize=SMALL); ax.text(0.46, 3.96, '$n_i$', va='center', ha='left', fontsize=SMALL)

def make_figure():
    style(); d, t = load(); maps = d['maps']
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN)); top = 0.925; letter = dict(fontsize=BASE + 1, fontweight='bold', va='bottom', ha='left')
    # ---- (a) optical path
    ax = fig.add_axes([0.004, 0.025, 0.268, 0.895]); optical_path(ax); fig.text(0.006, top, '(a)', **letter)
    # ---- (b) images; scale bars sit below the images
    x0, w, gx = 0.335, 0.117, 0.006; h = w*WIDTH_IN/HEIGHT_IN; pitch = h + 0.058; ytop = 0.888; th = np.linspace(0, 2*np.pi, 300)
    fig.text(x0 - 0.052, top, '(b)', **letter)
    for r, (grp, i, bar) in enumerate(ROWS):
        m = maps[i]; half = m['half_um']; RT = m['RT']; yb = ytop - h - r*pitch; axs = []
        for c in range(3):
            a = fig.add_axes([x0 + c*(w + gx), yb, w, h]); a.set_xticks([]); a.set_yticks([]); a.set_facecolor('k'); axs.append(a)
            for s in a.spines.values(): s.set_visible(False)
        imF = smooth(m['imF'], SMOOTH_PX) if SMOOTH_PX > 0 else m['imF']; imT = smooth(m['imT'], SMOOTH_PX) if SMOOTH_PX > 0 else m['imT']
        axs[0].imshow(imF, origin='lower', cmap='gray', vmin=0, vmax=1.0, extent=[-half, half, -half, half], interpolation='nearest')
        axs[1].imshow(imT, origin='lower', cmap='gray', vmin=0.15, vmax=1.7, extent=[-half, half, -half, half], interpolation='nearest')
        axs[0].plot(RT*np.cos(th), RT*np.sin(th), color=C_RT, lw=1.0, ls=(0, (4, 2.5)))
        for a in axs[:2]: a.set_xlim(-half, half); a.set_ylim(-half, half)
        # side view: section through the tracked droplet axis, averaged over a thin slab in y (stored in figdata.pkl); height multiplied by n_oil / n_immersion
        sv = m['side']; s = N_OIL/N_IMM[grp]; z = (np.asarray(sv['z'], float) - m['zlo'])*s; xs_ = np.asarray(sv['x'], float); sec = smooth(np.nan_to_num(np.asarray(sv['sec'], float)), SIDE_SMOOTH_PX, axes=(1,))
        dx = xs_[1] - xs_[0]; dz = z[1] - z[0]
        axs[2].imshow(sec, origin='lower', cmap='gray', vmin=0, vmax=SIDE_VMAX, extent=[xs_[0] - dx/2, xs_[-1] + dx/2, z[0] - dz/2, z[-1] + dz/2], aspect='equal', interpolation='bilinear')
        axs[2].plot(RT*np.cos(th), RT + RT*np.sin(th), color=C_RT, lw=1.0, ls=(0, (4, 2.5))); axs[2].set_xlim(-half, half); axs[2].set_ylim(RT - half, RT + half)
        Lb = bar/(2*half)*w; ys = yb - 0.026
        fig.add_artist(Line2D([x0, x0 + Lb], [ys, ys], color='k', lw=2.0, solid_capstyle='butt')); fig.text(x0 + Lb + 0.008, ys, '%d \u00b5m' % bar, fontsize=SMALL, va='center', ha='left')
        axs[0].set_ylabel(LABELS[grp], fontsize=BASE, labelpad=3)
        if r == 0:
            for a, ttl in zip(axs, ('fluorescence', 'transmitted', 'side view')): a.set_title(ttl, fontsize=BASE, pad=3, loc='center')
    xs = x0 + 2*(w + gx); fig.add_artist(Line2D([xs, xs + 0.036], [ys, ys], color=C_RT, lw=1.3, ls=(0, (4, 2.5)))); fig.text(xs + 0.044, ys, 'radius $R_T$', fontsize=SMALL, va='center', ha='left')
    # ---- (c) fluorescence radius against transmitted-light radius
    wc = 0.205; hc = wc*WIDTH_IN/HEIGHT_IN; ax = fig.add_axes([0.785, ytop - hc, wc, hc]); fig.text(0.785 - 0.068, top, '(c)', **letter)
    xx = np.array([3.0, 160.0]); ax.plot(xx, xx, color='0.5', lw=0.9, ls=(0, (4, 3)), zorder=1); ax.plot(xx, RATIO*xx, color='k', lw=1.1, zorder=2)
    for g in ('10X', '20X', '40XWI', '100X'):
        sel = t['grp'] == g; ax.plot(t['R_TD'][sel], t['R_F'][sel], MARKERS[g], ms=4.4, color=COLORS[g], mec='w', mew=0.4, label=LABELS[g], zorder=3)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(3, 160); ax.set_ylim(3, 160); ax.set_aspect('equal')
    for axis in (ax.xaxis, ax.yaxis): axis.set_ticks([5, 20, 100]); axis.set_ticklabels(['5', '20', '100']); axis.set_ticks([], minor=True)
    ax.set_xlabel('$R_T$ (\u00b5m)'); ax.set_ylabel('$R_F$ (\u00b5m)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.36), ncol=2, handletextpad=0.2, columnspacing=1.2, labelspacing=0.35, borderaxespad=0.0, title='objective', title_fontsize=SMALL)
    ax.text(140, 6.0, '$R_F$ = %.2f $R_T$' % RATIO, fontsize=SMALL, ha='right', va='center')
    return fig

def main():
    fig = make_figure(); out = os.path.join(HERE, 'fig1.png'); fig.savefig(out, dpi=DPI); print('saved', out)

if __name__ == '__main__':
    main()
