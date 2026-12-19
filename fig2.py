#!/usr/bin/env python3
"""
Figure 2. (a) Rays at the droplet. (b) Simulated section with the closed-form limit and far-surface images.
(c) Apparent width, height and volume against the index ratio: closed forms, ray model and measurement.

Run:   python fig2.py        (needs numpy and matplotlib; reads data/figdata.pkl and data/droplets.csv; writes fig2.png)
"""
import os, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc, FancyArrowPatch

# ------------------------------------------------------------------ parameters to adjust
FONT = 'Arial'
BASE, SMALL = 9, 8
WIDTH_IN, HEIGHT_IN, DPI = 6.69, 2.70, 500
RAYS_B = (0.30, 0.76, -0.95)       # lateral positions of the three rays in panel a (units of R); the last one is beyond the limit
C_EXC, C_TIR = '#5B9A0B', '#D55E00'
C_T, C_S = '#E69F00', '#56B4E9'
C_W, C_H, C_V = 'k', '#0072B2', '#D55E00'   # width, height, volume
Q_STAR = 2.0/3.0                   # tangential compression at the half-maximum radius
V_EXP = 3.4                        # exponent of the volume law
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

# closed forms (lengths in units of R, z from the droplet centre)
def z_T(b, m): ca = np.sqrt(1 - b*b); cb = np.sqrt(1 - (b/m)**2); return -ca + ca*ca/(ca - 0.5*m*cb)
def z_S(b, m): ca = np.sqrt(1 - b*b); cb = np.sqrt(1 - (b/m)**2); return -ca + 1.0/(ca - m*cb + 0.5*m/np.maximum(cb, 1e-12))
def width_law(m, q=Q_STAR): return m*np.sqrt((1 - q*q)/(1 - q*q*m*m))
def height_law(m): return 1.0/(2 - m)
def volume_law(m): return m**V_EXP

def trace(b, m):
    """vertical ray at lateral position b: points along the path and whether it is totally reflected"""
    P1 = np.array([b, -np.sqrt(1 - b*b)]); d = np.array([0.0, 1.0]); ci = -d @ P1; s2 = (1 - ci*ci)/m**2
    if s2 >= 1: return [np.array([b, -1.72]), P1, P1 + 0.75*(d + 2*ci*P1)], True
    ct = np.sqrt(1 - s2); d1 = d/m + (ci/m - ct)*P1; P2 = P1 + (-2*P1 @ d1)*d1; ci2 = d1 @ P2; ct2 = np.sqrt(1 - m*m*(1 - ci2*ci2)); d2 = m*d1 + (ct2 - m*ci2)*P2
    return [np.array([b, -1.72]), P1, P2, P2 + 0.42*d2], False

def panel_rays(ax, m):
    ax.set_xlim(-1.46, 1.46); ax.set_ylim(-1.78, 1.46); ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(plt.Rectangle((-1.46, -1.78), 2.92, 3.24, fc='#FFF4CC', ec='none', zorder=0))
    ax.add_patch(Circle((0, 0), 1.0, fc='#CFE3F7', ec='#2B6CB0', lw=1.0, zorder=1))
    ax.plot([0, 0], [-1.72, 1.40], color='0.45', lw=0.7, ls=(0, (6, 2, 1, 2)), zorder=2)
    for b in RAYS_B:
        pts, tir = trace(b, m); pts = np.array(pts); col = C_TIR if tir else C_EXC
        ax.plot(pts[:-1, 0], pts[:-1, 1], color=col, lw=1.3, zorder=4, solid_capstyle='round')
        ax.add_patch(FancyArrowPatch(tuple(pts[-2]), tuple(pts[-1]), arrowstyle='-|>', mutation_scale=7, color=col, lw=1.3, shrinkA=0, shrinkB=0, zorder=4))
        if not tir: ax.plot([b, b], [pts[1, 1], pts[1, 1] + 0.80], color='0.45', lw=0.7, ls=(0, (3, 2)), zorder=3)
    # limit of total reflection, drawn on the side of the totally reflected ray
    sg = -1.0 if RAYS_B[-1] < 0 else 1.0; zc = np.sqrt(1 - m*m)
    ax.plot([sg*m, sg*m], [-1.72, -zc], color='0.2', lw=1.0, ls=':', zorder=3); ax.text(sg*m - sg*0.07, -1.66, '$mR$', ha='left' if sg < 0 else 'right', va='bottom', fontsize=BASE)
    # angles of incidence and refraction for the second ray
    b = RAYS_B[1]; P1 = np.array([b, -np.sqrt(1 - b*b)]); al = np.degrees(np.arcsin(b)); be = np.degrees(np.arcsin(b/m))
    ax.plot([P1[0] - 0.55*P1[0], P1[0] + 0.50*P1[0]], [P1[1] - 0.55*P1[1], P1[1] + 0.50*P1[1]], color='0.3', lw=0.6, zorder=3)
    a_out = np.degrees(np.arctan2(P1[1], P1[0])) % 360; a_in = (a_out + 180) % 360; a_ref = 90 - (be - al)
    ax.add_patch(Arc(tuple(P1), 0.66, 0.66, theta1=270, theta2=a_out, color='k', lw=0.7, zorder=5)); am = np.radians(0.5*(270 + a_out)); ax.text(P1[0] + 0.46*np.cos(am), P1[1] + 0.46*np.sin(am), r'$\alpha$', ha='center', va='center', fontsize=BASE)
    ax.add_patch(Arc(tuple(P1), 0.60, 0.60, theta1=a_ref, theta2=a_in, color='k', lw=0.7, zorder=5)); bm = np.radians(0.5*(a_ref + a_in)); ax.text(P1[0] + 0.43*np.cos(bm), P1[1] + 0.43*np.sin(bm), r'$\beta$', ha='center', va='center', fontsize=BASE)
    ax.annotate('', xy=(b, -1.50), xytext=(0, -1.50), arrowprops=dict(arrowstyle='<->', color='k', lw=0.7, shrinkA=0, shrinkB=0)); ax.text(0.5*b, -1.47, '$b$', ha='center', va='bottom', fontsize=BASE)
    ax.plot([0, np.cos(np.radians(140))], [0, np.sin(np.radians(140))], color='0.3', lw=0.6, zorder=3); ax.text(-0.36, 0.44, '$R$', ha='center', va='bottom', fontsize=BASE)
    ax.text(-1.36, 1.18, '$n_o$', ha='left', va='bottom', fontsize=BASE); ax.text(-0.38, -0.40, '$n_d$', ha='center', va='center', fontsize=BASE)

def make_figure():
    style(); d, t = load(); mod = d['model']; m0 = mod['m']
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH_IN, HEIGHT_IN), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.12], wspace=0.30, left=0.012, right=0.985, bottom=0.165, top=0.885))
    # (a) rays
    panel_rays(axs[0], m0)
    # (b) simulated section and closed-form landmarks
    ax = axs[1]; M = mod['map_matched']; x, z, S = M['x'], M['z'], M['S']; S = S/S[np.argmin(abs(z)), 0]; full = np.concatenate([S[:, :0:-1], S], axis=1); dx = x[1] - x[0]; dz = z[1] - z[0]
    ax.set_facecolor('k'); ax.imshow(full, origin='lower', cmap='gray', vmin=0, vmax=1.05, extent=[-x[-1] - dx/2, x[-1] + dx/2, z[0] - dz/2, z[-1] + dz/2], aspect='equal', interpolation='bilinear')
    th = np.linspace(0, 2*np.pi, 400); ax.plot(np.cos(th), np.sin(th), color='w', lw=0.9, ls=(0, (4, 3)), label='true surface')
    zc = np.sqrt(1 - m0**2); bb = np.linspace(0, m0*0.99995, 600)
    for sgn in (-1, 1):
        ax.plot([sgn*m0, sgn*m0], [-zc, zc], color='w', lw=1.0, ls=':', label='limit $mR$' if sgn == 1 else None)
        ax.plot(sgn*bb, z_T(bb, m0), color=C_T, lw=1.3, label='T image' if sgn == 1 else None)
        ax.plot(sgn*bb, z_S(bb, m0), color=C_S, lw=1.3, label='S image' if sgn == 1 else None)
    ax.set_xlim(-1.36, 1.36); ax.set_ylim(-1.72, 1.14); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_xlabel('$x/R$'); ax.set_ylabel('$z/R$', labelpad=1)
    h_, l_ = ax.get_legend_handles_labels(); order = [l_.index(k) for k in ('true surface', 'limit $mR$', 'T image', 'S image')]
    lg = ax.legend([h_[i] for i in order], [l_[i] for i in order], loc='lower center', ncol=2, handlelength=1.4, columnspacing=0.9, labelspacing=0.25, borderaxespad=0.25, handletextpad=0.5)
    for tx in lg.get_texts(): tx.set_color('w')
    # (c) laws against the index ratio
    ax = axs[2]; mm = np.linspace(0.78, 1.0, 200); sw = np.array(mod['sweep_m'])
    for f, col, k, mk, lab, yoff in ((height_law, C_H, 2, 's', 'height', 0.03), (width_law, C_W, 1, 'o', 'width', -0.065), (volume_law, C_V, 3, '^', 'volume', -0.085)):
        ax.plot(mm, f(mm), color=col, lw=1.2, zorder=2); ax.plot(sw[:, 0], sw[:, k], mk, ms=4.0, mfc='w', mec=col, mew=0.9, zorder=5)
        ax.text(0.845, f(0.845) + yoff, lab, color=col, fontsize=SMALL, ha='center', va='center')
    ax.errorbar([m0], [np.mean(t['RF_over_RTD'])], yerr=[np.std(t['RF_over_RTD'], ddof=1)], fmt='o', ms=7.0, mfc=C_W, mec='w', mew=0.4, ecolor=C_W, elinewidth=0.9, capsize=2, zorder=4)
    ax.errorbar([m0], [np.mean(t['V_ratio'])], yerr=[np.std(t['V_ratio'], ddof=1)], fmt='^', ms=7.0, mfc=C_V, mec='w', mew=0.4, ecolor=C_V, elinewidth=0.9, capsize=2, zorder=4)
    ax.plot([], [], color='0.3', lw=1.2, label='Eqs. (3)–(5)'); ax.plot([], [], 'o', ms=4.0, mfc='w', mec='0.3', mew=0.9, label='ray model'); ax.plot([], [], 'o', ms=7.0, color='0.3', mec='w', mew=0.4, label='measured')
    ax.legend(loc='lower right', handlelength=1.4, labelspacing=0.3, borderaxespad=0.2)
    ax.set_xlim(0.78, 1.0); ax.set_ylim(0.38, 1.02); ax.set_xticks([0.8, 0.9, 1.0]); ax.set_yticks([0.4, 0.6, 0.8, 1.0]); ax.set_xlabel('index ratio $m$'); ax.set_ylabel('apparent / true')
    fig.canvas.draw()
    for a_, L_, dx_ in zip(axs, ('(a)', '(b)', '(c)'), (0.0, -0.055, -0.07)): fig.text(a_.get_position().x0 + dx_, 0.93, L_, fontsize=BASE + 1, fontweight='bold', va='bottom', ha='left')
    return fig

def main():
    fig = make_figure(); out = os.path.join(HERE, 'fig2.png'); fig.savefig(out, dpi=DPI); print('saved', out)

if __name__ == '__main__':
    main()
