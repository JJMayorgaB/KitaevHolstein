# -*- coding: utf-8 -*-
"""
FIGURAS del estudio de cavidades desintonizadas, δω = (ω1 − ω2)/2 ≠ 0 (corre en el PC). Solo lee los
.txt que se copian de keldysh: data/maps/, data/cuts/ y data/checks/.

  A  recursos de |Cat_±> (análoga a la Fig. 5): filas δω/ω0 = 0, 0.1, 0.5, 0.9; columnas S, δ1, δ2 en el
     plano (θ, Λ/√2) y el corte en Λ/√2 = 3 (S a la izquierda; δ1, δ2 a la derecha; δω = 0 discontinuo)
  B  <B†B> del estado base (mapas, escala log) y corte en θ = π/4 de <B†B>/(δω/ω0)² contra la cota
     perturbativa sin²2θ·m(δω = 0)
  C  negatividad total de dos modos: mapas de δ_W(δω) − δ_W(0) y corte en θ = π/4 de δ_W
  D  cortes de la Wigner de dos modos de |Cat_+> en Λ/√2 = 3, θ = π/4: W(x1, 0, x2, 0) (lóbulos)
     y W(0, p1, 0, p2) (franjas), una columna por δω
  E  testigo de paridad <X1 X2> recentrado del estado base en el plano (θ, Δ/t) de la Fig. 3(b), una
     columna por δω; contorno δE = 0 y, en gris, los puntos donde su signo no coincide con la paridad

Uso:  python plot_delta_omega.py              todas (A–E), |Cat_+>
      python plot_delta_omega.py A C          solo esas
      python plot_delta_omega.py A C -1       |Cat_−> (A y C)
Las figuras (.png y .pdf) se guardan en delta_omega/figures/ (con DO_TEST=1 lee data_test/).
"""

import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LogNorm, TwoSlopeNorm, ListedColormap
from matplotlib.lines import Line2D

warnings.filterwarnings('ignore')

USETEX = os.environ.get('PLOT_NO_TEX', '0') != '1'
plt.rcParams.update({
    'text.usetex': USETEX,
    'text.latex.preamble': r'\usepackage{amsmath}\usepackage[utf8]{inputenc}',
    'font.family': 'serif',
    'font.serif': ['Computer Modern'] if USETEX else ['DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'font.size': 22,
    'axes.labelsize': 22,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 16,
    'axes.linewidth': 1.0,
    'figure.facecolor': 'white',
})

#  PARÁMETROS
SQ2       = np.sqrt(2.0)
HERE      = os.path.dirname(os.path.abspath(__file__))
DATA      = os.path.join(HERE, 'data_test' if os.environ.get('DO_TEST', '0') == '1' else 'data')
MAPS      = os.path.join(DATA, 'maps')
X12DIR    = os.path.join(MAPS, 'x1x2')
CUTS      = os.path.join(DATA, 'cuts')
OUT       = os.path.join(HERE, 'figures')
REF_NEG   = os.path.join(os.path.dirname(HERE), 'Figures', 'cat', 'data', 'cat_PAPS', 'negativity_exact_cv1.0.txt')
CMAP      = 'inferno'
LW        = 1.4
LETTER_FS = 24
CUT_A     = 3.0                       # corte de la figura A en Λ/√2
DW_COL    = {0.0: 'black', 0.1: '#E69F00', 0.5: '#2CA02C', 0.9: '#C51B7D'}
C1        = plt.cm.seismic(0.88)      # δ1 (rojo), como la Fig. 5
C2        = plt.cm.seismic(0.12)      # δ2 (azul)
TH_POS    = [0.0, 0.25*np.pi, 0.5*np.pi]
LETTERS   = [f'({c})' for c in 'abcdefghijklmnopqrstuvwxyz']
PW, PH    = 4.0, 4.0                  # tamaño (in) de cada mapa


#  LECTURA
def dw_list():
    if not os.path.isdir(MAPS):
        return []
    return sorted(float(d[2:]) for d in os.listdir(MAPS) if d.startswith('dw'))


def has(*paths):
    miss = [p for p in paths if not os.path.exists(p)]
    for p in miss:
        print(f'  falta {os.path.relpath(p, HERE)}')
    return not miss


def mpath(dw, name):
    return os.path.join(MAPS, f'dw{dw:.2f}', f'{name}.txt')


def mload(dw, name):
    return np.loadtxt(mpath(dw, name))


def coords():
    return np.loadtxt(os.path.join(MAPS, 'coord_Lam.txt'))/SQ2, np.loadtxt(os.path.join(MAPS, 'coord_theta.txt'))


def idx(arr, val):
    return int(np.argmin(np.abs(arr - val)))


#  ESTILO
def dw_label(dw):
    return rf'$\delta\omega/\omega_0 = {dw:g}$'


def ticks(ax, color='black', size=5, width=1.5):
    ax.tick_params(axis='both', direction='in', bottom=True, top=True, left=True, right=True,
                   color=color, size=size, width=width)


def letter(ax, k, color='black', x=0.05, y=0.95, ha='left', va='top'):
    ax.text(x, y, LETTERS[k], transform=ax.transAxes, ha=ha, va=va, color=color, fontsize=LETTER_FS)


def f1(v, _):
    return rf'${v:.1f}$'


def th_axis(ax, first, labels=True):
    ax.set_xticks(TH_POS)
    if labels:
        ax.set_xticklabels([r'$0$' if first else '', r'$\pi/4$', r'$\pi/2$'])
        ax.set_xlabel(r'$\theta$')
    else:
        ax.set_xticklabels([])


def map_axes(ax, th, y, Z, first_col, last_row, tick_color='white', **kw):
    im = ax.pcolormesh(th, y, Z, shading='nearest', rasterized=True, **kw)
    ax.set_xlim(th[0], th[-1])
    ax.set_ylim(y[0], y[-1])
    th_axis(ax, first_col, last_row)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels([r'$1$', r'$2$', r'$3$', r'$4$'] if first_col else [])
    if first_col:
        ax.set_ylabel(r'$\Lambda/\sqrt{2}$')
    ticks(ax, color=tick_color, size=6, width=1.5)
    return im


def sci_formatter(vmax):
    """Una cifra decimal en unidades de 10^e; devuelve (formatter, e)."""
    e = int(np.floor(np.log10(vmax))) if vmax > 0 else 0
    return ticker.FuncFormatter(lambda v, _: rf'${v/10.0**e:.1f}$'), e


def vcbar(fig, cax, im, label, vmax=None, symmetric=False):
    """Colorbar vertical; con vmax, ticks con una cifra decimal y ×10^e encima de la barra."""
    cb = fig.colorbar(im, cax=cax)
    cax.tick_params(direction='in', labelsize=16)
    cb.set_label(label, labelpad=10)
    if vmax is not None:
        cb.locator = ticker.MaxNLocator(5, symmetric=symmetric)
        fmt, e = sci_formatter(vmax)
        cb.formatter = fmt
        cb.update_ticks()
        if e != 0:
            cax.annotate(rf'$\times 10^{{{e}}}$', (0.0, 1.0), xycoords='axes fraction', xytext=(0, 6),
                         textcoords='offset points', ha='left', va='bottom', fontsize=16)
    return cb


def right_axis(ax):
    """Panel de corte junto a una colorbar: etiqueta y números del eje y a la derecha."""
    ticks(ax)
    ax.yaxis.set_label_position('right')
    ax.tick_params(axis='y', labelleft=False, labelright=True)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'  -> figures/{name}.png (+ .pdf)')


def row_layout(n_maps):
    """Fila de n_maps mapas + colorbar vertical + separación + panel de corte."""
    wr = [1]*n_maps + [0.06, 0.42, 1.2]
    fig = plt.figure(figsize=(PW*(n_maps + 1.68) + 0.6, PH + 0.6))
    gs = fig.add_gridspec(1, len(wr), width_ratios=wr, wspace=0.08)
    axs = [fig.add_subplot(gs[0, i]) for i in range(n_maps)]
    return fig, axs, fig.add_subplot(gs[0, n_maps]), fig.add_subplot(gs[0, n_maps + 2])


# ══════════════════════════════════════════════════════════════════
#  A: S, δ1, δ2 y corte en Λ/√2 = 3
# ══════════════════════════════════════════════════════════════════
def fig_A(sign):
    dws = dw_list()
    need = [mpath(dw, f'{k}_sign{sign:+d}') for dw in dws for k in ('S', 'd1', 'd2')]
    if not dws or not has(*need):
        print('A: faltan datos (do_resources.py), se omite')
        return
    y, th = coords()
    M = {(dw, k): mload(dw, f'{k}_sign{sign:+d}') for dw in dws for k in ('S', 'd1', 'd2')}
    vS = max(1.0, max(M[(dw, 'S')].max() for dw in dws))
    vd = max(M[(dw, k)].max() for dw in dws for k in ('d1', 'd2'))
    iC = idx(y, CUT_A)
    nr = len(dws)
    fig = plt.figure(figsize=(PW*4.7, PH*nr + 1.2))
    gs = fig.add_gridspec(nr, 5, width_ratios=[1, 1, 1, 0.45, 1.2], wspace=0.08, hspace=0.08)
    k = 0
    for r, dw in enumerate(dws):
        last = r == nr - 1
        for c, key in enumerate(('S', 'd1', 'd2')):
            ax = fig.add_subplot(gs[r, c])
            im = map_axes(ax, th, y, M[(dw, key)], c == 0, last, cmap=CMAP, vmin=0.0,
                          vmax=vS if key == 'S' else vd)
            ax.axhline(y[iC], color='white', ls='--', lw=LW)
            letter(ax, k, color='white')
            k += 1
            if r == 0:                                   # colorbar horizontal sobre la primera fila
                cax = ax.inset_axes([0.06, 1.07, 0.88, 0.055])
                cb = fig.colorbar(im, cax=cax, orientation='horizontal')
                cax.xaxis.set_ticks_position('top')
                cax.xaxis.set_label_position('top')
                cb.set_label({'S': r'$S$', 'd1': r'$\mathcal{V}_1$', 'd2': r'$\mathcal{V}_2$'}[key], labelpad=8)
                cb.locator = ticker.FixedLocator([0.0, 0.5, 1.0]) if key == 'S' else ticker.MultipleLocator(0.1)
                cb.formatter = ticker.FuncFormatter(f1)
                cb.update_ticks()
                cax.tick_params(direction='in', labelsize=16)
            if c == 0:
                ax.annotate(dw_label(dw), (-0.38, 0.5), xycoords='axes fraction', rotation=90,
                            ha='center', va='center', fontsize=20)
        # corte en Λ/√2 = 3: S a la izquierda, δ1 y δ2 a la derecha; δω = 0 discontinuo
        ax = fig.add_subplot(gs[r, 4])
        axr = ax.twinx()
        curves = [(dw, '-')] + ([(0.0, '--')] if dw != 0.0 and 0.0 in dws else [])
        for d, ls in curves:
            ax.plot(th, M[(d, 'S')][iC], ls, color='black', lw=LW)
            axr.plot(th, M[(d, 'd1')][iC], ls, color=C1, lw=LW)
            axr.plot(th, M[(d, 'd2')][iC], ls, color=C2, lw=LW)
        ax.set_xlim(th[0], th[-1])
        ax.set_ylim(0.0, 1.45*vS)
        axr.set_ylim(0.0, 1.45*vd)
        th_axis(ax, True, last)
        ax.yaxis.set_major_locator(ticker.FixedLocator([0.0, 0.5, 1.0]))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(f1))
        axr.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
        axr.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: '' if abs(v) < 1e-9 else rf'${v:.1f}$'))
        ax.set_ylabel(r'$S$', labelpad=4)
        axr.set_ylabel(r'$\mathcal{V}_{1,2}$', labelpad=6)
        ax.tick_params(axis='both', direction='in', top=True, size=5, width=1.5)
        axr.tick_params(axis='y', direction='in', size=5, width=1.5)
        letter(ax, k, x=0.04, y=0.96)
        k += 1
        if r == 0:
            ax.set_title(rf'$\Lambda/\sqrt{{2}} = {y[iC]:g}$', fontsize=20, pad=10)
            ax.legend(handles=[Line2D([], [], color='black', lw=LW, label=r'$S$'),
                               Line2D([], [], color=C1, lw=LW, label=r'$\mathcal{V}_1$'),
                               Line2D([], [], color=C2, lw=LW, label=r'$\mathcal{V}_2$')],
                      loc='upper right', ncol=3, frameon=False, handlelength=1.2, columnspacing=0.8,
                      handletextpad=0.3)
        elif r == 1:
            ax.legend(handles=[Line2D([], [], color='gray', lw=LW, label=r'$\delta\omega$'),
                               Line2D([], [], color='gray', lw=LW, ls='--', label=r'$\delta\omega = 0$')],
                      loc='upper right', ncol=2, frameon=False, handlelength=1.6, columnspacing=0.8,
                      handletextpad=0.3)
    save(fig, f'fig_A_resources_sign{sign:+d}')


# ══════════════════════════════════════════════════════════════════
#  B: <B†B> del estado base
# ══════════════════════════════════════════════════════════════════
def fig_B():
    dws = [d for d in dw_list() if d > 0]
    if not dws or not has(*[mpath(dw, 'BB_gs') for dw in dws], mpath(0.0, 'm')):
        print('B: faltan datos (do_states.py), se omite')
        return
    y, th = coords()
    BB = {dw: np.clip(mload(dw, 'BB_gs'), 0.0, None) for dw in dws}
    m0 = mload(0.0, 'm')
    vmax = max(B.max() for B in BB.values())
    vmin = max(vmax*1e-8, min(B[B > 0].min() for B in BB.values()))
    norm = LogNorm(vmin=10.0**np.floor(np.log10(vmin)), vmax=10.0**np.ceil(np.log10(vmax)))
    fig, axs, cax, axc = row_layout(len(dws))
    for i, dw in enumerate(dws):
        im = map_axes(axs[i], th, y, np.where(BB[dw] > 0, BB[dw], norm.vmin), i == 0, True, cmap=CMAP, norm=norm)
        letter(axs[i], i, color='white')
        axs[i].set_title(dw_label(dw), fontsize=20, pad=8)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r'$\langle\hat B^\dagger\hat B\rangle$', labelpad=8)
    cax.tick_params(direction='in', labelsize=16)
    j = idx(th, 0.25*np.pi)
    for dw in dws:
        axc.semilogy(y, BB[dw][:, j]/dw**2, '-', color=DW_COL.get(dw, 'gray'), lw=LW, label=dw_label(dw))
    axc.semilogy(y, np.sin(2*th[j])**2*m0[:, j], '--', color='black', lw=LW,
                 label=r'$\sin^2 2\theta\; m\,(\delta\omega = 0)$')
    axc.set_xlim(y[0], y[-1])
    axc.set_xticks([1, 2, 3, 4])
    axc.set_xlabel(r'$\Lambda/\sqrt{2}$')
    axc.set_ylabel(r'$\langle\hat B^\dagger\hat B\rangle/(\delta\omega/\omega_0)^2$')
    right_axis(axc)
    axc.legend(loc='lower center', frameon=False, fontsize=14, handlelength=1.6)
    axc.set_title(r'$\theta = \pi/4$', fontsize=20, pad=8)
    letter(axc, len(dws), x=0.95, y=0.95, ha='right')
    save(fig, 'fig_B_BB')


# ══════════════════════════════════════════════════════════════════
#  C: negatividad total de dos modos
# ══════════════════════════════════════════════════════════════════
def fig_C(sign):
    dws = dw_list()
    if 0.0 not in dws or not has(*[mpath(dw, f'dW4_sign{sign:+d}') for dw in dws]):
        print('C: faltan datos (do_wigner4d.py), se omite')
        return
    y, th = coords()
    D = {dw: mload(dw, f'dW4_sign{sign:+d}') for dw in dws}
    dd = {dw: D[dw] - D[0.0] for dw in dws if dw > 0}
    vmax = max(np.abs(v).max() for v in dd.values())
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    fig, axs, cax, axc = row_layout(len(dd))
    for i, dw in enumerate(dd):
        im = map_axes(axs[i], th, y, dd[dw], i == 0, True, tick_color='black', cmap='RdBu_r', norm=norm)
        letter(axs[i], i)
        axs[i].set_title(dw_label(dw), fontsize=20, pad=8)
    vcbar(fig, cax, im, r'$\mathcal{V}_W(\delta\omega) - \mathcal{V}_W(0)$', vmax=vmax, symmetric=True)
    j = idx(th, 0.25*np.pi)
    for dw in dws:
        axc.plot(y, D[dw][:, j], '-', color=DW_COL.get(dw, 'gray'), lw=LW, label=dw_label(dw))
    if os.path.exists(REF_NEG):
        R = np.loadtxt(REF_NEG)
        sel = (R[:, 0]/SQ2 <= y[-1]) & (np.arange(len(R)) % 6 == 0)
        axc.plot(R[sel, 0]/SQ2, R[sel, 1 if sign > 0 else 2], 'o', mfc='none', mec='black', ms=6, mew=1.2,
                 label=r'un modo, Fig.~4(c)' if USETEX else 'un modo, Fig. 4(c)')
    axc.set_xlim(0.0, y[-1])
    axc.set_ylim(-0.012, None)
    axc.set_xticks([0, 1, 2, 3, 4])
    axc.set_xlabel(r'$\Lambda/\sqrt{2}$')
    axc.set_ylabel(r'$\mathcal{V}_W$')
    axc.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    axc.yaxis.set_major_formatter(ticker.FuncFormatter(f1))
    right_axis(axc)
    axc.legend(loc='lower right', frameon=False, fontsize=14, handlelength=1.6)
    axc.set_title(r'$\theta = \pi/4$', fontsize=20, pad=8)
    letter(axc, len(dd))
    save(fig, f'fig_C_dW4_sign{sign:+d}')


# ══════════════════════════════════════════════════════════════════
#  D: cortes de la Wigner de dos modos (x1–x2 y p1–p2)
# ══════════════════════════════════════════════════════════════════
def fig_D():
    uf = os.path.join(CUTS, 'Wcut_u.txt')
    dws = [dw for dw in dw_list() if os.path.exists(os.path.join(CUTS, f'Wcut_real_dw{dw:.2f}_sign+1.txt'))]
    if not dws or not has(uf):
        print('D: faltan datos (do_wigner4d.py cut), se omite')
        return
    u = SQ2*np.loadtxt(uf)                             # x = √2 Re α, p = √2 Im α
    W = {(pl, dw): 0.25*np.loadtxt(os.path.join(CUTS, f'Wcut_{pl}_dw{dw:.2f}_sign+1.txt'))   # W(x, p) = W(α)/4
         for pl in ('real', 'imag') for dw in dws}
    vmax = max(np.abs(v).max() for v in W.values())
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    n = len(dws)
    fig = plt.figure(figsize=(PW*n + 1.2, 2*PH + 0.8))
    gs = fig.add_gridspec(2, n + 1, width_ratios=[1]*n + [0.06], wspace=0.08, hspace=0.3)
    LIM = {'real': 5.0, 'imag': 2.5}
    LAB = {'real': (r'$x_1$', r'$x_2$'), 'imag': (r'$p_1$', r'$p_2$')}
    k = 0
    for r, pl in enumerate(('real', 'imag')):
        lim = LIM[pl]
        for i, dw in enumerate(dws):
            ax = fig.add_subplot(gs[r, i])
            im = ax.pcolormesh(u, u, W[(pl, dw)], shading='nearest', cmap='seismic', norm=norm, rasterized=True)
            if pl == 'real':                               # eje del gato impar en θ = π/4: x2 = −x1
                ax.plot([-lim, lim], [lim, -lim], ':', color='gray', lw=LW)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect('equal')
            tk = [-4, -2, 0, 2, 4] if pl == 'real' else [-2, -1, 0, 1, 2]
            ax.set_xticks(tk)
            ax.set_yticks(tk)
            if i > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(LAB[pl][1])
            ax.set_xlabel(LAB[pl][0])
            ticks(ax)
            letter(ax, k)
            k += 1
            if r == 0:
                ax.set_title(dw_label(dw), fontsize=20, pad=8)
    cax = fig.add_subplot(gs[:, n])
    vcbar(fig, cax, im, r'$W$', vmax=vmax, symmetric=True)
    save(fig, 'fig_D_Wcuts_sign+1')


# ══════════════════════════════════════════════════════════════════
#  E: testigo de paridad <X1 X2> (plano de la Fig. 3(b))
# ══════════════════════════════════════════════════════════════════
def fig_E():
    dws = sorted(float(d[2:]) for d in os.listdir(X12DIR) if d.startswith('dw')) if os.path.isdir(X12DIR) else []
    if not dws:
        print('E: faltan datos (do_x1x2.py), se omite')
        return
    th = np.loadtxt(os.path.join(X12DIR, 'coord_theta.txt'))
    D = np.loadtxt(os.path.join(X12DIR, 'coord_Delta.txt'))
    X, dE, FAIL = {}, {}, {}
    for dw in dws:
        L = {k: np.loadtxt(os.path.join(X12DIR, f'dw{dw:.2f}', f'{k}.txt'))
             for k in ('E_odd', 'X12_odd', 'E_even', 'X12_even')}
        dE[dw] = L['E_even'] - L['E_odd'][None, :]
        even = dE[dw] < 0.0
        X[dw] = np.where(even, L['X12_even'], L['X12_odd'][None, :])
        ok = np.abs(X[dw]) > 1e-10                 # en θ = 0, π/2 es cero exacto: no cuenta
        FAIL[dw] = ok & (np.sign(X[dw]) != np.where(even, 1.0, -1.0))
        print(f'  δω/ω0 = {dw:g}: signo ≠ paridad en {FAIL[dw].sum()} de {ok.sum()} puntos')
    vmax = np.ceil(np.round(10.0*max(np.abs(v).max() for v in X.values()), 6))/10.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    n = len(dws)
    fig = plt.figure(figsize=(PW*n + 1.2, PH + 0.6))
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1]*n + [0.06], wspace=0.08)
    for i, dw in enumerate(dws):
        ax = fig.add_subplot(gs[0, i])
        im = ax.pcolormesh(th, D, X[dw], shading='nearest', cmap='seismic_r', norm=norm, rasterized=True)
        if FAIL[dw].any():
            ax.pcolormesh(th, D, np.ma.masked_where(~FAIL[dw], np.ones_like(X[dw])), shading='nearest',
                          cmap=ListedColormap(['0.55']), vmin=0.0, vmax=1.0, rasterized=True)
        if dE[dw].min() < 0.0 < dE[dw].max():
            ax.contour(th, D, dE[dw], levels=[0.0], colors='white', linewidths=1.75, linestyles='--')
        ax.set_xlim(th[0], th[-1])
        ax.set_ylim(D[0], D[-1])
        th_axis(ax, i == 0)
        ax.set_yticks([1.0, 2.0])
        ax.set_yticklabels([r'$1$', r'$2$'] if i == 0 else [])
        if i == 0:
            ax.set_ylabel(r'$\Delta/t$')
        ticks(ax, color='white', size=6, width=1.5)
        letter(ax, i)                               # negra: la esquina superior izquierda es clara
        ax.set_title(dw_label(dw), fontsize=20, pad=8)
    cax = fig.add_subplot(gs[0, n])
    cb = fig.colorbar(im, cax=cax, ticks=[-vmax, 0.0, vmax])
    cb.ax.set_yticklabels([rf'${-vmax:.1f}$', r'$0.0$', rf'${vmax:.1f}$'])
    cb.set_label(r'$\langle\hat X_1\hat X_2\rangle$', labelpad=8)
    cax.tick_params(direction='in', labelsize=16)
    save(fig, 'fig_E_X1X2')


if __name__ == '__main__':
    args = sys.argv[1:]
    sign = -1 if '-1' in args else +1
    figs = [a.upper() for a in args if a.upper() in ('A', 'B', 'C', 'D', 'E')] or ['A', 'B', 'C', 'D', 'E']
    chk = os.path.join(DATA, 'checks', 'checks_summary.txt')
    if os.path.exists(chk):
        print('VALIDACIONES (do_checks.py):')
        print(open(chk, encoding='utf-8').read())
    print(f'Figuras {figs}, |Cat_{"+" if sign > 0 else "-"}>, datos en {os.path.relpath(DATA, os.getcwd())}')
    for f in figs:
        print(f'{f}:')
        {'A': lambda: fig_A(sign), 'B': fig_B, 'C': lambda: fig_C(sign), 'D': fig_D, 'E': fig_E}[f]()
