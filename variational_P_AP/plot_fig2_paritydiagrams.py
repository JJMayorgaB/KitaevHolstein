# -*- coding: utf-8 -*-
"""
FIGURA 2 del paper (mapas de paridad, 2x2) a partir de los datos (P+AP)S que genera
fig2_paritydiagrams.py en Figures/paper_fig2/data/. Mismas especificaciones que la celda 28
de anisotropic_kitaev_holstein.ipynb (estilo de la celda 1):
    (a) mapa isótropo (g, Δ)  | (b) Δ/t = 0.5
    (c) Δ/t = 1               | (d) Δ/t = 1.5
    dos versiones: colorbar horizontal dentro de (a) (NAME, figsize (10, 9)) y colorbar
    horizontal encima de (a) (NAME_cbtop, figsize (10, 10))
Además imprime una verificación de (c): con Δ = t, la frontera exacta son las rectas
g1 = sqrt(ε1 ω0) y g2 = sqrt(ε2 ω0).
Los datos de (b)–(d) son del primer cuadrante; con MIRROR = True se reconstruye el plano
completo por reflexión (el espectro es par en cada g_i); con MIRROR = False se grafica
solo el primer cuadrante.
Uso:  python plot_fig2_paritydiagrams.py
"""

import os
import sys
import warnings

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fig2_paritydiagrams import (DATA_DIR, DELTA_2D, EPS1_2D, EPS2_2D, f_coord, f_dE_a,
                                 f_dE_2d)
from variational_P_AP import omega0

warnings.filterwarnings('ignore')

plt.rcParams.update({
    'text.usetex': True,
    'text.latex.preamble': r'\usepackage{amsmath}\usepackage[utf8]{inputenc}',
    'font.family': 'serif',
    'font.serif': ['Computer Modern'],
    'font.size': 26,
    'axes.labelsize': 26,
    'axes.titlesize': 26,
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'legend.fontsize': 20,
    'figure.titlesize': 24,
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
    'axes.edgecolor': 'black',
    'axes.linewidth': 1.0,
    'grid.alpha': 0.3,
    'grid.color': 'gray',
    'axes.axisbelow': True,
})

OUT_DIR = os.path.join(HERE, 'Figures', 'paper_fig2')
NAME    = 'parity_maps_2x2_PAPS'
MIRROR  = False                   # True: plano completo por reflexión; False: solo g1, g2 ≥ 0

# ══════════════════════════════════════════════════════════════════
#  CARGA
# ══════════════════════════════════════════════════════════════════
_needed = [f_coord('g_a'), f_coord('Delta_a'), f_coord('g_2d_Q1'), f_dE_a()] + [f_dE_2d(D) for D in DELTA_2D]
_missing = [f for f in _needed if not os.path.exists(f)]
if _missing:
    sys.exit('Faltan datos (corre primero fig2_paritydiagrams.py):\n  '
             + '\n  '.join(os.path.basename(f) for f in _missing))

g_iso     = np.loadtxt(f_coord('g_a'))
Delta_iso = np.loadtxt(f_coord('Delta_a'))
g_2d      = np.loadtxt(f_coord('g_2d_Q1'))                    # primer cuadrante, g_2d[0] = 0
dE_iso    = np.loadtxt(f_dE_a())                              # filas = Δ, columnas = g
dE_2d     = {D: np.loadtxt(f_dE_2d(D)) for D in DELTA_2D}     # filas = g2, columnas = g1

if MIRROR:
    # reflexión g_i -> -g_i (sin duplicar g = 0): índices del cuadrante para cada punto del plano
    k0     = 1 if np.isclose(g_2d[0], 0.0) else 0
    idx    = np.concatenate([np.arange(len(g_2d) - 1, k0 - 1, -1), np.arange(len(g_2d))])
    g_2d   = np.concatenate([-g_2d[k0:][::-1], g_2d])
    dE_2d  = {D: M[np.ix_(idx, idx)] for D, M in dE_2d.items()}


# ══════════════════════════════════════════════════════════════════
#  VERIFICACIÓN DE (c): Δ = t  ->  fronteras exactas g_i = sqrt(ε_i ω0)
# ══════════════════════════════════════════════════════════════════
def _zeros(x, y):
    """Ceros de y(x) por interpolación lineal entre cambios de signo."""
    s = np.sign(y)
    idx = np.where(s[:-1]*s[1:] < 0)[0]
    return x[idx] - y[idx]*(x[idx+1] - x[idx])/(y[idx+1] - y[idx])


if 1.0 in dE_2d:
    dE_c = dE_2d[1.0]
    i0 = np.argmin(np.abs(g_2d))                              # fila/columna más cercana a 0
    z1 = _zeros(g_2d, dE_c[i0, :])                            # cruces en g1 con g2 ≈ 0
    z2 = _zeros(g_2d, dE_c[:, i0])                            # cruces en g2 con g1 ≈ 0
    print('Verificación (c), Δ = t:')
    print(f'  cruces en g1 (g2 = {g_2d[i0]:+.4f}): {np.round(z1, 4)}   exacto: ±{np.sqrt(EPS1_2D*omega0):.4f}')
    print(f'  cruces en g2 (g1 = {g_2d[i0]:+.4f}): {np.round(z2, 4)}   exacto: ±{np.sqrt(EPS2_2D*omega0):.4f}')


# ══════════════════════════════════════════════════════════════════
#  FIGURA 2x2 — mapas de paridad
# ══════════════════════════════════════════════════════════════════
norm_p = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)


def _ticks(ax, col='white'):
    ax.tick_params(axis='both', direction='in', bottom=True, top=True,
                   left=True, right=True, color=col, size=9, width=2.2)


def make_figure(cbar):
    """cbar = 'inset': colorbar horizontal dentro de (a), figsize (10, 9);
    cbar = 'top':   colorbar horizontal encima de (a) (barra + etiqueta = ancho de (a)), figsize (10, 10)."""
    if cbar == 'inset':
        fig = plt.figure(figsize=(10.0, 9.0))            # 2x2 paneles (colorbar dentro de (a))
        gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.38)
    else:
        fig = plt.figure(figsize=(10.0, 10.0))           # 2x2 paneles + fila de la colorbar
        # fila 0: colorbar horizontal sobre (a); fila 1: paneles 2x2
        outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.035, 1.0], hspace=0.09)
        gs_cb = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.38)
        gs    = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1],
                                                 hspace=0.35, wspace=0.38)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0], sharex=ax_b, sharey=ax_b)
    ax_d = fig.add_subplot(gs[1, 1], sharex=ax_b, sharey=ax_b)

    # ---------- (a) mapa isotrópico (g, Δ) ----------
    ext_iso = [g_iso[0], g_iso[-1], Delta_iso[0], Delta_iso[-1]]
    im = ax_a.imshow(np.tanh(dE_iso), origin='lower', aspect='auto',
                     extent=ext_iso, cmap='seismic', norm=norm_p)
    ax_a.contour(g_iso, Delta_iso, dE_iso, levels=[0.0], colors='0.15',
                 linewidths=1.75, linestyles='--')
    ax_a.set_xlabel(r'$g/t$')
    ax_a.set_ylabel(r'$\Delta/t$')
    _int_a = np.arange(np.ceil(g_iso[0]), np.floor(g_iso[-1]) + 1)
    ax_a.set_xticks(_int_a)
    ax_a.set_yticks(_int_a[_int_a > 0])                   # un solo 0 en la esquina (el del eje x)
    ax_a.set_xlim(g_iso[0], g_iso[-1])                    # los límites siguen la malla
    ax_a.set_ylim(Delta_iso[0], Delta_iso[-1])
    ax_a.text(0.05, 0.95, r'(a)', transform=ax_a.transAxes, ha='left', va='top', color='white')
    _ticks(ax_a)

    # ---------- (b),(c),(d) mapas (g1, g2) ----------
    ext_2d = [g_2d[0], g_2d[-1], g_2d[0], g_2d[-1]]
    L1, L2 = np.meshgrid(g_2d, g_2d)

    for ax, D, lab in zip([ax_b, ax_c, ax_d], DELTA_2D, [r'(b)', r'(c)', r'(d)']):
        ax.imshow(np.tanh(dE_2d[D]), origin='lower', aspect='auto',
                  extent=ext_2d, cmap='seismic', norm=norm_p)
        ax.contour(L1, L2, dE_2d[D], levels=[0.0], colors='0.15',
                   linewidths=1.5, linestyles='--')
        # ticks enteros dentro de la malla; un solo 0 en la esquina (el del eje x)
        _int = np.arange(np.ceil(g_2d[0]), np.floor(g_2d[-1]) + 1)
        ax.set_xticks(_int)
        ax.set_yticks(_int if MIRROR else _int[_int > 0])
        ax.set_xlim(g_2d[0], g_2d[-1])                    # los límites siguen la malla, no los ticks
        ax.set_ylim(g_2d[0], g_2d[-1])
        ax.set_xlabel(r'$g_1/t$')
        ax.set_ylabel(r'$g_2/t$')
        ax.text(0.05, 0.95, lab, transform=ax.transAxes,
                ha='left', va='top', color='white')
        _ticks(ax)

    if cbar == 'inset':
        # ---------- colorbar horizontal dentro de (a): números arriba, etiqueta abajo ----------
        cax = ax_a.inset_axes([0.40, 0.80, 0.52, 0.05])    # [x0, y0, ancho, alto] en fracción de (a)
        cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-1, 0, 1])
        cax.xaxis.set_ticks_position('top')
        cax.xaxis.set_label_position('bottom')
        cb.set_label(r'$\tanh(\delta E/t)$', color='white', labelpad=4)
        cax.tick_params(direction='in', colors='white')
        cb.outline.set_edgecolor('white')
        name = NAME
    else:
        # ---------- colorbar horizontal común, sobre (a): barra + etiqueta = ancho de (a) ----------
        CB_PAD = 0.03                                     # hueco barra–etiqueta (fracción del ancho de (a))
        cax_host = fig.add_subplot(gs_cb[0, 0])           # celda del ancho de (a): colorbar + etiqueta
        cax_host.axis('off')
        fig.canvas.draw()                                 # fija la posición final de (a)
        _pa, _ph = ax_a.get_position(), cax_host.get_position()
        cax_host.set_position([_pa.x0, _ph.y0, _pa.width, _ph.height])   # celda de la barra = ancho de (a)
        lab_cb = cax_host.text(1.0, 0.5, r'$\tanh(\delta E/t)$', transform=cax_host.transAxes,
                               ha='right', va='center')
        fig.canvas.draw()                                 # mide la etiqueta para ajustar la barra
        w_lab = (lab_cb.get_window_extent().width
                 / cax_host.get_window_extent().width)
        cax = cax_host.inset_axes([0.0, 0.0, 1.0 - w_lab - CB_PAD, 1.0])
        fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-1, 0, 1])
        cax.xaxis.set_ticks_position('top')
        cax.tick_params(direction='in')
        name = f'{NAME}_cbtop'

    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, f'{name}.png'),
                bbox_inches='tight', transparent=False, dpi=300)
    fig.savefig(os.path.join(OUT_DIR, f'{name}.svg'),
                bbox_inches='tight', transparent=False)
    fig.savefig(os.path.join(OUT_DIR, f'{name}.pdf'),
                bbox_inches='tight', transparent=False)
    print(f'Figura guardada en: {os.path.join(OUT_DIR, name)}.png / .svg / .pdf')
    return fig


# las dos versiones: colorbar dentro de (a) y colorbar encima de (a)
for _cbar in ('inset', 'top'):
    make_figure(_cbar)
plt.show()
