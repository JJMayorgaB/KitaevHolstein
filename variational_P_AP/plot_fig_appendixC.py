# -*- coding: utf-8 -*-
"""
Figuras del Apéndice C (benchmark exacto vs variacional), una por panel, para revisarlas por
separado antes de armar la 2×2. Solo lee datos (no recalcula nada) y no importa los módulos de
cálculo: basta numpy y matplotlib.

    (a) 1 − F del estado base en resonancia (δ_α = 0), J_α/ω0 = 0.5, 1.0, 1.5
          Figures/anstaz/data/sweep_odd_cv*.txt             (variational_P_AP.py; bloque impar, δ_o = 0)
    (b) ΔE/ω0 = (E_var − E_exact)/ω0, mismos datos que (a)  (la constante ε̃_+ se cancela)
    (c) 1 − F de los gatos |Cat_±> en el modo colectivo (F no depende de θ)
          Figures/cat/data/cat_PAPS/sweep_cut_cv*.txt       (variational_P_AP_cat.py)
    (d) parámetros variacionales η/2, −r, κ en resonancia, J_α/ω0 = 1.0 (los de cut_cat_params)
          Figures/cat/data/cat_PAPS/sweep_params_cv1.0.txt  (variational_P_AP_cat.py)
    (e) inset de (a): 1 − F del estado base con δ_α = DELTA_INSET
          Figures/appendixC/data/sweep_delta{δ}_cv*.txt     (fig_appendixC.py, en keldysh)

F = |<ψ_exact|ψ_var>|². Eje horizontal Λ/√2 en todos los paneles, rango XLIM. En (d), κ no está
determinado cuando Λ → 0 (las componentes polarón y antipolarón coinciden): si existe
Figures/appendixC/data/params_smallLam_cv1.0.txt (python fig_appendixC.py kappa), los puntos
aceptados con Λ/√2 < 0.2 se toman de ahí (variación mínima hacia atrás). Estilos:
J_α/ω0 = 0.5 discontinua, 1.0 sólida, 1.5 punteada; Cat_+ rojo, Cat_− azul.
Las figuras (sufijo _PAPS) se guardan en Figures/appendixC/. El script imprime los números para
el texto del apéndice y chequeos de consistencia entre los barridos.

Uso:  python plot_fig_appendixC.py
"""

import io
import os
import shutil
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.ticker as ticker

warnings.filterwarnings('ignore')

#  PARÁMETROS (los de las corridas que generaron los datos)
SQ2         = np.sqrt(2.0)      # los datos guardan Λ; las figuras usan Λ/√2
omega0      = 1.0
cv_list     = [0.5, 1.0, 1.5]   # J_α/ω0
CV_PARAMS   = 1.0               # J_α/ω0 del panel (d)
DELTA_INSET = 0.5               # δ_α del inset (e); el mismo de fig_appendixC.py
XLIM        = (0.0, 4.0)        # en Λ/√2
XTICKS      = [0, 1, 2, 3, 4]
SUFFIX      = '_PAPS'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANS_DIR  = os.path.join(BASE_DIR, 'Figures', 'anstaz', 'data')
CAT_DIR  = os.path.join(BASE_DIR, 'Figures', 'cat', 'data', 'cat_PAPS')
APC_DIR  = os.path.join(BASE_DIR, 'Figures', 'appendixC', 'data')
OUT_DIR  = os.path.join(BASE_DIR, 'Figures', 'appendixC')


#  LECTURA DE LOS DATOS
def _load_named(path):
    """Columnas de un .txt cuyo encabezado termina con la línea de nombres; añade x = Λ/√2."""
    with open(path, encoding='utf-8') as f:
        names = [ln for ln in f if ln.startswith('#')][-1][1:].split()
    A = np.loadtxt(path, ndmin=2)
    d = {k: A[:, i] for i, k in enumerate(names)}
    d['x'] = d['Lam']/SQ2
    return d


def load_all():
    GS  = {cv: _load_named(os.path.join(ANS_DIR, f'sweep_odd_cv{cv}.txt')) for cv in cv_list}
    CAT = {cv: _load_named(os.path.join(CAT_DIR, f'sweep_cut_cv{cv}.txt')) for cv in cv_list}
    PAR = _load_named(os.path.join(CAT_DIR, f'sweep_params_cv{CV_PARAMS}.txt'))
    # puntos con Λ → 0 rehechos con variación mínima hacia atrás (fig_appendixC.py kappa)
    kpath = os.path.join(APC_DIR, f'params_smallLam_cv{CV_PARAMS}.txt')
    if os.path.exists(kpath):
        Kf = _load_named(kpath)
        n_rep = 0
        for j in np.where(Kf['accepted'] > 0.5)[0]:
            i = np.where(np.isclose(PAR['Lam'], Kf['Lam'][j], rtol=0.0, atol=1e-12))[0]
            if i.size:
                for key in ('eta', 'r', 'kap'):
                    PAR[key][i[0]] = Kf[key][j]
                n_rep += 1
        print(f'[panel (d)] {n_rep} puntos con Λ/√2 < {Kf["x"].max():.3f} tomados de '
              f'{os.path.relpath(kpath, BASE_DIR)} (variación mínima hacia atrás)')
    else:
        print(f'[aviso] no existe {os.path.relpath(kpath, BASE_DIR)}: el panel (d) usa el barrido params '
              'original (corre "python fig_appendixC.py kappa" en keldysh)')
    paths = {cv: os.path.join(APC_DIR, f'sweep_delta{DELTA_INSET}_cv{cv}.txt') for cv in cv_list}
    if all(os.path.exists(p) for p in paths.values()):
        OFF = {cv: _load_named(p) for cv, p in paths.items()}
    else:
        OFF = None
        print(f'[aviso] faltan los datos de δ_α = {DELTA_INSET} en {os.path.relpath(APC_DIR, BASE_DIR)}: '
              'corre fig_appendixC.py en keldysh y copia los .txt. Se omite el panel (e).')
    return GS, CAT, PAR, OFF


#  ESTILO (el de plot_variational_P_AP_cat.py; si no hay LaTeX, mathtext con fuente cm)
PANEL = (5.0, 4.0)              # tamaño de cada panel (ancho, alto) en pulgadas

_BASE_RC = {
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
}


def _latex_available():
    if shutil.which('latex') is None:
        return False
    try:
        with plt.rc_context({'text.usetex': True}):
            fig = plt.figure(figsize=(1, 1))
            fig.text(0.5, 0.5, r'$\alpha$')
            fig.savefig(io.BytesIO(), format='png')
        plt.close('all')
        return True
    except Exception:
        plt.close('all')
        return False


def setup_style():
    HAS_LATEX = _latex_available()
    rc = dict(_BASE_RC)
    rc.update({
        'text.usetex': HAS_LATEX,
        'text.latex.preamble': r'\usepackage{amsmath}\usepackage[utf8]{inputenc}',
        'mathtext.fontset': 'cm',
        'font.family': 'serif',
        'font.serif': ['Computer Modern'] if HAS_LATEX else ['DejaVu Serif'],
    })
    plt.rcParams.update(rc)
    print('[estilo] ' + ('LaTeX disponible: usetex' if HAS_LATEX
                         else 'LaTeX no disponible: mathtext (cm)'))
    return HAS_LATEX


class SciFormatter(ticker.ScalarFormatter):
    """Notación científica con multiplicador común y cifras fijas en los ticks."""
    def __init__(self, fformat='%1.1f'):
        self.fformat = fformat
        super().__init__(useOffset=False, useMathText=True)

    def _set_format(self):
        self.format = r'$%s$' % self.fformat


C_A = plt.cm.seismic(0.12)      # azul
C_B = plt.cm.seismic(0.88)      # rojo
C_PLUS, C_MINUS = C_B, C_A      # Cat_+ rojo, Cat_− azul (como infid_neg_1x2)
LS  = {0.5: '--', 1.0: '-', 1.5: ':'}
LW  = 1.4


#  UTILIDADES
def _in_xlim(x):
    return (x >= XLIM[0]) & (x <= XLIM[1])


def _vmax(pairs):
    """Máximo de y dentro de XLIM sobre una lista de pares (x, y)."""
    return max(np.nanmax(np.where(_in_xlim(x), y, np.nan)) for x, y in pairs)


def _argmax_in_xlim(x, y):
    yy = np.where(_in_xlim(x), y, np.nan)
    k = int(np.nanargmax(yy))
    return yy[k], x[k]


def _sci(ax):
    fmt = SciFormatter('%1.1f')
    fmt.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.get_offset_text().set_fontsize(22)


def _finish(ax, ylabel, label, label_x=0.85):
    ax.set_xlim(*XLIM)
    ax.set_xticks(XTICKS)
    ax.set_xlabel(r'$\Lambda/\sqrt{2}$')
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.tick_params(axis='both', direction='in', bottom=True, top=True,
                   left=True, right=True, size=5, width=1.5)
    if label:
        ax.text(label_x, 0.95, label, transform=ax.transAxes, ha='left', va='top', fontsize=22)


def _J_handles():
    return [mlines.Line2D([], [], color='gray', ls=LS[cv], lw=LW, label=rf'$J_\alpha/\omega_0={cv}$')
            for cv in cv_list]


def _legend(ax, handles, loc):
    ax.legend(handles=handles, loc=loc, ncol=1, frameon=True, edgecolor='black', framealpha=0.0,
              fancybox=False, borderpad=0.25, handlelength=1.2, labelspacing=0.4, fontsize=16)


def _save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name + SUFFIX + '.png')
    fig.savefig(path, bbox_inches='tight', transparent=False, dpi=300)
    plt.close(fig)
    print(f'  -> {os.path.relpath(path, BASE_DIR)}')


#  FIGURAS (una por panel)
def fig_a(GS):
    """(a) 1 − F del estado base en resonancia."""
    fig, ax = plt.subplots(figsize=PANEL)
    pairs = [(GS[cv]['x'], 1.0 - GS[cv]['fid']) for cv in cv_list]
    for cv, (x, y) in zip(cv_list, pairs):
        ax.plot(x, y, LS[cv], color='k', lw=LW)
    ax.set_ylim(0.0, 1.1*_vmax(pairs))
    _sci(ax)
    _legend(ax, _J_handles(), 'upper left')
    _finish(ax, r'$1-F$', r'(a)')
    _save(fig, 'appC_a_gs_infidelity')


def fig_b(GS):
    """(b) (E_var − E_exact)/ω0 del bloque en resonancia."""
    fig, ax = plt.subplots(figsize=PANEL)
    pairs = [(GS[cv]['x'], (GS[cv]['Evar'] - GS[cv]['Eex'])/omega0) for cv in cv_list]
    for cv, (x, y) in zip(cv_list, pairs):
        ax.plot(x, y, LS[cv], color='k', lw=LW)
    ax.set_ylim(0.0, 1.1*_vmax(pairs))
    _sci(ax)
    _finish(ax, r'$\Delta E/\omega_0$', r'(b)')
    _save(fig, 'appC_b_energy_error')


def fig_c(CAT):
    """(c) 1 − F de los gatos proyectados, en el modo colectivo."""
    fig, ax = plt.subplots(figsize=PANEL)
    pairs = []
    for cv in cv_list:
        d = CAT[cv]
        ax.plot(d['x'], d['infid_p'], LS[cv], color=C_PLUS,  lw=LW)
        ax.plot(d['x'], d['infid_m'], LS[cv], color=C_MINUS, lw=LW)
        pairs += [(d['x'], d['infid_p']), (d['x'], d['infid_m'])]
    ax.set_ylim(0.0, 1.1*_vmax(pairs))
    _sci(ax)
    handles  = _J_handles()
    handles += [mlines.Line2D([], [], color=C_PLUS,  lw=LW, label=r'$|\mathrm{Cat}_+\rangle$'),
                mlines.Line2D([], [], color=C_MINUS, lw=LW, label=r'$|\mathrm{Cat}_-\rangle$')]
    _legend(ax, handles, 'upper left')
    _finish(ax, r'$1-F$', r'(c)')
    _save(fig, 'appC_c_cat_infidelity')


def fig_d(PAR):
    """(d) η/2, −r, κ en resonancia para J_α/ω0 = CV_PARAMS (datos de cut_cat_params)."""
    d = PAR
    fig, ax = plt.subplots(figsize=PANEL)
    ax.plot(d['x'],  d['eta']/2, '-',  color=C_B, lw=1.0, label=r'$\eta/2$')
    ax.plot(d['x'], -d['r'],     '--', color=C_A, lw=1.0, label=r'$-r$')
    ax.plot(d['x'],  d['kap'],   '-.', color='k', lw=1.0, label=r'$\kappa$')
    ax.set_ylim(0.0, 1.15*_vmax([(d['x'], d['eta']/2), (d['x'], -d['r']), (d['x'], d['kap'])]))
    ax.legend(frameon=True, edgecolor='black', framealpha=0.0, fancybox=False, loc='upper right',
              borderpad=0.6, handlelength=2.2, labelspacing=0.4)
    _finish(ax, None, r'(d)', label_x=0.05)        # sin etiqueta en y: la leyenda nombra cada parámetro
    _save(fig, f'appC_d_params_cv{CV_PARAMS}')


def fig_e(OFF):
    """(e) inset de (a): 1 − F del estado base con δ_α = DELTA_INSET."""
    fig, ax = plt.subplots(figsize=PANEL)
    pairs = [(OFF[cv]['x'], 1.0 - OFF[cv]['fid']) for cv in cv_list]
    for cv, (x, y) in zip(cv_list, pairs):
        ax.plot(x, y, LS[cv], color='k', lw=LW)
    ax.set_ylim(0.0, 1.1*_vmax(pairs))
    _sci(ax)
    _finish(ax, r'$1-F$', None)
    ax.text(0.95, 0.95, rf'$\delta_\alpha={DELTA_INSET}\,\omega_0$', transform=ax.transAxes,
            ha='right', va='top', fontsize=20)
    _save(fig, f'appC_e_inset_delta{DELTA_INSET}')


#  NÚMEROS PARA EL TEXTO Y CHEQUEOS
def _hr(title):
    print('\n' + '='*72 + f'\n {title}\n' + '='*72)


def report(GS, CAT, PAR, OFF):
    _hr(f'NÚMEROS (máximos dentro de Λ/√2 ∈ [{XLIM[0]}, {XLIM[1]}])')
    for cv in cv_list:
        g, c = GS[cv], CAT[cv]
        dE = (g['Evar'] - g['Eex'])/omega0
        v_a, x_a = _argmax_in_xlim(g['x'], 1.0 - g['fid'])
        v_b, x_b = _argmax_in_xlim(g['x'], dE)
        v_p, x_p = _argmax_in_xlim(c['x'], c['infid_p'])
        v_m, x_m = _argmax_in_xlim(c['x'], c['infid_m'])
        print(f'J/ω0={cv}:')
        print(f'   (a) máx(1 - F)      = {v_a:.3e}  en Λ/√2 = {x_a:.3f}')
        print(f'   (b) máx ΔE/ω0       = {v_b:.3e}  en Λ/√2 = {x_b:.3f}'
              f'   (ΔE/ω0 en Λ/√2 = {g["x"][-1]:.2f}: {dE[-1]:.3e})')
        print(f'   (c) máx(1 - F_+)    = {v_p:.3e}  en Λ/√2 = {x_p:.3f}')
        print(f'       máx(1 - F_-)    = {v_m:.3e}  en Λ/√2 = {x_m:.3f}')
        if OFF is not None:
            o = OFF[cv]
            v_e, x_e = _argmax_in_xlim(o['x'], 1.0 - o['fid'])
            print(f'   (e) máx(1 - F), δ_α = {DELTA_INSET}: {v_e:.3e}  en Λ/√2 = {x_e:.3f}')
    d = PAR
    m = _in_xlim(d['x'])
    for name, y in (('η/2', d['eta']/2), ('-r', -d['r']), ('κ', d['kap'])):
        v, xv = _argmax_in_xlim(d['x'], y)
        print(f'   (d) J/ω0={CV_PARAMS}: máx {name:3s} = {v:.3f}  en Λ/√2 = {xv:.3f}')
    print(f'   (d) J/ω0={CV_PARAMS}: κ ∈ [{np.nanmin(d["kap"][m]):.3f}, {np.nanmax(d["kap"][m]):.3f}]'
          f'   r ∈ [{np.nanmin(d["r"][m]):+.3f}, {np.nanmax(d["r"][m]):+.3f}] dentro de XLIM')
    # tras la corrección de Λ → 0, κ no debe tener saltos (antes: 0.150 entre Λ/√2 = 0.027 y 0.047)
    k_jump = int(np.argmax(np.abs(np.diff(d['kap']))))
    print(f'   (d) mayor salto de κ entre puntos vecinos: {abs(d["kap"][k_jump + 1] - d["kap"][k_jump]):.4f}'
          f' entre Λ/√2 = {d["x"][k_jump]:.3f} y {d["x"][k_jump + 1]:.3f}')

    _hr('CHEQUEOS')
    sets = [('resonancia', GS)] + ([(f'δ_α = {DELTA_INSET}', OFF)] if OFF is not None else [])
    for tag, S in sets:
        for cv in cv_list:
            s = S[cv]
            gap = s['Evar'] - s['Eex']
            kap = np.array([s['kap_up'], s['kap_dn']])
            print(f'[{tag}] J/ω0={cv}:  min(E_var - E_ex) = {np.nanmin(gap):+.2e}'
                  f'   violaciones de la cota variacional (< -1e-9) = {int(np.sum(gap < -1e-9))}'
                  f'   máx|E_var - E_Fock| = {np.nanmax(np.abs(s["Evar"] - s["Efock"])):.1e}'
                  f'   fuga de Fock = {np.nanmax(s["leak"]):.1e}'
                  f'   κ en las cotas (0 o 1) = {int(np.sum(np.any((kap < 1e-6) | (kap > 1.0 - 1e-6), axis=0)))}')
    for cv in cv_list:
        c = CAT[cv]
        gap = c['Evar'] - c['Eex']
        print(f'[gatos] J/ω0={cv}:  min(E_var - E_ex) = {np.nanmin(gap):+.2e}'
              f'   fuga de Fock = {np.nanmax(c["leak"]):.1e}'
              f'   1 - F_± ≥ 0: {bool(np.nanmin(c["infid_p"]) > -1e-12 and np.nanmin(c["infid_m"]) > -1e-12)}')

    # Los dos barridos en resonancia son el mismo bloque: impar con ε̃_+ = 0.25 − Λ²/2 (anstaz) y
    # sin constante (cat). ΔE y (η/2, r, κ) deben coincidir; se interpola el impar en la malla del gato.
    print('\nBarrido impar (anstaz) vs barrido de gatos (cut), interpolación lineal en Λ/√2 ∈ XLIM:')
    for cv in cv_list:
        g, c = GS[cv], CAT[cv]
        m = _in_xlim(c['x']) & (c['x'] <= g['x'][-1]) & (c['x'] >= g['x'][0])
        dE_g = np.interp(c['x'][m], g['x'], g['Evar'] - g['Eex'])
        dE_c = (c['Evar'] - c['Eex'])[m]
        diffs = [np.max(np.abs(np.interp(c['x'][m], g['x'], yg) - yc[m]))
                 for yg, yc in ((g['eta_up'], c['eta']/2), (g['r_up'], c['r']), (g['kap_up'], c['kap']))]
        print(f'   J/ω0={cv}:  máx|ΔE_impar - ΔE_gato|/máx ΔE = {np.max(np.abs(dE_g - dE_c))/np.max(dE_c):.1e}'
              f'   máx|Δ(η/2)| = {diffs[0]:.1e}   máx|Δr| = {diffs[1]:.1e}   máx|Δκ| = {diffs[2]:.1e}')
    # el panel (d) (malla params) y el panel (c) (malla cut) salen del mismo barrido de gatos
    c = CAT[CV_PARAMS]
    m = _in_xlim(PAR['x']) & (PAR['x'] <= c['x'][-1])
    diffs = [np.max(np.abs(np.interp(PAR['x'][m], c['x'], yc) - yp[m]))
             for yc, yp in ((c['eta'], PAR['eta']), (c['r'], PAR['r']), (c['kap'], PAR['kap']))]
    print(f'   panel (d) vs malla cut, J/ω0={CV_PARAMS}:  máx|Δη| = {diffs[0]:.1e}'
          f'   máx|Δr| = {diffs[1]:.1e}   máx|Δκ| = {diffs[2]:.1e}')
    print('\nInformativo: error relativo respecto a la energía del bloque (barrido de gatos, sin constante):')
    for cv in cv_list:
        c = CAT[cv]
        v, xv = _argmax_in_xlim(c['x'], (c['Evar'] - c['Eex'])/np.abs(c['Eex']))
        print(f'   J/ω0={cv}:  máx (E_var - E_ex)/|E_ex| = {v:.3e}  en Λ/√2 = {xv:.3f}')


#  EJECUCIÓN
if __name__ == '__main__':
    setup_style()
    GS, CAT, PAR, OFF = load_all()
    print('\nFiguras:')
    with plt.rc_context({'xtick.direction': 'in', 'ytick.direction': 'in'}):
        fig_a(GS)
        fig_b(GS)
        fig_c(CAT)
        fig_d(PAR)
        if OFF is not None:
            fig_e(OFF)
    report(GS, CAT, PAR, OFF)
    print(f'\nFiguras guardadas en: {OUT_DIR}')
