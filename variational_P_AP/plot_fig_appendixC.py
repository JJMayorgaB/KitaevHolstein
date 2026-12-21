# -*- coding: utf-8 -*-
"""
Figuras del Apéndice C (benchmark exacto vs variacional), una por panel, para revisarlas por
separado antes de armar la 2×2. Solo lee datos (no recalcula nada) y no importa los módulos de
cálculo: basta numpy y matplotlib.

    (a) F (SHOW_F = True) o 1 − F del estado base en resonancia (δ_α = 0), J_α/ω0 = 0.5, 1.0, 1.5
          Figures/anstaz/data/sweep_odd_cv*.txt             (variational_P_AP.py; bloque impar, δ_o = 0)
    (b) (E_var − E_exact)/ω0, mismos datos que (a)  (la constante ε̃_+ se cancela)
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
SHOW_F      = True              # figuras sueltas (a), (c), (e): True grafica la fidelidad; False, 1 − fidelidad
GS_BRAKET   = r'|\langle \tilde \psi _{\alpha}^{\text{exact}} | \tilde \psi _{\alpha}^{\text{var}}\rangle|^{2}'
CAT_BRAKET  = r'|\langle \mathrm{Cat}_{\pm}^{\text{exact}} | \mathrm{Cat}_{\pm}^{\text{var}}\rangle|^{2}'
E_LABEL     = r'$(E_{\text{var}}-E_{\text{exact}})/\omega_0$'
INSET_RECT  = {True: [0.13, 0.18, 0.25, 0.3165],    # inset de (a) en la 2×2 [x0, y0, ancho, alto], en
               False: [0.09, 0.36, 0.28, 0.391]}  # Λ/√2 < 1.6, donde las curvas están en 1 (o en 0)
INSET_FILL  = {True: 0.91,      # fracción de la altura del inset que ocupan sus curvas (el resto: δ_α);
               False: 0.975}    # alto·fracción fijo (0.40·0.72 con F, 0.53·0.72 con 1 − F): misma escala, sin el blanco
INSET_FS    = 14                # tamaño de letra del inset
LEG_LEN     = 16.0              # largo (pt) de las barras de las leyendas de (b), (c) y (d) en las 2×2
LEG_FS      = 17                # tamaño de letra de esas leyendas
LETTER_FS   = 26                # letras (a)–(d) de las 2×2: el tamaño de las de plot_fig2_paritydiagrams.py
MULT_PAD    = 4.0               # distancia (pt) entre el borde superior de cada eje y la línea base de su ×10^e
#                               (calibrada con matplotlib 3.9.2: ~1.5 pt de blanco visible, como en la figura de referencia)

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
C_ETA, C_R, C_KAP = '#E69F00', '#2CA02C', '#C51B7D'   # panel (d): η/2 naranja, −r verde, κ magenta
C_B = plt.cm.seismic(0.88)      # rojo
C_PLUS, C_MINUS = C_B, C_A      # Cat_+ rojo, Cat_− azul (como infid_neg_1x2)
LS  = {0.5: '--', 1.0: '-', 1.5: ':'}
LW  = 2.0                       # grosor (pt) de todas las curvas, también (d) y el inset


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


def _mult(ax, s, fs, x=0.0, ha='left'):
    """Multiplicador (×10^e o ×10^e + 1) con su línea base a MULT_PAD pt del borde superior del eje,
    el mismo en todos los paneles e insets (con va='bottom' el blanco incluía el descenso del texto)."""
    ax.annotate(s, (x, 1.0), xycoords='axes fraction', xytext=(0, MULT_PAD), textcoords='offset points',
                ha=ha, va='baseline', fontsize=fs)


def _sci(ax, fs=22):
    """Ticks con una cifra decimal en unidades de 10^e y el multiplicador ×10^e arriba
    (la escala sale del techo actual del eje, como en _sig1)."""
    e = int(np.floor(np.log10(ax.get_ylim()[1])))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: r'$0.0$' if abs(v) < 0.05*10.0**e else rf'${v/10.0**e:.1f}$'))
    _mult(ax, rf'$\times 10^{{{e}}}$', fs)


def _ticks(ax, size=5, width=1.5, labelsize=None):
    kw = dict(axis='both', direction='in', bottom=True, top=True, left=True, right=True,
              size=size, width=width)
    if labelsize:
        kw['labelsize'] = labelsize
    ax.tick_params(**kw)


def _finish(ax, ylabel, label, label_x=0.85, label_y=0.95, label_va='top', xlabel=True,
            label_ha='left', label_fs=22):
    ax.set_xlim(*XLIM)
    ax.set_xticks(XTICKS)
    if xlabel:
        ax.set_xlabel(r'$\Lambda/\sqrt{2}$')
    if ylabel:
        ax.set_ylabel(ylabel)
    _ticks(ax)
    if label:
        ax.text(label_x, label_y, label, transform=ax.transAxes, ha=label_ha, va=label_va, fontsize=label_fs)


def _step_sig1(span, e):
    """Paso de ticks (1 o 2 veces 10^e) para que cada tick tenga una sola cifra significativa."""
    return (2.0 if span/10.0**e >= 4.0 else 1.0)*10.0**e


def _fidelity_axis(ax, pairs_infid, fs=22, mult_x=0.0, mult_ha='left', sig1=False):
    """F en el eje y, de 1 − 1.1·máx(1 − F) a un poco más de 1: (F − 1) en unidades de 10^e,
    con el offset '×10^e + 1' arriba. sig1: ticks con una cifra significativa (−4, −2, 0);
    si no, con una cifra decimal (−4.0, −2.0, 0.0)."""
    # Nota: no se usa set_useOffset(1.0): en versiones de matplotlib donde 1.0 == True cuenta
    # como "offset automático", el offset no se aplica y todos los ticks salen como 1.0.
    m = _vmax(pairs_infid)
    ax.set_ylim(1.0 - 1.1*m, 1.0 + 0.05*m)
    e = int(np.floor(np.log10(m))) if m > 0 else 0

    def _tick(v, _):
        u = (v - 1.0)/10.0**e
        if sig1:
            return r'$0$' if abs(u) < 0.5 else rf'${u:.0f}$'
        return r'$0.0$' if abs(u) < 0.05 else rf'${u:.1f}$'

    if sig1:
        ax.yaxis.set_major_locator(ticker.MultipleLocator(_step_sig1(1.1*m, e)))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(_tick))
    _mult(ax, rf'$\times 10^{{{e}}}+1$', fs, mult_x, mult_ha)


def _sig1(ax, fs=22):
    """Eje y desde 0 con ticks de una sola cifra significativa y el multiplicador ×10^e arriba
    (la escala sale del techo actual del eje)."""
    top = ax.get_ylim()[1]
    e = int(np.floor(np.log10(top)))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(_step_sig1(top, e)))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: r'$0$' if abs(v) < 0.5*10.0**e else rf'${v/10.0**e:.0f}$'))
    _mult(ax, rf'$\times 10^{{{e}}}$', fs)


def _yaxis_fid(ax, pairs_infid, fid, fs=22, mult_x=0.0, mult_ha='left', sig1=False):
    """Eje y de una fidelidad (fid = True) o de una infidelidad (fid = False).
    sig1: ticks con una sola cifra significativa (paneles (a), (b), (d))."""
    if fid:
        _fidelity_axis(ax, pairs_infid, fs, mult_x, mult_ha, sig1=sig1)
    else:
        ax.set_ylim(0.0, 1.1*_vmax(pairs_infid))
        if sig1:
            _sig1(ax, fs)
        else:
            _sci(ax, fs)


def _ylab(braket, fid):
    return rf'${braket}$' if fid else rf'$1-{braket}$'


def _J_handles():
    return [mlines.Line2D([], [], color='gray', ls=LS[cv], lw=LW, label=rf'$J_\alpha/\omega_0={cv}$')
            for cv in cv_list]


def _catpm_handles():
    return [mlines.Line2D([], [], color=C_PLUS,  lw=LW, label=r'$|\mathrm{Cat}_+\rangle$'),
            mlines.Line2D([], [], color=C_MINUS, lw=LW, label=r'$|\mathrm{Cat}_-\rangle$')]


def _cat_handles():
    return _J_handles() + _catpm_handles()


def _legend(ax, handles, loc, handlelength=1.2, fontsize=16, **kw):
    ax.legend(handles=handles, loc=loc, ncol=1, frameon=True, edgecolor='black', framealpha=0.0,
              fancybox=False, borderpad=0.25, handlelength=handlelength, labelspacing=0.4, fontsize=fontsize,
              **kw)


PARAMS_YLABEL = 'Variational parameters'    # etiqueta del eje y del panel (d)


def _save(fig, name, svg=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name + SUFFIX + '.png')
    fig.savefig(path, bbox_inches='tight', transparent=False, dpi=300)
    if svg:
        fig.savefig(os.path.join(OUT_DIR, name + SUFFIX + '.svg'), bbox_inches='tight', transparent=False)
        fig.savefig(os.path.join(OUT_DIR, name + SUFFIX + '.pdf'), bbox_inches='tight', transparent=False)
    plt.close(fig)
    print(f'  -> {os.path.relpath(path, BASE_DIR)}' + ('  (+ .svg, .pdf)' if svg else ''))


#  CONTENIDO DE CADA PANEL (se usa en las figuras sueltas y en las 2×2)
def draw_gs(ax, S, fid, lw=LW):
    """Fidelidad (fid) o infidelidad del estado base para los tres J_α/ω0 (S = GS u OFF)."""
    pairs = [(S[cv]['x'], 1.0 - S[cv]['fid']) for cv in cv_list]
    for cv, (x, y) in zip(cv_list, pairs):
        ax.plot(x, 1.0 - y if fid else y, LS[cv], color='k', lw=lw)
    return pairs


def draw_energy(ax, GS, top_factor=1.1):
    """(E_var − E_exact)/ω0 del bloque en resonancia; techo top_factor·máx."""
    pairs = [(GS[cv]['x'], (GS[cv]['Evar'] - GS[cv]['Eex'])/omega0) for cv in cv_list]
    for cv, (x, y) in zip(cv_list, pairs):
        ax.plot(x, y, LS[cv], color='k', lw=LW)
    ax.set_ylim(0.0, top_factor*_vmax(pairs))
    _sig1(ax)


def draw_cat(ax, CAT, fid, sig1=False):
    """Fidelidad (fid) o infidelidad de los gatos proyectados, en el modo colectivo."""
    pairs = []
    for cv in cv_list:
        d = CAT[cv]
        for key, col in (('infid_p', C_PLUS), ('infid_m', C_MINUS)):
            ax.plot(d['x'], 1.0 - d[key] if fid else d[key], LS[cv], color=col, lw=LW)
            pairs.append((d['x'], d[key]))
    _yaxis_fid(ax, pairs, fid, sig1=sig1)


def draw_params(ax, PAR, handlelength=2.2, fontsize=None, loc='upper right', bbox_to_anchor=None,
                title=None):
    """η/2, −r, κ en resonancia para J_α/ω0 = CV_PARAMS (datos de cut_cat_params)."""
    d = PAR
    # sólida, discontinua y punteada, con colores que no se usan en (a)–(c)
    ax.plot(d['x'],  d['eta']/2, '-',  color=C_ETA, lw=LW, label=r'$\eta/2$')
    ax.plot(d['x'], -d['r'],     '--', color=C_R,   lw=LW, label=r'$-r$')
    ax.plot(d['x'],  d['kap'],   ':',  color=C_KAP, lw=LW, label=r'$\kappa$')
    ax.set_ylim(0.0, 1.15*_vmax([(d['x'], d['eta']/2), (d['x'], -d['r']), (d['x'], d['kap'])]))
    _sig1(ax)
    ax.legend(frameon=True, edgecolor='black', framealpha=0.0, fancybox=False, loc=loc,
              bbox_to_anchor=bbox_to_anchor, borderpad=0.6, handlelength=handlelength,
              labelspacing=0.4, fontsize=fontsize, title=title, title_fontsize=fontsize, alignment='left')


# Analytic asymptotes of the panel (d) parameters (resonance, J_α/ω0 = CV_PARAMS), drawn as wide
# translucent bands under the variational curves. Weak coupling: branch displacement JΛ/(ω0 + 2J) and
# squeezing −Jω0Λ²/[2(ω0 + 2J)²] (exact to leading order in Λ), written as η/2 and r of the
# polaron + antipolaron state at the plotted κ. Strong coupling: κ = J/(ω0Λ²) (virtual pseudospin flips).
AN_XMAX_ETA, AN_XMAX_R, AN_XMIN_KAP = 1.5, 1.55, 1.65    # ranges of the asymptotes, in Λ/√2
LW_BAND, ALPHA_BAND = 4.48, 0.35                          # width (pt) and opacity of the bands


def draw_params_analytic(ax, PAR, fontsize=None):
    """Analytic asymptotes of η/2, −r (∝ Λ, ∝ Λ²) and κ (∝ Λ⁻²) behind the curves of panel (d)."""
    d, J = PAR, CV_PARAMS
    x, L, kap = d['x'], d['Lam'], d['kap']
    mu  = J*L/(omega0 + 2*J)                              # branch displacement
    rho = -J*omega0*L**2/(2*(omega0 + 2*J)**2)            # branch squeezing
    eta2 = (mu*(1 + kap) - kap*L)/(1 - kap)
    r = rho + kap*(L - 2*eta2)**2/(1 + kap)**2
    kw = dict(ls='-', lw=LW_BAND, alpha=ALPHA_BAND, solid_capstyle='butt', zorder=1)
    m = (x > 0) & (x < AN_XMAX_ETA)
    ax.plot(x[m], eta2[m], color=C_ETA, **kw)
    m = (x > 0) & (x < AN_XMAX_R)
    ax.plot(x[m], -r[m], color=C_R, **kw)
    m = x > AN_XMIN_KAP
    ax.plot(x[m], J/(omega0*L[m]**2), color=C_KAP, **kw)
    fs = fontsize or plt.rcParams['legend.fontsize']
    ax.text(0.66, 0.29,  r'$\propto\Lambda$',      color=C_ETA, ha='right',  va='center', fontsize=fs)
    ax.text(0.68, 0.096, r'$\propto\Lambda^{2}$',  color=C_R,   ha='center', va='center', fontsize=fs)
    ax.text(3.13, 0.095, r'$\propto\Lambda^{-2}$', color=C_KAP, ha='center', va='center', fontsize=fs)


def draw_inset(ax, OFF, fid):
    """Inset de (a): estado base con δ_α = DELTA_INSET. El eje y se alarga (hacia arriba con
    1 − F, hacia abajo con F) para dejar un espacio en blanco donde va la etiqueta de δ_α."""
    pairs = draw_gs(ax, OFF, fid)
    _yaxis_fid(ax, pairs, fid, fs=INSET_FS, mult_x=-0.3)    # ylim y multiplicador (con fid, sobre los ticks)
    # ticks en y con una sola cifra significativa: 2×10^e y 4×10^e con 1 − F; −2×10^e y −4×10^e (+1) con F
    # (e: la misma del multiplicador que puso _fidelity_axis o _sci)
    e = int(np.floor(np.log10(_vmax(pairs) if fid else ax.get_ylim()[1])))
    ax.set_yticks([1.0 - 2.0*10.0**e, 1.0 - 4.0*10.0**e] if fid else [2.0*10.0**e, 4.0*10.0**e])
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: rf'${((v - 1.0) if fid else v)/10.0**e:.0f}$'))
    lo, hi = ax.get_ylim()
    if fid:
        ax.set_ylim(hi - (hi - lo)/INSET_FILL[fid], hi)
        y, va, dy = 0.0, 'bottom', 4.5
    else:
        ax.set_ylim(lo, lo + (hi - lo)/INSET_FILL[fid])
        y, va, dy = 1.0, 'top', -4.5
    # δ_α a 4.5 pt del borde, fuera de las marcas de los ticks (3 pt); con F, en INSET_FS − 4 para
    # que quepa entre las marcas de los ticks laterales (el inset de 1 − F es más ancho)
    ax.annotate(rf'$\delta_\alpha={DELTA_INSET}\,\omega_0$', (0.5, y), xycoords='axes fraction',
                xytext=(0, dy), textcoords='offset points', ha='center', va=va,
                fontsize=INSET_FS - 4 if fid else INSET_FS - 3)
    ax.set_xlim(*XLIM)
    ax.set_xticks([0, 2, 4])
    _ticks(ax, size=3, width=1.0, labelsize=INSET_FS)


#  FIGURAS SUELTAS (una por panel; SHOW_F elige F o 1 − F en (a), (c) y (e))
def fig_a(GS):
    fig, ax = plt.subplots(figsize=PANEL)
    pairs = draw_gs(ax, GS, SHOW_F)
    _yaxis_fid(ax, pairs, SHOW_F, sig1=True)
    if SHOW_F:                      # F ≈ 1 arriba a izquierda y derecha: leyenda y letra abajo
        _legend(ax, _J_handles(), 'lower left')
        _finish(ax, _ylab(GS_BRAKET, True), r'(a)', label_y=0.05, label_va='bottom')
    else:
        _legend(ax, _J_handles(), 'upper left')
        _finish(ax, _ylab(GS_BRAKET, False), r'(a)')
    _save(fig, 'appC_a_gs_fidelity' if SHOW_F else 'appC_a_gs_infidelity')


def fig_b(GS):
    fig, ax = plt.subplots(figsize=PANEL)
    draw_energy(ax, GS)
    _finish(ax, E_LABEL, r'(b)')
    _save(fig, 'appC_b_energy_error')


def fig_c(CAT):
    fig, ax = plt.subplots(figsize=PANEL)
    draw_cat(ax, CAT, SHOW_F)
    if SHOW_F:
        _legend(ax, _cat_handles(), 'lower right')
        _finish(ax, _ylab(CAT_BRAKET, True), r'(c)', label_x=0.04, label_y=0.05, label_va='bottom')
    else:
        _legend(ax, _cat_handles(), 'upper left')
        _finish(ax, _ylab(CAT_BRAKET, False), r'(c)')
    _save(fig, 'appC_c_cat_fidelity' if SHOW_F else 'appC_c_cat_infidelity')


def fig_d(PAR):
    fig, ax = plt.subplots(figsize=PANEL)
    draw_params(ax, PAR)
    _finish(ax, PARAMS_YLABEL, r'(d)', label_x=0.05)
    _save(fig, f'appC_d_params_cv{CV_PARAMS}')


def fig_e(OFF):
    fig, ax = plt.subplots(figsize=PANEL)
    pairs = draw_gs(ax, OFF, SHOW_F)
    _yaxis_fid(ax, pairs, SHOW_F)
    _finish(ax, _ylab(GS_BRAKET, SHOW_F), None)
    y, va = (0.05, 'bottom') if SHOW_F else (0.95, 'top')
    ax.text(0.95, y, rf'$\delta_\alpha={DELTA_INSET}\,\omega_0$', transform=ax.transAxes,
            ha='right', va=va, fontsize=20)
    _save(fig, f'appC_e_inset_delta{DELTA_INSET}')


#  FIGURA 2×2 DEL APÉNDICE C
def fig_2x2(GS, CAT, PAR, OFF, fid, analytic=False):
    """(a) estado base en resonancia con el inset δ_α = DELTA_INSET; (b) (E_var − E_exact)/ω0;
    (c) gatos; (d) parámetros. fid = True: fidelidades; fid = False: 1 − fidelidad."""
    fig, axs = plt.subplots(2, 2, figsize=(2*PANEL[0], 2*PANEL[1]), sharex=True)
    (ax_a, ax_b), (ax_c, ax_d) = axs

    pairs = draw_gs(ax_a, GS, fid)
    _yaxis_fid(ax_a, pairs, fid, sig1=True)
    if OFF is not None:
        x0, y0, w, h = INSET_RECT[fid]
        draw_inset(ax_a.inset_axes([x0, y0, w, h]), OFF, fid)       # δ_α va dentro del inset
    # (b): estilos de J_α/ω0, barra corta; techo un poco más alto para que la leyenda no toque el pico
    draw_energy(ax_b, GS, top_factor=1.3)
    _legend(ax_b, _J_handles(), 'upper left', handlelength=LEG_LEN/LEG_FS, fontsize=LEG_FS,
            handletextpad=0.5, borderaxespad=0.3)
    draw_cat(ax_c, CAT, fid, sig1=True)                                        # (c): ticks 0 y 1 (0 y −1 con F)
    _legend(ax_c, _catpm_handles(), 'lower left' if fid else 'upper left',     # (c): Cat_+ y Cat_−
            handlelength=LEG_LEN/LEG_FS, fontsize=LEG_FS)
    draw_params(ax_d, PAR, handlelength=LEG_LEN/LEG_FS, fontsize=LEG_FS,          # (d): η/2, −r, κ,
                loc='center right', bbox_to_anchor=(1.0, 0.56),                 # leyenda a media altura a la derecha,
                title=rf'$J_\alpha/\omega_0={CV_PARAMS}$')                       # con el J_α/ω0 del panel de título
    if analytic:                                                                # (d): analytic asymptotes (bands)
        draw_params_analytic(ax_d, PAR, LEG_FS)

    # (letra, posición del borde derecho): con fid las curvas tocan el borde superior a ambos lados,
    # así que las letras de (a) y (c) van abajo a la derecha; con 1 − F, arriba a la derecha
    lab = {ax_a: ('(a)', (0.97, 0.05, 'bottom') if fid else (0.97, 0.95, 'top')),
           ax_b: ('(b)', (0.946, 0.95, 'top')),      # un poco a la izquierda del tick de la derecha
           ax_c: ('(c)', (0.97, 0.05, 'bottom') if fid else (0.97, 0.95, 'top')),
           ax_d: ('(d)', (0.946, 0.95, 'top'))}      # arriba a la derecha, como (b)
    ylab = {ax_a: _ylab(GS_BRAKET, fid), ax_b: E_LABEL, ax_c: _ylab(CAT_BRAKET, fid), ax_d: PARAMS_YLABEL}
    for ax in axs.flat:
        text, (x, y, va) = lab[ax]
        _finish(ax, ylab[ax], text, label_x=x, label_y=y, label_va=va, xlabel=ax in axs[1],
                label_ha='right', label_fs=LETTER_FS)
    # paneles juntos: ~6 pt de blanco entre (a)/(b) y el ×10^e de (c)/(d); ~12 pt entre la columna
    # izquierda y la etiqueta del eje y de la derecha
    fig.subplots_adjust(wspace=0.22, hspace=0.157)
    _save(fig, ('appC_2x2_fidelity' if fid else 'appC_2x2_infidelity') + ('_analytic' if analytic else ''), svg=True)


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
        for fid in (False, True):
            fig_2x2(GS, CAT, PAR, OFF, fid)
        fig_2x2(GS, CAT, PAR, OFF, False, analytic=True)   # Fig. 6 with the analytic asymptotes in (d)
    report(GS, CAT, PAR, OFF)
    print(f'\nFiguras guardadas en: {OUT_DIR}')
