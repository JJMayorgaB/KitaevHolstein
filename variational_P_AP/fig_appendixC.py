# -*- coding: utf-8 -*-
"""
DATOS del inset del panel (a) de la figura del Apéndice C (benchmark exacto vs variacional fuera
de resonancia): barrido en Λ del bloque H_α con campo longitudinal fijo δ_α = DELTA (0.5 por
defecto), para J_α/ω0 = 0.5, 1.0, 1.5, con
    [PAPS]  el ansatz (P+AP)S de variational_P_AP.py (minimize_sector; con δ_α ≠ 0 usa el
            funcional general de 6 parámetros, con pulido de Newton y variación mínima si hay JAX)
    [exact] la diagonalización exacta del bloque (exact_ground, corte _Mof_Lam)
Pensado para correr en el clúster (keldysh); las figuras las hace plot_fig_appendixC.py.

Bloque en la base {|↑>, |↓>} (convención de las notas):
    H_α = [[ ε + ω0 b†b , J D(Λ) ], [ J D(Λ)† , ε' + ω0 b†b ]],   δ_α = (ε − ε')/2
Aquí ε = +δ_α y ε' = −δ_α, es decir ε̃_+ = 0: la energía guardada es la del bloque, sin constante.
H_α(δ) y H_α(−δ) son unitariamente equivalentes (paridad de Rabi), así que basta δ_α > 0.
La malla en Λ es LAM_F2 de variational_P_AP.py, la misma de los paneles (a), (b) y (d).

Los paneles (a)–(d) usan datos que ya existen y NO se recalculan aquí:
    (a), (b), (d): Figures/anstaz/data/sweep_odd_cv*.txt        (variational_P_AP.py, δ_o = 0)
    (c)          : Figures/cat/data/cat_PAPS/sweep_cut_cv*.txt   (variational_P_AP_cat.py)

PANEL (d), κ CUANDO Λ → 0 (modo "kappa"): en el barrido 'params' de variational_P_AP_cat.py el
primer punto no tiene punto anterior, y entre semillas casi degeneradas ganó κ ≈ 0, mientras que
desde Λ/√2 ≈ 0.05 la continuación sigue κ ≈ 0.15 (en ese valle la energía no fija κ). Este modo
rehace los puntos con Λ/√2 < X_FIX con la MISMA regla de variación mínima (minimize_cat), pero
recorriendo Λ hacia atrás desde el primer punto con Λ/√2 ≥ X_FIX, que sirve de punto anterior.
Un punto nuevo se acepta solo si E_nuevo ≤ E_original + 1.01·δ (δ = MV_DELTA_REL·|E|, la misma
holgura con la que _min_variation acepta sus soluciones); si no, se
conserva el original. Se guardan los dos (nuevo y original) y las infidelidades de los gatos.

Uso:
    python fig_appendixC.py               # δ_α = 0.5
    python fig_appendixC.py 0.3           # otro δ_α
    python fig_appendixC.py 0.5 force     # recalcula aunque los .txt ya existan
    python fig_appendixC.py kappa         # solo el panel (d): κ en Λ/√2 < X_FIX (segundos)
En el clúster, para que siga corriendo al cerrar la sesión:
    nohup python fig_appendixC.py > fig_appendixC.log 2>&1 &
Los .txt se guardan en Figures/appendixC/data/sweep_delta{δ}_cv{J}.txt, con las mismas columnas
que los sweep_*.txt de variational_P_AP.py, y no se recalculan si ya existen.
"""

import os
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')

# (P+AP)S y exacto, convención de las notas: exactamente las mismas funciones de producción
from variational_P_AP import (minimize_sector, exact_ground, closed_ABC, weights_2x2, var_states,
                              energy_fock, get_ops, _Mof_Lam, LAM_F2, cv_list, omega0, KAP_MAX,
                              X_NAMES, SCALARS, HAS_JAX, POLISH, MIN_VARIATION, MV_DELTA_REL)

#  PARÁMETROS
N_JOBS        = -1            # núcleos para joblib (-1 = todos; aquí hay un trabajo por J_α/ω0)
DELTA_DEFAULT = 0.5           # δ_α del inset (en unidades de ω0)
SECTOR        = 'odd'         # solo fija el orden de las semillas de minimize_sector
R_MAX         = 1.5           # cota de r en _bounds de variational_P_AP.py
X_FIX         = 0.2           # modo kappa: se rehacen los puntos con Λ/√2 < X_FIX
CV_FIX        = 1.0           # modo kappa: J_α/ω0 del panel (d)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(BASE_DIR, 'Figures', 'appendixC')
DATA_DIR = os.path.join(OUT_DIR, 'data')                # datos que lee plot_fig_appendixC.py

COLUMNS = ('Lam',) + X_NAMES + SCALARS + tuple(n + '_raw' for n in X_NAMES)


def data_path(delta, cv):
    return os.path.join(DATA_DIR, f'sweep_delta{delta}_cv{cv}.txt')


#  BARRIDO EN Λ CON δ_α FIJO (misma estructura que sweep_Lambda de variational_P_AP.py)
def sweep_delta(delta, cv, Lam_arr):
    """Barrido en Λ con continuación (warm start), bloque con ε = +δ, ε' = −δ, J = cv."""
    eps, epsp, J = +delta, -delta, cv
    n    = len(Lam_arr)
    X    = np.full((6, n), np.nan)
    Xraw = np.full((6, n), np.nan)
    out  = {k: np.full(n, np.nan) for k in SCALARS}
    warm = None
    t0   = time.time()
    for k, Lam in enumerate(Lam_arr):
        M = _Mof_Lam(Lam)
        info = {}
        E, x = minimize_sector(SECTOR, eps, epsp, J, Lam, warm, info)
        warm = x
        X[:, k], Xraw[:, k] = x, info['x_raw']
        ops = get_ops(M)
        A, B, C = closed_ABC(x, eps, epsp, J, Lam)
        c1, c2  = weights_2x2(A, B, C)
        pu, pd  = var_states(x, Lam, ops)
        E0, psi_ex = exact_ground(eps, epsp, J, Lam, M)
        psi_var = np.concatenate([c1*pu, c2*pd])
        out['Evar'][k]  = E
        out['Eex'][k]   = E0
        out['Efock'][k] = energy_fock(x, eps, epsp, J, Lam, ops)
        out['fid'][k]   = abs(psi_ex @ psi_var)**2
        out['rel'][k]   = abs(E - E0)/abs(E0) if abs(E0) > 1e-12 else np.nan
        out['leak'][k]  = max(np.sum(pu[-5:]**2), np.sum(pd[-5:]**2))
        out['cu'][k], out['cd'][k] = c1, c2
        out['Eraw'][k], out['Epol'][k] = info['E_raw'], info['E_pol']
        Ar, Br, Cr = closed_ABC(info['x_raw'], eps, epsp, J, Lam)
        r1, r2     = weights_2x2(Ar, Br, Cr)
        pur, pdr   = var_states(info['x_raw'], Lam, ops)
        out['fid_raw'][k] = abs(psi_ex @ np.concatenate([r1*pur, r2*pdr]))**2
    print(f'  δ_α = {delta}, J/ω0 = {cv}: {n} puntos en {(time.time() - t0)/60:.1f} min', flush=True)
    return dict(X=X, Xraw=Xraw, **out)


#  GUARDADO Y LECTURA (.txt)
def save_sweep(delta, cv, d, Lam_arr):
    A = np.column_stack([Lam_arr] + list(d['X']) + [d[k] for k in SCALARS] + list(d['Xraw']))
    np.savetxt(data_path(delta, cv), A, fmt='%.16e',
               header=(f'barrido en Lambda (malla LAM_F2), bloque con delta_alpha = {delta} '
                       f'(eps = {delta}, epsp = {-delta}), J/omega0 = {cv}, omega0 = {omega0}\n'
                       + ' '.join(COLUMNS)))


def load_sweep(delta, cv):
    path = data_path(delta, cv)
    with open(path, encoding='utf-8') as f:
        names = [ln for ln in f if ln.startswith('#')][-1][1:].split()
    A = np.loadtxt(path, ndmin=2)
    return {k: A[:, i] for i, k in enumerate(names)}


#  PANEL (d): κ CUANDO Λ → 0, CONTINUACIÓN DE VARIACIÓN MÍNIMA HACIA ATRÁS
KAPPA_COLUMNS = ('Lam', 'eta', 'r', 'kap', 'Evar', 'Eex', 'infid_p', 'infid_m',
                 'Evar_old', 'eta_old', 'r_old', 'kap_old', 'infid_p_old', 'infid_m_old', 'accepted')


def kappa_path(cv):
    return os.path.join(DATA_DIR, f'params_smallLam_cv{cv}.txt')


def fix_kappa(cv=CV_FIX, x_fix=X_FIX):
    import variational_P_AP_cat as vc          # funciones de producción del gato (δ_α = 0)
    _hr(f'PANEL (d): barrido params, J/ω0 = {cv}, puntos con Λ/√2 < {x_fix} (hacia atrás)')
    print(f'JAX = {vc.HAS_JAX}   variación mínima = {vc.HAS_JAX and vc.MIN_VARIATION}')
    if not (vc.HAS_JAX and vc.MIN_VARIATION):
        print('Sin JAX no hay variación mínima: este modo no tiene sentido. Se detiene.')
        return
    src = os.path.join(vc.DATA_DIR, f'sweep_params_cv{cv}.txt')
    with open(src, encoding='utf-8') as f:
        names = [ln for ln in f if ln.startswith('#')][-1][1:].split()
    A = np.loadtxt(src, ndmin=2)
    c = {k: A[:, i] for i, k in enumerate(names)}
    x = c['Lam']/np.sqrt(2.0)
    K = np.where(x < x_fix)[0]
    k0 = K[-1] + 1                                # primer punto con Λ/√2 ≥ X_FIX: punto anterior
    warm = np.array([c['eta'][k0], c['r'][k0], c['kap'][k0]])
    print(f'punto de partida: Λ/√2 = {x[k0]:.4f}, (η, r, κ) = ({warm[0]:.5f}, {warm[1]:.5f}, {warm[2]:.5f})')
    rows = []
    for k in K[::-1]:
        Lam = c['Lam'][k]
        E, xv = vc.minimize_cat(Lam, cv, warm, {})
        xv = np.asarray(xv, float)
        lam1, lam2 = vc._lam12_from_Lam_rho(Lam, vc.RHO)
        M = vc._Mof_Lam(Lam)
        Ee, vec, _ = vc.E_cat_exact(lam1, lam2, cv, M=M)
        ov_p, _, _ = vc._cat_overlap(lam1, lam2, xv, vec, M, sign=+1)
        ov_m, _, _ = vc._cat_overlap(lam1, lam2, xv, vec, M, sign=-1)
        E_old = c['Evar'][k]
        ok = E <= E_old + 1.01*max(vc.MV_DELTA_REL*abs(E_old), 1e-14)    # la holgura de _min_variation
        x_old = np.array([c['eta'][k], c['r'][k], c['kap'][k]])
        rows.append([Lam, *xv, E, Ee, 1.0 - ov_p**2, 1.0 - ov_m**2,
                     E_old, *x_old, c['infid_p'][k], c['infid_m'][k], float(ok)])
        print(f'Λ/√2 = {x[k]:.4f}:  κ {x_old[2]:.5f} -> {xv[2]:.5f}   η/2 {x_old[0]/2:.5f} -> {xv[0]/2:.5f}'
              f'   E_nuevo - E_orig = {E - E_old:+.1e}   Δ(1-F_+) = {(1.0 - ov_p**2) - c["infid_p"][k]:+.1e}'
              f'   Δ(1-F_-) = {(1.0 - ov_m**2) - c["infid_m"][k]:+.1e}   {"aceptado" if ok else "RECHAZADO"}')
        warm = xv if ok else x_old
    np.savetxt(kappa_path(cv), np.array(rows[::-1]), fmt='%.16e',
               header=(f'barrido params rehecho hacia atras en Lambda/sqrt2 < {x_fix} (variacion minima), '
                       f'J/omega0 = {cv}, rho = {vc.RHO}\n' + ' '.join(KAPPA_COLUMNS)))
    print(f'\nGuardado: {os.path.relpath(kappa_path(cv), BASE_DIR)}'
          f'   ({int(sum(r[-1] for r in rows))}/{len(rows)} puntos aceptados)')


#  TESTS IMPRESOS (los de tests_post de variational_P_AP.py que aplican aquí)
def _hr(title):
    print('\n' + '='*72 + f'\n {title}\n' + '='*72)


def tests_post(delta):
    _hr(f'TESTS POSTERIORES (δ_α = {delta})')
    for cv in cv_list:
        if not os.path.exists(data_path(delta, cv)):
            print(f'J/ω0={cv}: sin datos')
            continue
        c = load_sweep(delta, cv)
        x = c['Lam']/np.sqrt(2.0)
        gap = c['Evar'] - c['Eex']
        inf = 1.0 - c['fid']
        kap = np.array([c['kap_up'], c['kap_dn']])
        r   = np.array([c['r_up'], c['r_dn']])
        print(f'[T5] J/ω0={cv}:  min(E_var - E_ex) = {np.nanmin(gap):+.2e}'
              f'   violaciones de la cota variacional (< -1e-9) = {int(np.sum(gap < -1e-9))}')
        print(f'[T6] J/ω0={cv}:  máx|E_cerrada - E_Fock| en el óptimo = '
              f'{np.nanmax(np.abs(c["Evar"] - c["Efock"])):.2e}')
        print(f'[T7] J/ω0={cv}:  máx. peso en los 5 últimos niveles de Fock = {np.nanmax(c["leak"]):.2e}')
        print(f'[T7] J/ω0={cv}:  κ ∈ [{np.nanmin(kap):+.3f}, {np.nanmax(kap):+.3f}]'
              f'   puntos con κ en la cota superior ({KAP_MAX}) = {int(np.sum(np.any(kap > KAP_MAX - 1e-6, axis=0)))}'
              f'   en la inferior (0) = {int(np.sum(np.any(kap < 1e-6, axis=0)))}'
              f'   puntos con |r| en la cota ({R_MAX}) = {int(np.sum(np.any(np.abs(r) > R_MAX - 1e-6, axis=0)))}')
        k = int(np.nanargmax(inf))
        print(f'[F]  J/ω0={cv}:  máx(1 - F) = {inf[k]:.3e} en Λ/√2 = {x[k]:.3f}'
              f'   máx ΔE/ω0 = {np.nanmax(gap)/omega0:.3e}'
              f'   máx|F - F_LBFGSB| = {np.nanmax(np.abs(c["fid"] - c["fid_raw"])):.1e}')
        print(f'[T10] J/ω0={cv}:  pulido: E_pol - E_LBFGSB ∈ '
              f'[{np.nanmin(c["Epol"] - c["Eraw"]):+.1e}, {np.nanmax(c["Epol"] - c["Eraw"]):+.1e}]'
              f'   variación mínima: máx (E - E_pol)/|E_pol| = '
              f'{np.nanmax((c["Evar"] - c["Epol"])/np.abs(c["Epol"])):.1e} (δ = {MV_DELTA_REL:.0e})')


#  EJECUCIÓN
if __name__ == '__main__':
    args  = sys.argv[1:]
    os.makedirs(DATA_DIR, exist_ok=True)
    if 'kappa' in args:
        fix_kappa()
        sys.exit(0)
    force = 'force' in args
    nums  = [a for a in args if a != 'force']
    delta = float(nums[0]) if nums else DELTA_DEFAULT

    _hr(f'APÉNDICE C: barrido con δ_α = {delta}, J/ω0 = {cv_list}, {len(LAM_F2)} valores de Λ')
    print(f'JAX = {HAS_JAX}   pulido de Newton = {HAS_JAX and POLISH}   '
          f'variación mínima = {HAS_JAX and MIN_VARIATION}')
    if not HAS_JAX:
        print('AVISO: sin JAX no hay pulido de Newton ni variación mínima; los datos de (a)-(d) '
              'se generaron con ambos. Instala jax en el clúster antes de correr.')

    todo = [cv for cv in cv_list if force or not os.path.exists(data_path(delta, cv))]
    for cv in cv_list:
        if cv not in todo:
            print(f'J/ω0={cv}: ya existe {os.path.relpath(data_path(delta, cv), BASE_DIR)}, se omite '
                  f'(usa "force" para recalcular)')
    if todo:
        t0  = time.time()
        res = Parallel(n_jobs=N_JOBS, verbose=5)(
            delayed(sweep_delta)(delta, cv, LAM_F2) for cv in todo)
        for cv, d in zip(todo, res):
            save_sweep(delta, cv, d, LAM_F2)
        print(f'\nTiempo total: {(time.time() - t0)/60:.1f} min')

    tests_post(delta)
    print(f'\nDatos guardados en: {DATA_DIR}')
    print('Figuras (en el PC, tras copiar los .txt): python plot_fig_appendixC.py')
