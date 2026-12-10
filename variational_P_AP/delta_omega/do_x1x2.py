# -*- coding: utf-8 -*-
"""
TESTIGO DE PARIDAD <X1 X2> recentrado con δω ≠ 0 (corre en keldysh; minutos). Mismo plano que la
Fig. 3(b): Λ/√2 = 1, (θ, Δ/t) ∈ [0, π/2] × [0, 2], t = ω0, con λ_i fijos y las energías vestidas
ε̃_i = 0.25 − λ_i² ω0 de δω = 0, de modo que (δ_α, J_α) son los de la Fig. 3(b) y solo cambia el campo.
Diagonalización exacta de las dos cavidades (marco LF, corte X12_M por cavidad) en los dos sectores.
Guarda en data/maps/x1x2/:
    coord_theta.txt, coord_Delta.txt
    dw{δω}/E_odd.txt, X12_odd.txt      (vector en θ: el sector impar no depende de Δ)
    dw{δω}/E_even.txt, X12_even.txt    (filas = Δ/t, columnas = θ)
plot_delta_omega.py (figura E) toma en cada punto el sector de menor energía, δE = E_e − E_o.

Uso:  python do_x1x2.py [force]
"""

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import sys
import time
import numpy as np
from joblib import Parallel, delayed

from do_core import (DW_LIST, X12_TH, X12_D, X12_LS2, X12_EPS, X12_M, TEST, DIRS, ensure_dirs,
                     x1x2_point, dw_tag)

N_JOBS = -1
OUT = os.path.join(DIRS['maps'], 'x1x2')


def run_theta(dw, th):
    """Sector impar en θ y sector par a lo largo de Δ/t (una tarea de joblib)."""
    Eo, Xo = x1x2_point('odd', th, 0.0, dw)
    Ee, Xe = np.array([x1x2_point('even', th, D, dw) for D in X12_D]).T
    return Eo, Xo, Ee, Xe


def done(dw):
    return all(os.path.exists(os.path.join(OUT, dw_tag(dw), f'{k}.txt'))
               for k in ('E_odd', 'X12_odd', 'E_even', 'X12_even'))


if __name__ == '__main__':
    force = 'force' in sys.argv[1:]
    ensure_dirs()
    os.makedirs(OUT, exist_ok=True)
    np.savetxt(os.path.join(OUT, 'coord_theta.txt'), X12_TH, fmt='%.10e', header='theta (columnas)')
    np.savetxt(os.path.join(OUT, 'coord_Delta.txt'), X12_D, fmt='%.10e', header='Delta/t (filas)')
    todo = [dw for dw in DW_LIST if force or not done(dw)]
    print(f'{"PRUEBA " if TEST else ""}TESTIGO <X1 X2>: Λ/√2 = {X12_LS2}, ε̃_i = {X12_EPS} − λ_i² ω0, '
          f'{len(X12_TH)} θ × {len(X12_D)} Δ/t, M = {X12_M}; δω/ω0 = {todo}', flush=True)
    t0 = time.time()
    for dw in todo:
        res = Parallel(n_jobs=N_JOBS)(delayed(run_theta)(dw, th) for th in X12_TH)
        d = os.path.join(OUT, dw_tag(dw))
        os.makedirs(d, exist_ok=True)
        hdr = (f'delta_omega/omega0 = {dw}, Lambda/sqrt2 = {X12_LS2}, eps~_i = {X12_EPS} - lambda_i^2 omega0, '
               f't = omega0 = 1, M = {X12_M}, marco recentrado')
        np.savetxt(os.path.join(d, 'E_odd.txt'), [r[0] for r in res], fmt='%.12e', header='E_o(theta) | ' + hdr)
        np.savetxt(os.path.join(d, 'X12_odd.txt'), [r[1] for r in res], fmt='%.12e', header='<X1 X2>_r,o(theta) | ' + hdr)
        np.savetxt(os.path.join(d, 'E_even.txt'), np.array([r[2] for r in res]).T, fmt='%.12e',
                   header='E_e | filas = Delta/t, columnas = theta | ' + hdr)
        np.savetxt(os.path.join(d, 'X12_even.txt'), np.array([r[3] for r in res]).T, fmt='%.12e',
                   header='<X1 X2>_r,e | filas = Delta/t, columnas = theta | ' + hdr)
        # resumen: signo de <X1 X2> en el estado base contra su paridad
        Eo, Xo = np.array([r[0] for r in res]), np.array([r[1] for r in res])
        Ee, Xe = np.array([r[2] for r in res]).T, np.array([r[3] for r in res]).T
        even = Ee < Eo[None, :]
        X = np.where(even, Xe, Xo[None, :])
        ok = np.abs(X) > 1e-10                       # θ = 0, π/2: <X1 X2> = 0 exacto (una cavidad desacoplada)
        fail = ok & (np.sign(X) != np.where(even, 1.0, -1.0))
        print(f'{dw_tag(dw)}: signo ≠ paridad en {fail.sum()} de {ok.sum()} puntos; '
              f'mín |<X1 X2>| = {np.abs(X[ok]).min():.2e}', flush=True)
    print(f'Tiempo: {(time.time() - t0)/60:.1f} min')
