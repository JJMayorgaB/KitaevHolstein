# -*- coding: utf-8 -*-
"""
ESTADOS del estudio δω ≠ 0 (corre en keldysh): para cada δω/ω0 de DW_LIST y cada (Λ, θ) de la malla,
estado base exacto del sector impar (marco LF, sweet spot) y gatos |Cat_±> recentrados en las
cavidades físicas. Un archivo por fila de Λ:
    data/states/dw{δω}/row_{iL}.npz    P_plus, P_minus (nθ × 85 × 85) y los escalares del estado base
(≈ 490 MB en total; se quedan en keldysh). Al final escribe los mapas del estado base en
data/maps/dw{δω}/:  E0, s, gap, m (= <b†b>_LF), BB_gs (= <B†B>_LF), p_plus, p_minus, loss.

Uso:  python do_states.py            (las filas ya guardadas no se recalculan)
      python do_states.py force      (recalcula todo)
En el clúster:  nohup python do_states.py > do_states.log 2>&1 &
"""

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import sys
import time
import numpy as np
from joblib import Parallel, delayed

from do_core import (DW_LIST, LAM, LAM_S2, THETA, NPH, M_PH, TEST, ensure_dirs, state_point,
                     row_states_path, save_map, save_coords, dw_tag)

N_JOBS  = -1
SCALARS = ('E0', 's', 'gap', 'm', 'BB_lf', 'loss', 'p_plus', 'p_minus')


def run_row(dw, iL, force=False):
    path = row_states_path(dw, iL)
    if os.path.exists(path) and not force:
        return path
    nth = len(THETA)
    Pp = np.zeros((nth, NPH, NPH))
    Pm = np.zeros((nth, NPH, NPH))
    sc = {k: np.zeros(nth) for k in SCALARS}
    for ith, th in enumerate(THETA):
        st = state_point(LAM[iL], th, dw)
        Pp[ith], Pm[ith] = st['P'][+1], st['P'][-1]
        for k in ('E0', 's', 'gap', 'm', 'BB_lf', 'loss'):
            sc[k][ith] = st[k]
        sc['p_plus'][ith], sc['p_minus'][ith] = st['p'][+1], st['p'][-1]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + '_tmp.npz'
    np.savez(tmp, P_plus=Pp, P_minus=Pm, Lam=LAM[iL], theta=THETA, dw=dw, **sc)
    os.replace(tmp, path)                            # el .npz solo aparece completo
    return path


def assemble(dw):
    maps = {k: np.zeros((len(LAM), len(THETA))) for k in SCALARS}
    for iL in range(len(LAM)):
        with np.load(row_states_path(dw, iL)) as Z:
            for k in SCALARS:
                maps[k][iL] = Z[k]
    what = dict(E0='energía del estado base (bloque impar, sin constante)',
                s='autovalor de S\' = s_x(-1)^(m1+m2) del estado base (m_i fotones)',
                gap='E(-s) - E(s): separación con la otra paridad de Rabi',
                m='<b^dag b> del estado base en el marco LF',
                BB_lf='<B^dag B> del estado base (marco LF = laboratorio recentrado)',
                loss='1 - ||R1||^2 - ||R2||^2 (pérdida por truncación al recentrar)',
                p_plus='probabilidad de proyección a |Cat_+>', p_minus='probabilidad de proyección a |Cat_->')
    for k in SCALARS:
        save_map(dw, 'BB_gs' if k == 'BB_lf' else k, maps[k], what[k])
    return maps


if __name__ == '__main__':
    force = 'force' in sys.argv[1:]
    ensure_dirs()
    save_coords()
    tasks = [(dw, iL) for dw in DW_LIST for iL in range(len(LAM))]
    print(f'{"PRUEBA " if TEST else ""}ESTADOS: δω/ω0 = {DW_LIST}, {len(LAM)} Λ (Λ/√2 = {LAM_S2[0]}…{LAM_S2[-1]}) '
          f'× {len(THETA)} θ ∈ [0, π/2], M = {M_PH}, relleno {NPH}; {len(tasks)} filas', flush=True)
    t0 = time.time()
    Parallel(n_jobs=N_JOBS, verbose=5)(delayed(run_row)(dw, iL, force) for dw, iL in tasks)
    print(f'\nTiempo: {(time.time() - t0)/60:.1f} min')
    for dw in DW_LIST:
        mp = assemble(dw)
        print(f'{dw_tag(dw)}:  s ∈ {sorted({int(v) for v in mp["s"].ravel()})},  gap mín = {mp["gap"].min():.1e},  '
              f'max |pérdida| = {np.abs(mp["loss"]).max():.1e},  <B†B>_GS máx = {mp["BB_lf"].max():.2e},  '
              f'p+ ∈ [{mp["p_plus"].min():.3f}, {mp["p_plus"].max():.3f}]')
    print('Siguiente paso: python do_resources.py')
