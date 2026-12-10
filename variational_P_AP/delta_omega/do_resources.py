# -*- coding: utf-8 -*-
"""
RECURSOS de los gatos |Cat_±> (corre en keldysh, después de do_states.py): para cada δω/ω0 y cada
(Λ, θ), entropía S(ρ1), negatividad logarítmica E_N, negatividades marginales δ1, δ2 (con ∫W1, ∫W2),
<B†B> y paridad fotónica conjunta <(−1)^{m1+m2}>. La malla de Wigner es la de los mapas de la Fig. 5
(wigner_grid de information_resources_heatmap.py). Guarda en data/maps/dw{δω}/:
    {S, EN, rank, d1, d2, norm1, norm2, BB, parity}_sign{+1, -1}.txt     (filas = Λ, columnas = θ)
Resultados parciales por fila en data/tmp/ (si el trabajo se corta, al relanzar no se repiten).

Uso:  python do_resources.py [force]
En el clúster:  nohup python do_resources.py > do_resources.log 2>&1 &
"""

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import sys
import time
import numpy as np
from joblib import Parallel, delayed

from do_core import (DW_LIST, LAM, THETA, SIGNS, TEST, DIRS, ensure_dirs, row_states_path, wigner_grid,
                     cat_resources, save_map, save_coords, dw_tag)

N_JOBS = -1
KEYS   = ('S', 'EN', 'rank', 'd1', 'd2', 'norm1', 'norm2', 'BB', 'parity')
WHAT   = dict(S='entropía de entrelazamiento S(rho_1) (log2)', EN='negatividad logarítmica E_N (log2)',
              rank='rango efectivo de rho_1 (autovalores > 1e-4)', d1='negatividad marginal delta_1',
              d2='negatividad marginal delta_2', norm1='integral de W_1 (debe ser 1)',
              norm2='integral de W_2 (debe ser 1)', BB='<B^dag B> del gato (laboratorio recentrado)',
              parity='<(-1)^(m1+m2)> del gato (paridad fotónica conjunta)')


def tmp_path(dw, iL):
    return os.path.join(DIRS['tmp'], f'res_{dw_tag(dw)}_row_{iL:02d}.npz')


def run_row(dw, iL, force=False):
    out = tmp_path(dw, iL)
    if os.path.exists(out) and not force:
        return out
    xv, pv = wigner_grid(LAM[iL])
    R = {(k, sg): np.zeros(len(THETA)) for k in KEYS for sg in SIGNS}
    with np.load(row_states_path(dw, iL)) as Z:
        P = {+1: Z['P_plus'], -1: Z['P_minus']}
    for ith, th in enumerate(THETA):
        for sg in SIGNS:
            r = cat_resources(P[sg][ith], th, xv, pv)
            for k in KEYS:
                R[(k, sg)][ith] = r[k]
    tmp = out[:-4] + '_tmp.npz'
    np.savez(tmp, **{f'{k}_sign{sg:+d}': v for (k, sg), v in R.items()})
    os.replace(tmp, out)
    return out


def assemble(dw):
    maps = {}
    for sg in SIGNS:
        for k in KEYS:
            A = np.zeros((len(LAM), len(THETA)))
            for iL in range(len(LAM)):
                with np.load(tmp_path(dw, iL)) as Z:
                    A[iL] = Z[f'{k}_sign{sg:+d}']
            save_map(dw, f'{k}_sign{sg:+d}', A, WHAT[k] + f', |Cat_{"+" if sg > 0 else "-"}>')
            maps[(k, sg)] = A
    return maps


if __name__ == '__main__':
    force = 'force' in sys.argv[1:]
    ensure_dirs()
    save_coords()
    missing = [(dw, iL) for dw in DW_LIST for iL in range(len(LAM)) if not os.path.exists(row_states_path(dw, iL))]
    if missing:
        print(f'Faltan {len(missing)} filas de estados (p. ej. {missing[0]}): corre primero do_states.py')
        sys.exit(1)
    tasks = [(dw, iL) for dw in DW_LIST for iL in range(len(LAM))]
    print(f'{"PRUEBA " if TEST else ""}RECURSOS: {len(tasks)} filas × {len(THETA)} θ × {len(SIGNS)} gatos', flush=True)
    t0 = time.time()
    Parallel(n_jobs=N_JOBS, verbose=5)(delayed(run_row)(dw, iL, force) for dw, iL in tasks)
    print(f'\nTiempo: {(time.time() - t0)/60:.1f} min')
    for dw in DW_LIST:
        mp = assemble(dw)
        s_map = np.loadtxt(os.path.join(DIRS['maps'], dw_tag(dw), 's.txt'))
        dev = max(np.abs(mp[('parity', sg)] + sg*s_map).max() for sg in SIGNS)
        nmin = min(mp[(k, sg)].min() for k in ('norm1', 'norm2') for sg in SIGNS)
        print(f'{dw_tag(dw)}:  max |<Π12> − (−sign·s)| = {dev:.1e},  mín ∫W_i = {nmin:.5f},  '
              f'S máx = {max(mp[("S", sg)].max() for sg in SIGNS):.3f},  '
              f'<B†B>_Cat máx = {max(mp[("BB", sg)].max() for sg in SIGNS):.2e}')
    print('Siguiente paso: python do_wigner4d.py')
