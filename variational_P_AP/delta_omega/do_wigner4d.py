# -*- coding: utf-8 -*-
"""
WIGNER TOTAL DE DOS MODOS (corre en keldysh, después de do_states.py).

  maps: negatividad total δ_W = ½(∫|W(α1, α2)| d²α1 d²α2 − 1) de |Cat_±> en toda la malla (Λ, θ) y para
        todos los δω/ω0 de DW_4D, incluido δω = 0 (con δω = 0 debe salir plana en θ; restar punto a
        punto con la misma malla 4D cancela el error de discretización). En cada tarea (δω, fila de Λ)
        se calculan una sola vez los tensores T[g, m, n] = <m|D(2α_g)(−1)^n̂|n> de las mallas externa (T1)
        e interna (T2), y cada punto es un producto de matrices:
            W[g1, g2] = (2/π)² Σ_kl (Pᵀ T1(α_{g1}) P)_kl T2(α_{g2})_kl,
        con el modo interno (g2, la cavidad con más peso en b) interpolado en Im α antes de tomar |W|.
        Guarda data/maps/dw{δω}/{dW4, normW4}_sign{±1}.txt.
  cut:  cortes W(x1, 0, x2, 0) y W(0, p1, 0, p2) de |Cat_+> en Λ/√2 = 3, θ = π/4 para cada δω
        (data/cuts/Wcut_{real, imag}_dw{δω}_sign+1.txt).

Paralelización: una tarea por (δω, fila de Λ), N_JOBS a la vez, cada una con THREADS hilos de BLAS.

Uso:  python do_wigner4d.py            (cut y maps)
      python do_wigner4d.py cut        (solo el corte, segundos)
      python do_wigner4d.py maps force (recalcula las filas ya guardadas)
En el clúster:  nohup python do_wigner4d.py > do_wigner4d.log 2>&1 &
"""

import os
import sys
import time
import numpy as np
from joblib import Parallel, delayed

from do_core import (DW_LIST, DW_4D, SIGNS_4D, LAM, LAM_S2, THETA, TEST, DIRS, W4, X_PAD4,
                     ensure_dirs, row_states_path, trim, orient, build_w4d, wigner4d_negativity,
                     wigner4d_cut, save_map, save_coords, dw_tag, idx_of)

N_JOBS  = 32       # tareas (δω, fila de Λ) en paralelo
THREADS = 4        # hilos de BLAS por trabajo (N_JOBS·THREADS ≤ núcleos)
CUT_LS2, CUT_TH, CUT_N = 3.0, 0.25*np.pi, 201


def _par():
    """Backend loky con THREADS hilos de BLAS por proceso (joblib nuevo o viejo)."""
    import joblib
    n = min(N_JOBS, os.cpu_count() or 1)
    th = max(1, min(THREADS, (os.cpu_count() or 1)//n))
    try:
        return joblib.parallel_config(backend='loky', inner_max_num_threads=th), n, th
    except AttributeError:
        return joblib.parallel_backend('loky', inner_max_num_threads=th), n, th


def tmp_path(dw, iL):
    return os.path.join(DIRS['tmp'], f'w4d_{dw_tag(dw)}_row_{iL:02d}.npz')


def run_task(dw, iL, force=False):
    """Una fila de Λ y un δω: los dos gatos en todos los θ (T se calcula una vez por tarea)."""
    out = tmp_path(dw, iL)
    if os.path.exists(out) and not force:
        return out
    t0 = time.time()
    with np.load(row_states_path(dw, iL)) as Z:
        P = {(sg, ith): orient(trim(Z['P_plus' if sg > 0 else 'P_minus'][ith]), THETA[ith])
             for sg in SIGNS_4D for ith in range(len(THETA))}
    nT = max(Q.shape[0] for Q in P.values())
    G = build_w4d(LAM[iL], nT)
    data = {}
    for sg in SIGNS_4D:
        r = [wigner4d_negativity(P[(sg, ith)], G) for ith in range(len(THETA))]
        data[f'dW4_sign{sg:+d}'] = np.array([v[0] for v in r])
        data[f'normW4_sign{sg:+d}'] = np.array([v[1] for v in r])
    tmp = out[:-4] + '_tmp.npz'
    np.savez(tmp, nT=nT, **data)
    os.replace(tmp, out)
    print(f'  {dw_tag(dw)} fila {iL:2d} (Λ/√2 = {LAM_S2[iL]:.3f}): n ≤ {nT}, malla externa '
          f'{G["xs"].size}×{G["po"].size}, interna {G["xs"].size}×{G["pi"].size}, {time.time() - t0:.0f} s', flush=True)
    return out


def assemble():
    for dw in DW_4D:
        for sg in SIGNS_4D:
            for key, what in (('dW4', 'negatividad total delta_W de la Wigner de dos modos'),
                              ('normW4', 'integral de la Wigner de dos modos (debe ser 1)')):
                A = np.zeros((len(LAM), len(THETA)))
                for iL in range(len(LAM)):
                    with np.load(tmp_path(dw, iL)) as Z:
                        A[iL] = Z[f'{key}_sign{sg:+d}']
                save_map(dw, f'{key}_sign{sg:+d}', A,
                         f'{what}, |Cat_{"+" if sg > 0 else "-"}>, malla 4D {W4} (unidades de alpha)')


def run_cut():
    """Cortes x1–x2 (lóbulos) y p1–p2 (franjas) de |Cat_+> en Λ/√2 = CUT_LS2, θ = π/4, para cada δω."""
    iL, ith = idx_of(LAM_S2, CUT_LS2), idx_of(THETA, CUT_TH)
    X = 0.5*LAM[iL] + X_PAD4
    us = np.linspace(-X, X, CUT_N)
    np.savetxt(os.path.join(DIRS['cuts'], 'Wcut_u.txt'), us, fmt='%.10e',
               header=f'malla (unidades de alpha) de los cortes; Lambda/sqrt2 = {CUT_LS2}, theta = pi/4')
    for dw in DW_LIST:
        with np.load(row_states_path(dw, iL)) as Z:
            Q = trim(Z['P_plus'][ith])
        for plane, what in (('real', 'W(Re a1, 0, Re a2, 0)'), ('imag', 'W(0, Im a1, 0, Im a2)')):
            W = wigner4d_cut(Q, us, plane)
            np.savetxt(os.path.join(DIRS['cuts'], f'Wcut_{plane}_{dw_tag(dw)}_sign+1.txt'), W, fmt='%.10e',
                       header=(f'{what} de |Cat_+>, delta_omega/omega0 = {dw}, Lambda/sqrt2 = {CUT_LS2}, '
                               f'theta = pi/4 | filas = modo 2, columnas = modo 1 (Wcut_u.txt) | '
                               f'W(alpha1, alpha2) = (2/pi)^2 <Pi1 Pi2>, integral en d2a1 d2a2 = 1'))
            print(f'  corte {plane} {dw_tag(dw)}: W ∈ [{W.min():.3f}, {W.max():.3f}]', flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    force = 'force' in args
    modes = [a for a in args if a in ('cut', 'maps')] or ['cut', 'maps']
    ensure_dirs()
    save_coords()
    missing = [(dw, iL) for dw in DW_LIST for iL in range(len(LAM)) if not os.path.exists(row_states_path(dw, iL))]
    if missing:
        print(f'Faltan {len(missing)} filas de estados (p. ej. {missing[0]}): corre primero do_states.py')
        sys.exit(1)
    if 'cut' in modes:
        print('CORTE W(x1, 0, x2, 0):', flush=True)
        run_cut()
    if 'maps' in modes:
        cfg, n, th = _par()
        print(f'{"PRUEBA " if TEST else ""}WIGNER 4D: δω/ω0 = {DW_4D}, gatos {SIGNS_4D}, {len(LAM)} filas × '
              f'{len(THETA)} θ; malla {W4}; {n} trabajos a la vez × {th} hilos', flush=True)
        t0 = time.time()
        with cfg:
            # las filas de Λ grande (las más caras) primero, para repartir mejor la carga
            tasks = [(dw, iL) for iL in reversed(range(len(LAM))) for dw in DW_4D]
            Parallel(n_jobs=n, verbose=5)(delayed(run_task)(dw, iL, force) for dw, iL in tasks)
        print(f'\nTiempo: {(time.time() - t0)/60:.1f} min')
        assemble()
        for dw in DW_4D:
            for sg in SIGNS_4D:
                A = np.loadtxt(os.path.join(DIRS['maps'], dw_tag(dw), f'dW4_sign{sg:+d}.txt'))
                Nm = np.loadtxt(os.path.join(DIRS['maps'], dw_tag(dw), f'normW4_sign{sg:+d}.txt'))
                print(f'{dw_tag(dw)} sign{sg:+d}:  δ_W ∈ [{A.min():.4f}, {A.max():.4f}],  '
                      f'∫W ∈ [{Nm.min():.6f}, {Nm.max():.6f}]'
                      + (f',  variación máx en θ = {np.ptp(A, axis=1).max():.1e}' if dw == 0 else ''))
    print('Datos listos: copia data/maps, data/cuts y data/checks al PC y corre plot_delta_omega.py')
