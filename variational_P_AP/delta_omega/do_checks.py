# -*- coding: utf-8 -*-
"""
VALIDACIONES del estudio δω ≠ 0, antes de lanzar los mapas (corre en keldysh, unos minutos).
Escribe data/checks/checks_summary.txt con cada valor, su tolerancia y PASS/FAIL.

  C1  regresión: con δω = 0, δ1, δ2, E_N y S de los gatos coinciden con los círculos exactos de la
      Fig. 5(d) (marginal_negativity_vs_theta_exact_sign±1_cv1.0_{2√2, 3√2}.txt), misma malla de Wigner
  C2  paridad conjunta de los fotones: <(−1)^{m1+m2}> = −sign·s = ±1 en los gatos, también con δω ≠ 0
  C3  simetría: (θ, δω) y (π/2 − θ, −δω) dan lo mismo con δ1 ↔ δ2 (intercambio de cavidades)
  C4  teoría de perturbaciones: <B†B>_GS ≤ (δω/ω0)² sin²2θ m(δω = 0) para δω/ω0 ≤ 0.1, escalamiento
      ∝ δω² (entre δω/ω0 = 0.01 y 0.02; a δω mayor el canal cos 2θ añade términos de orden δω³), e identidad
      de marcos <B†B>_LF = p+ <B†B>_Cat+ + p− <B†B>_Cat−
  C5  corte: M = 75 (relleno 85) contra M = 90 (relleno 100) en δω/ω0 = 0.9, Λ/√2 = 4
  C6  Wigner 4D: (a) el tensor T contra wigner_joint_cut_exact en un corte; (b) con δω = 0 la δ_W total
      es plana en θ e igual a la del gato de un modo (negativity_exact_cv1.0.txt, Fig. 4(c)) en
      Λ/√2 = 2; (c) en Λ/√2 = 4, contra el gato de un modo en una malla fina
  C7  testigo <X1 X2>: (a) con δω = 0, E y <X1 X2>_r coinciden con la diagonalización exacta de
      laboratorio de X1X2_theta_delta.py (validation_eps10.25_eps20.25_L1_t1_PAPS.txt);
      (b) corte M = 30 vs 40 en δω/ω0 = 0.9; (c) simetría δω → −δω, θ → π/2 − θ

Uso:  python do_checks.py            (o con DO_TEST=1 para escribir en data_test/)
"""

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')

import time
import numpy as np

from do_core import (SQ2, SIGNS, PARENT, DIRS, W4_PROD, ensure_dirs, state_point, cat_resources, wigner_grid,
                     trim, orient, build_w4d, wigner4d_negativity, wigner4d_cut_real, trapz_w,
                     wigner_joint_cut_exact, x1x2_point)

LINES = []


def report(tag, ok, msg):
    line = f'[{"PASS" if ok else "FAIL"}] {tag}: {msg}'
    LINES.append(line)
    print(line, flush=True)


def c1_regression():
    src = os.path.join(PARENT, 'Figures', 'cat', 'data')
    xv = np.linspace(-4.2, 4.2, 251)                  # la malla de marginal_negativities.py
    pv = np.linspace(-3.0, 3.0, 251)
    worst = 0.0
    for Lam in (2*SQ2, 3*SQ2):
        for sg in SIGNS:
            f = os.path.join(src, f'marginal_negativity_vs_theta_exact_sign{sg:+d}_cv1.0_{Lam}.txt')
            if not os.path.exists(f):
                report('C1', False, f'no está {os.path.relpath(f, PARENT)}')
                return
            D = np.loadtxt(f)                          # theta delta1 delta2 norm1 norm2 E_N S rank_eff
            for i in (0, 5, 16, 21, 32, 40, 48, 63):
                th = D[i, 0]
                r = cat_resources(state_point(Lam, th, 0.0)['P'][sg], th, xv, pv)
                diff = max(abs(r['d1'] - D[i, 1]), abs(r['d2'] - D[i, 2]),
                           abs(r['EN'] - D[i, 5]), abs(r['S'] - D[i, 6]))
                worst = max(worst, diff)
    report('C1 regresión Fig. 5(d)', worst < 1e-7, f'max |Δ| en (δ1, δ2, E_N, S) = {worst:.1e} (tol 1e-7)')


def c2_parity():
    pts = [(1.0, np.pi/4, 0.1), (2.0, np.pi/8, 0.5), (2.0, np.pi/4, 0.9), (4.0, 3*np.pi/8, 0.9), (3.0, 0.0, 0.9)]
    worst, s_vals = 0.0, set()
    for LS2, th, dw in pts:
        st = state_point(LS2*SQ2, th, dw)
        s_vals.add(st['s'])
        for sg in SIGNS:
            par = cat_resources(st['P'][sg], th, *wigner_grid(LS2*SQ2, 41, 41))['parity']
            worst = max(worst, abs(par - (-sg*st['s'])))
    report('C2 paridad conjunta', worst < 1e-10,
           f'max |<Π12> − (−sign·s)| = {worst:.1e} (tol 1e-10); s del estado base = {sorted(s_vals)} '
           f'(s = −1: |Cat_+> par, |Cat_−> impar)')


def c3_symmetry():
    LS2, th, dw = 2.0, 0.3, 0.5
    Lam = LS2*SQ2
    xv, pv = wigner_grid(Lam)
    a, b = state_point(Lam, th, dw), state_point(Lam, 0.5*np.pi - th, -dw)
    worst = abs(a['E0'] - b['E0'])
    for sg in SIGNS:
        ra = cat_resources(a['P'][sg], th, xv, pv)
        rb = cat_resources(b['P'][sg], 0.5*np.pi - th, xv, pv)
        worst = max(worst, abs(ra['S'] - rb['S']), abs(ra['d1'] - rb['d2']), abs(ra['d2'] - rb['d1']),
                    abs(ra['BB'] - rb['BB']), abs(a['p'][sg] - b['p'][sg]))
    report('C3 simetría δω → −δω, θ → π/2 − θ', worst < 1e-8,
           f'max |Δ| en (E0, S, δ1↔δ2, <B†B>, p±) = {worst:.1e} (tol 1e-8)')


def c4_perturbation():
    worst_ratio, exps, worst_frame = 0.0, [], 0.0
    for LS2 in (1.0, 2.0, 3.0):
        for th in (np.pi/8, np.pi/4):
            Lam = LS2*SQ2
            m0 = state_point(Lam, th, 0.0)['m']
            BB = {}
            for dw in (0.01, 0.02, 0.05, 0.1):
                st = state_point(Lam, th, dw)
                BB[dw] = st['BB_lf']
                worst_ratio = max(worst_ratio, BB[dw]/(dw*dw*np.sin(2*th)**2*m0))
            exps.append(np.log(BB[0.02]/BB[0.01])/np.log(2.0))
    for dw in (0.1, 0.9):
        st = state_point(2*SQ2, np.pi/4, dw)
        xv, pv = wigner_grid(2*SQ2, 41, 41)
        BBc = sum(st['p'][sg]*cat_resources(st['P'][sg], np.pi/4, xv, pv)['BB'] for sg in SIGNS)
        worst_frame = max(worst_frame, abs(st['BB_lf'] - BBc))
    report('C4a cota perturbativa', worst_ratio <= 1.0,
           f'max <B†B>/[(δω/ω0)² sin²2θ m] = {worst_ratio:.3f} (debe ser ≤ 1), δω/ω0 ≤ 0.1')
    report('C4b escalamiento ∝ δω²', all(1.9 < e < 2.1 for e in exps),
           f'exponentes log2[<B†B>(0.02)/<B†B>(0.01)] = {np.round(exps, 3).tolist()} (entre 1.9 y 2.1)')
    report('C4c identidad de marcos', worst_frame < 1e-10,
           f'max |<B†B>_LF − Σ p± <B†B>_Cat±| = {worst_frame:.1e} (tol 1e-10)')


def c5_cutoff():
    LS2, dw = 4.0, 0.9
    Lam = LS2*SQ2
    xv, pv = wigner_grid(Lam)
    worst, loss = 0.0, 0.0
    for th in (0.0, np.pi/4, 0.45*np.pi, 0.5*np.pi):
        a = state_point(Lam, th, dw, M=75, nph=85)
        b = state_point(Lam, th, dw, M=90, nph=100)
        loss = max(loss, abs(a['loss']))
        for sg in SIGNS:
            ra = cat_resources(a['P'][sg], th, xv, pv)
            rb = cat_resources(b['P'][sg], th, xv, pv)
            worst = max(worst, *(abs(ra[k] - rb[k]) for k in ('S', 'd1', 'd2', 'BB')))
    report('C5 corte M = 75 vs 90', worst < 1e-6,
           f'max |Δ| en (S, δ1, δ2, <B†B>) = {worst:.1e} (tol 1e-6); pérdida por truncación ≤ {loss:.1e}')


def c6_wigner4d():
    Lam = 2*SQ2
    st = state_point(Lam, np.pi/4, 0.5)
    P = st['P'][+1]
    u = np.linspace(-3.0, 3.0, 13)
    Wref = wigner_joint_cut_exact(P.astype(complex).ravel(), P.shape[0], u, u, plane='real', verbose=False)
    err = np.max(np.abs(Wref - wigner4d_cut_real(trim(P), u)))
    report('C6a tensor T vs wigner_joint_cut_exact', err < 1e-7, f'max |ΔW| = {err:.1e} (tol 1e-7)')

    # (b) δω = 0, Λ/√2 = 2: plana en θ e igual a la Fig. 4(c)
    f = os.path.join(PARENT, 'Figures', 'cat', 'data', 'cat_PAPS', 'negativity_exact_cv1.0.txt')
    ref = np.interp(Lam, *np.loadtxt(f)[:, :2].T) if os.path.exists(f) else np.nan
    vals, norms = [], []
    for th in np.linspace(0.0, 0.5*np.pi, 5):
        Pt = orient(trim(state_point(Lam, th, 0.0)['P'][+1]), th)
        d, I = wigner4d_negativity(Pt, build_w4d(Lam, Pt.shape[0], W4_PROD))
        vals.append(d)
        norms.append(I)
    spread = np.ptp(vals)
    off = np.max(np.abs(np.array(vals) - ref))
    report('C6b δ_W total plana en θ (δω = 0, Λ/√2 = 2)', spread < 1e-4 and off < 1e-4,
           f'θ = 0…π/2: δ_W = {np.round(vals, 6).tolist()}; variación {spread:.1e}, '
           f'|δ_W − δ_+(Fig. 4c) = {ref:.6f}| ≤ {off:.1e} (tol 1e-4); ∫W ∈ [{min(norms):.7f}, {max(norms):.7f}]')

    # (c) δω = 0, Λ/√2 = 4 (franjas más finas): contra el gato de un modo en una malla fina
    import qutip as qt
    from scipy.interpolate import CubicSpline
    Lam4 = 4*SQ2
    P0 = trim(state_point(Lam4, 0.0, 0.0)['P'][+1])
    rho = P0 @ P0.T
    xf, pf = np.linspace(-6.5, 6.5, 1301), np.linspace(-3.0, 3.0, 2401)
    Wf = qt.wigner(qt.Qobj(rho), xf, pf, g=2.0)
    ref4 = 0.5*(trapz_w(pf) @ np.abs(Wf) @ trapz_w(xf) - 1.0)
    vals4 = []
    for th in (0.0, np.pi/8, np.pi/4):
        Pt = orient(trim(state_point(Lam4, th, 0.0)['P'][+1]), th)
        vals4.append(wigner4d_negativity(Pt, build_w4d(Lam4, Pt.shape[0], W4_PROD))[0])
    off4 = np.max(np.abs(np.array(vals4) - ref4))
    report('C6c δ_W total en Λ/√2 = 4 (δω = 0)', off4 < 1e-4,
           f'θ = 0, π/8, π/4: δ_W = {np.round(vals4, 6).tolist()}; gato de un modo en malla fina = {ref4:.6f}; '
           f'max |Δ| = {off4:.1e} (tol 1e-4)')


def c7_x1x2():
    f = os.path.join(PARENT, 'Figures', 'fig_X1X2', 'data', 'validation_eps10.25_eps20.25_L1_t1_PAPS.txt')
    if not os.path.exists(f):
        report('C7a <X1 X2> vs exacto de laboratorio', False, f'no está {os.path.relpath(f, PARENT)}')
    else:
        worst = 0.0
        for r in np.loadtxt(f):                    # theta Delta sector E_var E_col E_lab X_var X_col X_lab ...
            sec = 'even' if r[2] > 0.5 else 'odd'
            E, X = x1x2_point(sec, r[0], 0.0 if np.isnan(r[1]) else r[1], 0.0)
            worst = max(worst, abs(E - r[5]), abs(X - r[8]))
        report('C7a <X1 X2> vs exacto de laboratorio (δω = 0)', worst < 1e-8,
               f'max |Δ| en (E, <X1 X2>_r) = {worst:.1e} (tol 1e-8), 12 puntos de la Fig. 3(b)')
    worst_M, worst_s = 0.0, 0.0
    for th in (np.pi/8, np.pi/4, 3*np.pi/8):
        for sec, D in (('odd', 0.0), ('even', 0.5), ('even', 1.5)):
            a = x1x2_point(sec, th, D, 0.9, M=30)
            b = x1x2_point(sec, th, D, 0.9, M=40)
            c = x1x2_point(sec, 0.5*np.pi - th, D, -0.9, M=30)
            worst_M = max(worst_M, abs(a[0] - b[0]), abs(a[1] - b[1]))
            worst_s = max(worst_s, abs(a[0] - c[0]), abs(a[1] - c[1]))
    report('C7b corte <X1 X2>: M = 30 vs 40 (δω/ω0 = 0.9)', worst_M < 1e-8,
           f'max |Δ| en (E, <X1 X2>_r) = {worst_M:.1e} (tol 1e-8)')
    report('C7c simetría <X1 X2>: δω → −δω, θ → π/2 − θ', worst_s < 1e-10,
           f'max |Δ| en (E, <X1 X2>_r) = {worst_s:.1e} (tol 1e-10)')


if __name__ == '__main__':
    ensure_dirs()
    t0 = time.time()
    for f in (c1_regression, c2_parity, c3_symmetry, c4_perturbation, c5_cutoff, c6_wigner4d, c7_x1x2):
        t1 = time.time()
        f()
        print(f'      ({time.time() - t1:.0f} s)', flush=True)
    n_fail = sum(l.startswith('[FAIL]') for l in LINES)
    LINES.append(f'\n{len(LINES) - n_fail} PASS, {n_fail} FAIL   ({(time.time() - t0)/60:.1f} min)')
    out = os.path.join(DIRS['checks'], 'checks_summary.txt')
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(LINES) + '\n')
    print(LINES[-1])
    print(f'Resumen en {out}')
