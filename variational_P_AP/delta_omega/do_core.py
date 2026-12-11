# -*- coding: utf-8 -*-
"""
NÚCLEO del estudio de cavidades desintonizadas, δω = (ω1 − ω2)/2 ≠ 0, con ω0 = (ω1 + ω2)/2.
Lo importan do_checks.py, do_states.py, do_resources.py y do_wigner4d.py (todos corren en keldysh);
plot_delta_omega.py (en el PC) solo lee los .txt de data/maps y data/cuts.

Convenciones (las de marginal_negativities.py, sector impar, sweet spot ε̃1 = ε̃2 = 0):
  · Se fijan λ_i = g_i/ω_i (λ1 = Λ cos θ, λ2 = Λ sin θ), es decir g_i = λ_i ω_i, para que Λ y θ no
    cambien con δω; el sweet spot es ε_i = λ_i² ω_i, así que δ_o = 0 para todo θ (resonancia).
  · Marco polarónico (LF), base de sitio |m1 m2>, vector [φ1, φ2] con φ1 ↔ |10> = ↑ y φ2 ↔ |01> = ↓:
        H = [[E_ph, T], [Tᵀ, E_ph]],   E_ph = m1 ω1 + m2 ω2,   T = t D1(λ1) ⊗ D2(−λ2).
  · Simetría exacta S' = s_x (−1)^{m1+m2} (m_i = a_i† a_i, fotones; n_i queda para los fermiones):
    φ2 = s Π φ1, con Π = (−1)^{m1+m2}. El estado base se
    busca en cada subespacio s = ±1 con H_s φ = E_ph φ + s T (Π φ), de dimensión (M+1)²; así la
    casi degeneración de las dos paridades de Rabi a Λ grande no mezcla los estados.
  · Gatos recentrados (los de exact_cat_bimodal, pero con los λ_i fijos y no g/ω0):
        R1 = D1(−λ1/2) φ1 D2(+λ2/2)ᵀ,  R2 = D1(+λ1/2) φ2 D2(−λ2/2)ᵀ,  Cat(sign) ∝ R2 − sign R1,
    sign = +1 → |Cat_+> (proyección sobre |−>), sign = −1 → |Cat_−>; p_sign = ||R2 − sign R1||²/2.
  · Modo colectivo impar: b = cos θ a1 − sin θ a2,  B = sin θ a1 + cos θ a2.
  · Wigner en unidades de α = x + ip (como marginal_negativities.py): W(α) = (2/π) Σ (−1)^n ...,
    ∫ W d²α = 1. Para dos modos W(α1, α2) = (2/π)² <Π1(α1) Π2(α2)>, Π(α) = D(2α)(−1)^n.

Testigo de paridad <X1 X2> (Fig. 3(b)): gs_sector, x1x2_recentered y x1x2_point (los dos sectores,
fuera del sweet spot, con λ_i y ε̃_i fijos).

Modo de prueba: con DO_TEST=1 en el entorno, mallas pequeñas y datos en data_test/.
"""

import os
import sys

import numpy as np
from scipy.special import gammaln
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.interpolate import CubicSpline

HERE   = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)
# funciones de producción del paper (Fig. 5): desplazamientos, entropía y Wigner marginal con qutip
from marginal_negativities import (disp_matrix, disp_matrix_complex, entanglement_measures_pure,
                                   wigner_dm_negativity_fast, wigner_joint_cut_exact)

# ══════════════════════════════════════════════════════════════════
#  PARÁMETROS
# ══════════════════════════════════════════════════════════════════
TEST   = os.environ.get('DO_TEST', '0') == '1'
# malla 4D de producción (unidades de α): paso en Re α, en Im α del modo externo y del interno, y
# refinamiento del modo interno con spline cúbico antes de tomar |W| (las franjas de un gato con
# Λ/√2 = 4 tienen periodo ~0.56 en Im α; con trapecio directo sobre |W| el error llega a ~3e-3)
W4_PROD = dict(dx=0.07, dpo=0.05, dpi=0.025, up=4)
SQ2    = np.sqrt(2.0)
OMEGA0 = 1.0
J      = 1.0                  # t = Δ = J_α (J_α/ω0 = 1, como la Fig. 5)
M_PH   = 75                   # corte por cavidad en el marco LF (n_i ≤ 75)
NPH    = 85                   # dimensión por cavidad tras el relleno, antes de los desplazamientos
SIGNS  = (+1, -1)             # |Cat_+>, |Cat_−>

if not TEST:
    DW_LIST  = (0.0, 0.1, 0.5, 0.9)                 # δω/ω0 (0 = referencia)
    LAM_S2   = 0.125*np.arange(1, 33)                # Λ/√2 = 0.125, ..., 4.0 (incluye 2 y 3)
    THETA    = np.linspace(0.0, 0.5*np.pi, 33)       # incluye π/4 (índice 16)
    W4       = W4_PROD
else:
    DW_LIST  = (0.0, 0.1, 0.5, 0.9)
    LAM_S2   = 0.25*np.arange(1, 17)                 # Λ/√2 = 0.25, ..., 4.0
    THETA    = np.linspace(0.0, 0.5*np.pi, 9)
    W4       = dict(dx=0.14, dpo=0.1, dpi=0.05, up=4)
LAM      = SQ2*LAM_S2
DW_4D    = DW_LIST            # δ_W total en toda la malla; δω = 0 es la referencia punto a punto
SIGNS_4D = SIGNS              # (con la misma malla 4D, el error de discretización se cancela en la resta)
X_PAD4, P_HALF4 = 3.0, 2.5                           # malla 4D: Re α ∈ ±(Λ/2 + X_PAD4), Im α ∈ ±P_HALF4

# testigo <X1 X2> recentrado (Fig. 3(b)): Λ/√2 = 1, ε1 = ε2 = 0.25 ω0 con δω = 0, t = ω0, plano (θ, Δ/t).
# Con δω ≠ 0 se fijan λ_i y las energías vestidas ε̃_i = 0.25 − λ_i² ω0 (las de δω = 0), así que
# (δ_α, J_α) son idénticos a los de la Fig. 3(b) y solo cambia la parte fotónica.
X12_LS2, X12_EPS, X12_M = 1.0, 0.25, 30
X12_TH = np.linspace(0.0, 0.5*np.pi, 21 if TEST else 100)
X12_D  = np.linspace(0.0, 2.0, 21 if TEST else 100)

DATA = os.path.join(HERE, 'data_test' if TEST else 'data')
DIRS = {k: os.path.join(DATA, k) for k in ('states', 'maps', 'cuts', 'checks', 'tmp')}


def dw_tag(dw):
    return f'dw{dw:.2f}'


def idx_of(arr, val):
    """Índice de val en arr (para Λ/√2 = 2, 3 y θ = π/4)."""
    i = int(np.argmin(np.abs(np.asarray(arr) - val)))
    if not np.isclose(arr[i], val, atol=1e-9):
        raise ValueError(f'{val} no está en la malla')
    return i


def omegas(dw):
    return OMEGA0*(1.0 + dw), OMEGA0*(1.0 - dw)


def lams(Lam, th):
    return Lam*np.cos(th), Lam*np.sin(th)


# ══════════════════════════════════════════════════════════════════
#  ESTADO BASE (marco LF, sector impar, sweet spot)
# ══════════════════════════════════════════════════════════════════
def ground_state_odd(lam1, lam2, w1, w2, M=M_PH, t=J):
    """Estado base del sector impar en el subespacio de S' que tenga la menor energía.
    Devuelve dict(E0, s, gap, phi1, phi2), con φ1, φ2 matrices (M+1)×(M+1) y ||φ1||²+||φ2||² = 1.
    gap = E(−s) − E(s): separación con el estado base de la otra paridad de Rabi."""
    nph = M + 1
    A = t*disp_matrix(M, lam1)
    B = disp_matrix(M, -lam2)
    m = np.arange(nph)
    Eph = m[:, None]*w1 + m[None, :]*w2
    Par = np.outer((-1.0)**m, (-1.0)**m)

    res = {}
    for s in (+1, -1):
        def _mv(v, s=s):
            X = np.asarray(v).reshape(nph, nph)
            return (Eph*X + s*(A @ (Par*X) @ B.T)).ravel()
        H = LinearOperator((nph*nph, nph*nph), matvec=_mv, dtype=float)
        v0 = np.ones(nph*nph)/nph
        ev, vec = eigsh(H, k=1, which='SA', tol=0.0, v0=v0, ncv=40, maxiter=100000)
        res[s] = (ev[0], vec[:, 0].reshape(nph, nph))
    s = +1 if res[+1][0] < res[-1][0] else -1
    E0, phi = res[s]
    return dict(E0=E0, s=s, gap=res[-s][0] - E0,
                phi1=phi/SQ2, phi2=s*(Par*phi)/SQ2)


def _a(n):
    return np.diag(np.sqrt(np.arange(1, n, dtype=float)), 1)


def moments(P):
    """<m1>, <m2>, Re<a1† a2> y <(−1)^{m1+m2}> de un estado puro de dos modos (matriz real P[m1, m2])."""
    n = P.shape[0]
    m = np.arange(n)
    W = P*P
    a = _a(n)
    c12 = np.sum((a @ P)*(P @ a.T))                  # <a1 ψ | a2 ψ> = <a1† a2>
    par = np.sum(W*np.outer((-1.0)**m, (-1.0)**m))
    return np.sum(W.sum(1)*m), np.sum(W.sum(0)*m), c12, par


def bB_occupations(m1, m2, c12, th):
    """<b†b> y <B†B> del sector impar a partir de los momentos de las cavidades."""
    c, s = np.cos(th), np.sin(th)
    bb = c*c*m1 + s*s*m2 - 2.0*c*s*c12
    BB = s*s*m1 + c*c*m2 + 2.0*c*s*c12
    return bb, BB


def gs_lf_occupations(gs, th):
    """m = <b†b> y <B†B> del estado base en el marco LF (suma de las dos ramas)."""
    out = np.zeros(2)
    for P in (gs['phi1'], gs['phi2']):
        m1, m2, c12, _ = moments(P)
        out += bB_occupations(m1, m2, c12, th)
    return out[0], out[1]


# ══════════════════════════════════════════════════════════════════
#  GATOS RECENTRADOS EN LAS CAVIDADES FÍSICAS
# ══════════════════════════════════════════════════════════════════
def _pad(P, n):
    Q = np.zeros((n, n))
    k = P.shape[0]
    Q[:k, :k] = P
    return Q


def recentered_cats(gs, lam1, lam2, nph=NPH):
    """{sign: (P_cat normalizado, p_sign)} y la pérdida por truncación 1 − ||R1||² − ||R2||²."""
    P1 = _pad(gs['phi1'], nph)
    P2 = _pad(gs['phi2'], nph)
    D1p, D1m = disp_matrix(nph-1, +0.5*lam1), disp_matrix(nph-1, -0.5*lam1)
    D2p, D2m = disp_matrix(nph-1, +0.5*lam2), disp_matrix(nph-1, -0.5*lam2)
    R1 = D1m @ P1 @ D2p.T                            # ↑ = |10>: (−λ1/2, +λ2/2)
    R2 = D1p @ P2 @ D2m.T                            # ↓ = |01>: (+λ1/2, −λ2/2)
    loss = 1.0 - np.sum(R1*R1) - np.sum(R2*R2)
    cats = {}
    for sign in SIGNS:
        C = R2 - sign*R1
        nrm2 = np.sum(C*C)
        cats[sign] = (C/np.sqrt(nrm2), 0.5*nrm2)
    return cats, loss


def state_point(Lam, th, dw, M=M_PH, nph=NPH):
    """Todo lo de un punto (Λ, θ, δω): estado base, ocupaciones LF y gatos recentrados."""
    lam1, lam2 = lams(Lam, th)
    w1, w2 = omegas(dw)
    gs = ground_state_odd(lam1, lam2, w1, w2, M=M)
    m_lf, BB_lf = gs_lf_occupations(gs, th)
    cats, loss = recentered_cats(gs, lam1, lam2, nph=nph)
    return dict(E0=gs['E0'], s=gs['s'], gap=gs['gap'], m=m_lf, BB_lf=BB_lf, loss=loss,
                P={sg: cats[sg][0] for sg in SIGNS}, p={sg: cats[sg][1] for sg in SIGNS})


def trim(P, tol=1e-14):
    """Recorta P[m1, m2] al menor n con peso fuera de [0, n)² menor que tol."""
    W = P*P
    tail1 = np.cumsum(W.sum(1)[::-1])[::-1]          # peso con m1 ≥ k
    tail2 = np.cumsum(W.sum(0)[::-1])[::-1]
    k1 = int(np.argmax(tail1 < tol)) if np.any(tail1 < tol) else P.shape[0]
    k2 = int(np.argmax(tail2 < tol)) if np.any(tail2 < tol) else P.shape[0]
    n = max(k1, k2, 2)
    return P[:n, :n]


# ══════════════════════════════════════════════════════════════════
#  RECURSOS DE LOS GATOS: S, E_N, δ1, δ2, <B†B>, paridad conjunta
# ══════════════════════════════════════════════════════════════════
def wigner_grid(Lam, n_x=301, n_p=251, x_pad=5.0, p_half=4.0):
    """La misma malla adaptativa de information_resources_heatmap.py (unidades de α)."""
    x_max = 0.5*Lam + x_pad
    return np.linspace(-x_max, x_max, n_x), np.linspace(-p_half, p_half, n_p)


def cat_resources(P, th, xvec, pvec):
    """dict con S, E_N, rango, δ1, δ2, ∫W1, ∫W2, <B†B> y <(−1)^{m1+m2}> del gato P."""
    Q = trim(P)
    rho1, rho2 = Q @ Q.T, Q.T @ Q
    E_N, S, rk = entanglement_measures_pure(rho1)
    d1, n1w = wigner_dm_negativity_fast(rho1, xvec, pvec)
    d2, n2w = wigner_dm_negativity_fast(rho2, xvec, pvec)
    m1, m2, c12, par = moments(Q)
    _, BB = bB_occupations(m1, m2, c12, th)
    return dict(S=S, EN=E_N, rank=rk, d1=d1, d2=d2, norm1=n1w, norm2=n2w, BB=BB, parity=par)


# ══════════════════════════════════════════════════════════════════
#  WIGNER TOTAL DE DOS MODOS (4D) Y SU NEGATIVIDAD
# ══════════════════════════════════════════════════════════════════
def trapz_w(v):
    """Pesos del trapecio de una malla uniforme."""
    h = v[1] - v[0]
    w = np.full(len(v), h)
    w[0] = w[-1] = 0.5*h
    return w


def parity_disp_tensor(alphas, nph):
    """T[g, m, n] = <m| D(2α_g) (−1)^n̂ |n> = (−1)^n <m|D(2α_g)|n>, complejo, forma (G, nph, nph).
    <m|D(β)|n> = sqrt(n!/m!) β^{m−n} e^{−|β|²/2} L_n^{(m−n)}(|β|²) (m ≥ n) y
                 sqrt(m!/n!) (−β*)^{n−m} e^{−|β|²/2} L_m^{(n−m)}(|β|²) (m < n);
    los Laguerre por la recurrencia de tres términos en n (vectorizada en la malla) y el prefactor
    en logaritmo, para que no haya desbordes con |β|² ~ 10²."""
    beta = 2.0*np.asarray(alphas, dtype=complex).ravel()
    G = beta.size
    x = np.abs(beta)**2
    babs = np.maximum(np.abs(beta), 1e-300)
    ph = np.where(np.abs(beta) > 0, beta/babs, 1.0)
    lgb = np.log(babs)
    lf = gammaln(np.arange(nph) + 1.0)               # log n!
    sgn = (-1.0)**np.arange(nph)
    T = np.zeros((G, nph, nph), dtype=complex)
    for k in range(nph):
        nmax = nph - k
        L = np.empty((nmax, G))
        L[0] = 1.0
        if nmax > 1:
            L[1] = 1.0 + k - x
        for n in range(1, nmax - 1):
            L[n+1] = ((2*n + 1 + k - x)*L[n] - (n + k)*L[n-1])/(n + 1)
        n = np.arange(nmax)
        logp = 0.5*(lf[n] - lf[n + k])[:, None] + k*lgb[None, :] - 0.5*x[None, :]
        val = np.exp(logp)*L                         # (nmax, G)
        low = (val*(ph**k)[None, :]).T               # <n+k|D|n>
        T[:, n + k, n] = low*sgn[n][None, :]
        if k > 0:
            up = (val*((-np.conj(ph))**k)[None, :]).T  # <n|D|n+k>
            T[:, n, n + k] = up*sgn[n + k][None, :]
    return T


def build_w4d(Lam, nT, w4=None):
    """Mallas y tensores de la Wigner 4D para una fila de Λ (se reutilizan en todos sus puntos):
    Re α ∈ ±(Λ/2 + X_PAD4) con paso dx en los dos modos; Im α ∈ ±P_HALF4 con paso dpo en el modo
    externo y dpi en el interno; U interpola (spline cúbico) el modo interno a un paso dpi/up."""
    w4 = W4 if w4 is None else w4
    X = 0.5*Lam + X_PAD4
    xs = np.linspace(-X, X, 2*int(np.ceil(X/w4['dx'])) + 1)
    po = np.linspace(-P_HALF4, P_HALF4, 2*int(np.ceil(P_HALF4/w4['dpo'])) + 1)
    pi_ = np.linspace(-P_HALF4, P_HALF4, 2*int(np.ceil(P_HALF4/w4['dpi'])) + 1)
    pu = np.linspace(-P_HALF4, P_HALF4, w4['up']*(pi_.size - 1) + 1)
    return dict(xs=xs, po=po, pi=pi_, pu=pu, nT=nT,
                T1=parity_disp_tensor((xs[:, None] + 1j*po[None, :]).ravel(), nT),
                T2=parity_disp_tensor((xs[:, None] + 1j*pi_[None, :]).ravel(), nT),
                UT=np.ascontiguousarray(CubicSpline(pi_, np.eye(pi_.size))(pu).T))


def orient(P, th):
    """Pone como modo interno (segundo índice) la cavidad con más peso en b, a lo largo de la cual
    van las franjas: Pᵀ si |cos θ| ≥ |sin θ|. δ_W no cambia (intercambiar las cavidades)."""
    return P.T if abs(np.cos(th)) >= abs(np.sin(th)) else P


def wigner4d_negativity(P, G, chunk=256):
    """δ_W = ½(∫|W| d²α1 d²α2 − 1) y ∫W del estado puro P[externo, interno] (real, ya orientado).
        W[g1, g2] = (2/π)² Σ_kl A[g1, k, l] T2[g2, k, l],   A(α1) = Pᵀ T1(α1) P,
    con g1 en la malla externa (solo Re α1 ≥ 0, peso 2 fuera de Re α1 = 0: W(−r) = W(r) por la
    paridad conjunta) y g2 en la interna. |W| se integra tras interpolar el modo interno en Im α
    con spline cúbico (las líneas nodales cruzan Im α2); la integral exterior es de una función suave."""
    n = P.shape[0]
    xs, po, pi_, pu = G['xs'], G['po'], G['pi'], G['pu']
    nx = xs.size
    T1 = G['T1'][:, :n, :n]
    T2 = G['T2'][:, :n, :n]
    TR = np.ascontiguousarray(T2.real.reshape(-1, n*n))
    TI = np.ascontiguousarray(T2.imag.reshape(-1, n*n))
    wx = trapz_w(xs)
    w1 = np.outer(wx, trapz_w(po)).ravel()
    ix0 = nx//2
    g1 = np.arange(ix0*po.size, nx*po.size)
    w1 = w1[g1]*np.where(g1 >= (ix0 + 1)*po.size, 2.0, 1.0)
    w2 = np.outer(wx, trapz_w(pi_)).ravel()
    wpu = trapz_w(pu)
    pref = (2.0/np.pi)**2
    I_abs = 0.0
    I_sig = 0.0
    for c0 in range(0, g1.size, chunk):
        gg = g1[c0:c0 + chunk]
        A = (P.T @ T1[gg] @ P).reshape(len(gg), n*n)
        AR, AI = np.ascontiguousarray(A.real), np.ascontiguousarray(A.imag)   # numpy < 2.3 no usa BLAS
        W = pref*(AR @ TR.T - AI @ TI.T)               # (c, nx·npi)           # con vistas no contiguas
        I_sig += w1[c0:c0 + chunk] @ (W @ w2)
        Wu = W.reshape(len(gg), nx, pi_.size) @ G['UT']  # (c, nx, npu)
        I_abs += w1[c0:c0 + chunk] @ ((np.abs(Wu) @ wpu) @ wx)
    return 0.5*(I_abs - 1.0), I_sig


def wigner4d_cut(P, us, plane='real'):
    """Corte 2D de la Wigner de dos modos en la malla us × us; filas = modo 2, columnas = modo 1.
    plane='real': W(Re α1 = u1, Im α1 = 0, Re α2 = u2, Im α2 = 0)  (plano de los lóbulos, x1–x2)
    plane='imag': W(Re α1 = 0, Im α1 = u1, Re α2 = 0, Im α2 = u2)  (plano de las franjas, p1–p2)"""
    n = P.shape[0]
    al = np.asarray(us) + 0j if plane == 'real' else 1j*np.asarray(us)
    T = parity_disp_tensor(al, n)
    A = (P.T @ T @ P).reshape(len(us), n*n)
    W = (2.0/np.pi)**2*(A @ T.reshape(len(us), n*n).T).real   # [u1, u2]
    return W.T


def wigner4d_cut_real(P, xs):
    return wigner4d_cut(P, xs, 'real')


# ══════════════════════════════════════════════════════════════════
#  TESTIGO <X1 X2> RECENTRADO (los dos sectores, fuera del sweet spot)
# ══════════════════════════════════════════════════════════════════
def gs_sector(sector, lam1, lam2, w1, w2, et1, et2, Jsec, M=X12_M):
    """Estado base exacto de un sector en el marco LF, base [φ_top, φ_bot]:
        impar: top = |10>, bot = |01>, diagonal (ε̃1, ε̃2),     T = t D1(λ1) ⊗ D2(−λ2)
        par:   top = |00>, bot = |11>, diagonal (0, ε̃1 + ε̃2),  T = Δ D1(−λ1) ⊗ D2(−λ2)
    Devuelve (E0, P_top, P_bot), matrices (M+1)×(M+1) con ||P_top||² + ||P_bot||² = 1."""
    nph = M + 1
    m = np.arange(nph)
    Eph = m[:, None]*w1 + m[None, :]*w2
    if sector == 'odd':
        A, e_top, e_bot = Jsec*disp_matrix(M, lam1), et1, et2
    else:
        A, e_top, e_bot = Jsec*disp_matrix(M, -lam1), 0.0, et1 + et2
    B = disp_matrix(M, -lam2)
    n2 = nph*nph

    def _mv(v):
        v = np.asarray(v).ravel()
        X1, X2 = v[:n2].reshape(nph, nph), v[n2:].reshape(nph, nph)
        top = (Eph + e_top)*X1 + A @ X2 @ B.T
        bot = (Eph + e_bot)*X2 + A.T @ X1 @ B
        return np.concatenate([top.ravel(), bot.ravel()])

    H = LinearOperator((2*n2, 2*n2), matvec=_mv, dtype=float)
    ev, vec = eigsh(H, k=1, which='SA', tol=0.0, v0=np.ones(2*n2)/np.sqrt(2*n2), ncv=40, maxiter=100000)
    return ev[0], vec[:n2, 0].reshape(nph, nph), vec[n2:, 0].reshape(nph, nph)


def x1x2_recentered(sector, P_top, P_bot, lam1, lam2):
    """<X1 X2> en el marco recentrado: cada rama s va desplazada por d_i = λ_i (1/2 − n_i^(s)),
        <X1 X2> = Σ_s <φ̃_s| (X1 + √2 d1)(X2 + √2 d2) |φ̃_s>   (D(d)† X D(d) = X + √2 d)."""
    n = P_top.shape[0]
    a = _a(n)
    X = (a + a.T)/SQ2
    d = {'odd': ((-0.5*lam1, 0.5*lam2), (0.5*lam1, -0.5*lam2)),
         'even': ((0.5*lam1, 0.5*lam2), (-0.5*lam1, -0.5*lam2))}[sector]
    out = 0.0
    for P, (d1, d2) in zip((P_top, P_bot), d):
        XP = X @ P
        out += (np.sum(P*(XP @ X)) + SQ2*d2*np.sum(P*XP) + SQ2*d1*np.sum(P*(P @ X))
                + 2.0*d1*d2*np.sum(P*P))
    return out


def x1x2_point(sector, th, Dlt, dw, M=X12_M, Lam=None):
    """(E0, <X1 X2>_r) del sector en (θ, Δ/t), con λ_i y ε̃_i = X12_EPS − λ_i² ω0 fijos (los de δω = 0)."""
    Lam = X12_LS2*SQ2 if Lam is None else Lam
    lam1, lam2 = lams(Lam, th)
    w1, w2 = omegas(dw)
    et1, et2 = X12_EPS - lam1**2*OMEGA0, X12_EPS - lam2**2*OMEGA0
    E, Pt, Pb = gs_sector(sector, lam1, lam2, w1, w2, et1, et2, J if sector == 'odd' else Dlt, M=M)
    return E, x1x2_recentered(sector, Pt, Pb, lam1, lam2)


# ══════════════════════════════════════════════════════════════════
#  E/S
# ══════════════════════════════════════════════════════════════════
def ensure_dirs():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)


def row_states_path(dw, iL):
    return os.path.join(DIRS['states'], dw_tag(dw), f'row_{iL:02d}.npz')


def maps_dir(dw):
    d = os.path.join(DIRS['maps'], dw_tag(dw))
    os.makedirs(d, exist_ok=True)
    return d


def save_coords():
    np.savetxt(os.path.join(DIRS['maps'], 'coord_Lam.txt'), LAM, fmt='%.10e', header='Lambda (filas de los mapas)')
    np.savetxt(os.path.join(DIRS['maps'], 'coord_theta.txt'), THETA, fmt='%.10e', header='theta (columnas de los mapas)')


def save_map(dw, name, A, what):
    hdr = (f'{what} | delta_omega/omega0 = {dw}, J/omega0 = {J}, sector impar, sweet spot, '
           f'M = {M_PH}, nph = {NPH} | filas = Lambda ({len(LAM)}), columnas = theta ({len(THETA)})')
    np.savetxt(os.path.join(maps_dir(dw), f'{name}.txt'), A, fmt='%.10e', header=hdr)


def load_map(dw, name):
    return np.loadtxt(os.path.join(DIRS['maps'], dw_tag(dw), f'{name}.txt'))
