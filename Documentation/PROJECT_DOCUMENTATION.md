# KitaevHolstein — Project Documentation

**Project:** two-site (minimal) Kitaev chain with one photonic cavity per site — parity-selected collective cavity modes, optical parity signatures, and measurement-generated two-mode cat states.
**Repository / folder:** `C:\Users\yumab\OneDrive\Documentos\KitaevHolstein` (git, remote `https://github.com/JJMayorgaB/KitaevHolstein.git`, branch `main`).
**Documentation written:** 2026-12-20. Folder snapshot (2026-12-20, third session): 10 636 files, 219 folders, ≈2.44 GB (2.3 GiB), excluding `.git/` and `__pycache__/`.
**Last update:** 2026-12-20, third session (git state, pending tasks, file inventory regenerated; full review and language pass of the manuscript, §13.6). Second session: analysis of the V13 analytic note, Fig. 6 analytic variant, writing pass on the manuscript.
**Companion file:** `FILE_INVENTORY.md` (same folder) lists every file with size, date, git status and a description. This document explains the project; the inventory documents each file.

---

## Contents

1. [Who this document is for and how to use it](#1-who-this-document-is-for-and-how-to-use-it)
2. [Project at a glance](#2-project-at-a-glance)
3. [Physics: model, results and formulas](#3-physics-model-results-and-formulas)
4. [Conventions (notation, code, figures, writing, workflow)](#4-conventions)
5. [Repository map and history](#5-repository-map-and-history)
6. [Computing environment: PC and the keldysh cluster](#6-computing-environment-pc-and-the-keldysh-cluster)
7. [Paper figures: full production pipeline](#7-paper-figures-full-production-pipeline)
8. [Production code reference (`variational_P_AP/`)](#8-production-code-reference-variational_p_ap)
9. [Numerical methods in detail](#9-numerical-methods-in-detail)
10. [Validation and benchmarks](#10-validation-and-benchmarks)
11. [Detuned-cavity study (δω ≠ 0)](#11-detuned-cavity-study-δω--0)
12. [Legacy code, notebooks and data](#12-legacy-code-notebooks-and-data)
13. [The manuscript](#13-the-manuscript)
14. [Conferences, talks and communications](#14-conferences-talks-and-communications)
15. [Open questions and ideas](#15-open-questions-and-ideas)
16. [Pending tasks](#16-pending-tasks)
17. [Known issues, quirks and clean-up candidates](#17-known-issues-quirks-and-clean-up-candidates)
18. [Glossary](#18-glossary)
19. [Notes for future Claude sessions](#19-notes-for-future-claude-sessions)

---

## 1. Who this document is for and how to use it

Three readers:

- **Juan (owner)**, to recover the full state of the project after a break.
- **A future collaborator**, who needs the physics, the code layout and the exact command sequence to reproduce every figure.
- **Future Claude sessions** (chat or Claude Code), which start without memory of earlier conversations. Read §4 (conventions) and §19 (session rules) first.

How to keep it useful:

- The repository is the single source of truth; this file records what lives only in conversations: decisions, confirmed numbers, workflow rules and pending items.
- When something changes (a new figure, a referee answer, a new run on keldysh), add one or two lines in the relevant section and in §16. Don't paste whole conversations.
- `FILE_INVENTORY.md` is generated automatically from the folder. Regenerate it when the folder changes substantially rather than editing it by hand.

---

## 2. Project at a glance

| Item | Value |
|---|---|
| Manuscript title | *Parity-selected collective cavity modes and two-mode cat states in a Kitaev dimer* |
| Authors | Juan J. Mayorga-Bonilla (first author), Ferney J. Rodríguez, Luis Quiroga, Carlos Tejedor |
| Affiliations | Juan: Universidad Nacional de Colombia (110911 Bogotá). F. J. Rodríguez and L. Quiroga: Universidad de los Andes (Bogotá). C. Tejedor: Universidad Autónoma de Madrid |
| Target journal | Physical Review B (RevTeX 4.2, `aps,prb,reprint`) |
| Status (2026-12-20) | Manuscript complete (6 figures, 5 appendices); referee-style revision applied (red text in `paper_3rdver.tex`, clean in `QuantumNanophotonics2027/<paper>/main.tex`); not yet on arXiv |
| Main methods | Exact Lang–Firsov transformation, exact parity-block reduction to displaced quantum-Rabi models, polaron + antipolaron squeezed variational ansatz **(P+AP)S**, exact diagonalization benchmarks, Wigner functions, entanglement measures |
| Languages / tools | Python (NumPy, SciPy, Matplotlib, joblib, QuTiP, JAX), Jupyter, LaTeX (RevTeX, XeLaTeX), git, a 128-core cluster (keldysh) |
| Related events | LAOP 2026 (oral, based on a preliminary version); Quantum Nanophotonics 2027, Benasque (abstract ready, deadline 8 Jan 2027); seminar talk with the paper title |

**One-paragraph summary.** Each site of a two-site Kitaev chain couples capacitively to its own cavity, $g_i\hat n_i(\hat a_i+\hat a_i^\dagger)$. An exact Lang–Firsov transformation and fermion-parity conservation reduce the problem to two displaced quantum-Rabi blocks. Tunneling (odd sector) and pairing (even sector) couple to *different* collective cavity modes, $\hat b_{o,e}=\cos\theta\,\hat a_1\mp\sin\theta\,\hat a_2$, so fermion parity becomes an optical geometry. Results:

1. At $t=\Delta$ the two blocks are unitarily equivalent, hence exactly degenerate, along the lines $\tilde\varepsilon_1\tilde\varepsilon_2=0$ for any coupling anisotropy. The cavity-dressed sweet spot is their intersection.
2. Away from those lines, local polaron shifts drive parity crossings. The crossings show up in photon-number fluctuations (Fano factor) of the *remote* cavity, and the sign of the nonlocal quadrature correlator $\langle\hat X_1\hat X_2\rangle$ witnesses the parity.
3. A projective measurement of the electronic pseudospin ($\hat s_x$) prepares squeezed cat states in the selected collective mode. In the physical cavities these are two-mode cats whose orientation records the parent parity, and whose nonclassicality moves continuously between local Wigner negativity ($\mathcal V_1,\mathcal V_2$) and inter-cavity entanglement ($S$) as the coupling ratio $\theta$ varies.

---

## 3. Physics: model, results and formulas

### 3.1 Hamiltonian

$$\hat H=\hat H_{\rm el}+\hat H_{\rm ph}+\hat H_{\rm int},$$
$$\hat H_{\rm el}=\varepsilon_1\hat n_1+\varepsilon_2\hat n_2+t(\hat c_1^\dagger\hat c_2+{\rm H.c.})+\Delta(\hat c_1^\dagger\hat c_2^\dagger+{\rm H.c.}),$$
$$\hat H_{\rm ph}=\omega_1\hat a_1^\dagger\hat a_1+\omega_2\hat a_2^\dagger\hat a_2,\qquad \hat H_{\rm int}=g_1\hat n_1(\hat a_1+\hat a_1^\dagger)+g_2\hat n_2(\hat a_2+\hat a_2^\dagger).$$

Dimensionless couplings $\lambda_i=g_i/\omega_i$. In the paper and most code $\omega_1=\omega_2=\omega_0=1$, so $g_i=\lambda_i$.

### 3.2 Lang–Firsov transformation

$\hat U=\exp[\sum_i\lambda_i\hat n_i(\hat a_i^\dagger-\hat a_i)]$ gives

$$\tilde H=\tilde\varepsilon_1\hat n_1+\tilde\varepsilon_2\hat n_2+\sum_i\omega_i\hat a_i^\dagger\hat a_i+t(\hat{\mathcal D}_1^\dagger\hat{\mathcal D}_2\hat c_1^\dagger\hat c_2+{\rm H.c.})+\Delta(\hat{\mathcal D}_1^\dagger\hat{\mathcal D}_2^\dagger\hat c_1^\dagger\hat c_2^\dagger+{\rm H.c.}),$$

with dressed energies $\tilde\varepsilon_i=\varepsilon_i-\lambda_i^2\omega_i$ (polaron shift) and $\hat{\mathcal D}_i=e^{-\lambda_i(\hat a_i^\dagger-\hat a_i)}$. Hopping is dressed by the *relative* displacement and pairing by the *total* displacement.

### 3.3 Parity-selected collective modes and the block Hamiltonian

For $\omega_1=\omega_2=\omega_0$ write $\lambda_1=\Lambda\cos\theta$, $\lambda_2=\Lambda\sin\theta$ ($\Lambda^2=\lambda_1^2+\lambda_2^2$) and

$$\begin{pmatrix}\hat b_\alpha\\\hat B_\alpha\end{pmatrix}=\begin{pmatrix}\cos\theta&\mp\sin\theta\\\pm\sin\theta&\cos\theta\end{pmatrix}\begin{pmatrix}\hat a_1\\\hat a_2\end{pmatrix},$$

with the upper (lower) sign for the odd (even) sector, $\alpha=o\,(e)$. For $\lambda_1=\lambda_2$ these are the relative (odd) and centre-of-mass (even) modes.

Pseudospin convention (paper and code):

- odd: $|\!\uparrow_o\rangle=|10\rangle$, $|\!\downarrow_o\rangle=|01\rangle$
- even: $|\!\uparrow_e\rangle=|11\rangle$, $|\!\downarrow_e\rangle=|00\rangle$

With $\tilde\varepsilon_\pm=(\tilde\varepsilon_1\pm\tilde\varepsilon_2)/2$, each parity block is exactly

$$\tilde H_\alpha=\tilde\varepsilon_+\mathbb I+\delta_\alpha\hat s_z^\alpha+J_\alpha(\hat{\mathcal D}_\alpha\hat s_+^\alpha+\hat{\mathcal D}_\alpha^\dagger\hat s_-^\alpha)+\omega_0\hat b_\alpha^\dagger\hat b_\alpha+\omega_0\hat B_\alpha^\dagger\hat B_\alpha,$$
$$(\delta_o,J_o)=(\tilde\varepsilon_-,t),\qquad(\delta_e,J_e)=(\tilde\varepsilon_+,\Delta),\qquad \hat{\mathcal D}_\alpha=\hat D_{b_\alpha}(\Lambda)\ \text{(up to the sign convention of the paper)}.$$

$\hat B_\alpha$ is decoupled (vacuum in the recentred frame). Each block is a quantum-Rabi model with longitudinal field $\delta_\alpha$ and tunnelling dressed by a displacement of the collective mode.

**Code convention.** Equivalent up to a constant, used in every `variational_P_AP` script:

$$H_\alpha=\begin{pmatrix}\varepsilon+\omega_0 b^\dagger b & J\,D(\Lambda)\\ J\,D(\Lambda)^\dagger & \varepsilon'+\omega_0 b^\dagger b\end{pmatrix},\quad \text{odd: }\varepsilon=\tilde\varepsilon_1,\ \varepsilon'=\tilde\varepsilon_2,\ J=t;\quad\text{even: }\varepsilon=\tilde\varepsilon_1+\tilde\varepsilon_2,\ \varepsilon'=0,\ J=\Delta.$$

`cv` in file names is $J_\alpha/\omega_0$ ($t=\Delta=$ cv in most sweeps).

### 3.4 Dressed sweet spot and exact block equivalence

- **Dressed sweet spot:** $\tilde\varepsilon_1=\tilde\varepsilon_2=0$ and $t=\Delta$. It is reached optically by choosing $\varepsilon_i=\lambda_i^2\omega_0$.
- **Rabi parity:** $\hat{\mathcal S}_\alpha=\hat s_x^\alpha(-1)^{\hat b_\alpha^\dagger\hat b_\alpha}$ maps $\tilde H_\alpha(\delta_\alpha)\to\tilde H_\alpha(-\delta_\alpha)$.
- **At $t=\Delta$:** $\delta_o=\delta_e$ when $\tilde\varepsilon_2=0$ and $\delta_o=-\delta_e$ when $\tilde\varepsilon_1=0$ (the sign is removed by $\hat{\mathcal S}_\alpha$). The two blocks are therefore unitarily equivalent, and exactly degenerate, along both lines $\tilde\varepsilon_1\tilde\varepsilon_2=0$, for any $\theta$.
- **Fig. 2(c) check:** with $\Delta=t$ the parity boundary consists exactly of the lines $g_i=\sqrt{\varepsilon_i\omega_0}$; `plot_fig2_paritydiagrams.py` verifies this numerically.

### 3.5 Which block is the global ground state (referee question)

Choosing $\varepsilon_i=\lambda_i^2\omega_0$ ($\tilde\varepsilon_1=\tilde\varepsilon_2=0$) sets $\delta_o=\delta_e=0$. Each block then depends only on its own $J_\alpha$, $\Lambda$ (and $\theta$), with energy $E_R(J,\Lambda)$.

- $E_R$ is even and concave in $J$.
- By Hellmann–Feynman, $\partial_JE=\langle\sigma_x\rangle<0$ for $J>0$, so $E_R$ decreases with $J$.

Hence **$t>\Delta$ ⇒ the odd block is the global ground state; $\Delta>t$ ⇒ the even block is.** The cat figures (Figs. 4–5) are unaffected because each block depends only on its own $J_\alpha$ and $\delta_\alpha$. At $t=\Delta=\omega_0$, the value used in the figures, the two blocks are exactly degenerate, so an infinitesimal $t>\Delta$ selects the odd sector without changing the odd-block results.

This text was added to the manuscript after the conclusions of Sec. V (red text, paper L295).

### 3.6 Variational ansatz (P+AP)S

With $|r,\eta\rangle=\hat D(\eta)\hat S(r)|0\rangle$, $\hat D(\eta)=e^{\eta(b^\dagger-b)}$ and $\hat S(r)=e^{r(b^2-b^{\dagger2})/2}$:

$$|\tilde\psi_\alpha\rangle=\big(c_\uparrow|\!\uparrow_\alpha\rangle|\tilde\varphi_\uparrow\rangle+c_\downarrow|\!\downarrow_\alpha\rangle|\tilde\varphi_\downarrow\rangle\big)\otimes|0_{B_\alpha}\rangle,$$
$$|\tilde\varphi_\uparrow\rangle=\mathcal N_\uparrow\big[|r_\uparrow,\eta_\uparrow\rangle+\kappa_\uparrow|r_\downarrow,\eta_\downarrow+\Lambda\rangle\big],\quad|\tilde\varphi_\downarrow\rangle=\mathcal N_\downarrow\big[|r_\downarrow,\eta_\downarrow\rangle+\kappa_\downarrow|r_\uparrow,\eta_\uparrow-\Lambda\rangle\big],$$
$$\mathcal N_s^{-2}=1+\kappa_s^2+2\kappa_s\mathcal F,\qquad E_\alpha=\min_{c_\uparrow,c_\downarrow}\langle\tilde\psi_\alpha|\tilde H_\alpha|\tilde\psi_\alpha\rangle.$$

Polaron component plus an "antipolaron" that inherits the *opposite* branch's Gaussian. Six parameters $x=(\eta_\uparrow,\eta_\downarrow,r_\uparrow,r_\downarrow,\kappa_\uparrow,\kappa_\downarrow)$, $\kappa\in[0,1]$.

**Closed functional** (minimized in production):

$$E=\tfrac12(A_\uparrow+A_\downarrow)-\sqrt{\tfrac14(A_\uparrow-A_\downarrow)^2+T^2},$$

with $A_s$ and $T$ in closed form (functions `_F_G`, `closed_ABC` in `variational_P_AP.py`):

- $\mathcal F=\langle r_\uparrow,\eta_\uparrow|D(\Lambda)|r_\downarrow,\eta_\downarrow\rangle$
- $G_\uparrow=\langle r_\uparrow,\eta_\uparrow|b^\dagger b|r_\downarrow,\eta_\downarrow+\Lambda\rangle$, and $G_\downarrow$ likewise

**At resonance** ($\delta_\alpha=0$), Rabi parity reduces it to three parameters:

$$r_\uparrow=r_\downarrow=r,\quad\eta_\uparrow=-\eta_\downarrow=\eta/2,\quad\kappa_\uparrow=\kappa_\downarrow=\kappa,\quad c_\uparrow=-c_\downarrow=1/\sqrt2,$$
$$E(\eta,r,\kappa)=\frac{\omega_0\big[\tfrac{\eta^2}{4}+(1+\kappa^2)\sinh^2r+\kappa^2(\Lambda-\tfrac\eta2)^2+2\kappa F\big(\tfrac{\Lambda^2}{4}-\tfrac{(\Lambda-\eta)^2e^{4r}}{4}+\sinh^2r\big)\big]-s\,|2\kappa+(1+\kappa^2)F|}{1+\kappa^2+2\kappa F},\quad F=e^{-(\Lambda-\eta)^2e^{2r}/2}.$$

$\kappa=0$ recovers the original displaced-squeezed (D·S) cat functional.

**Literature equivalence** (used in the Sec. III citations):

- The reduced form is Leroux–Govia–Clerk's three-parameter state (non-orthogonal pointer states with Gaussians $|r,\pm\alpha\rangle$, $\alpha=(\eta-\Lambda)/2$).
- Ying et al.'s polaron/antipolaron have independent displacement and frequency renormalization ($\xi=e^{2r}$, i.e. squeezing). In (P+AP)S the antipolaron inherits the opposite polaron's Gaussian.
- Bera et al. (two papers, multipolaron expansions) are cited as the general framework.

**Abandoned alternatives:**

- Plain D·S per branch (the original ansatz) shows discontinuities in the intermediate-coupling window (two competing minima of $E_o(\alpha,r)$; see the `Superficie_Eo_*` figures).
- Trisqueezing $\hat T(\tau)=e^{\tau(b^{\dagger3}-b^3)}$ (D·S·T and (P+AP)ST) gives negligible fidelity gain and was dropped.

### 3.7 Optical signatures

- **Fano factor** $F_1$ and quadrature variance $(\Delta\hat X_1)^2$ of cavity 1 develop a kink at the remote resonance $\tilde\varepsilon_2=0$, where the ground-state parity changes (Fig. 3(a), cuts at $\lambda_1=0.6,1.0,1.25$, $\varepsilon_1=\varepsilon_2=0.25$, $\Delta=t=\omega_0$).
- **Parity witness.** In the recentred frame ($X_i^{(r)}=X_i+\lambda_i/\sqrt2$, with $X=(a+a^\dagger)/\sqrt2$, vacuum variance 1/2):
  $$\langle\hat X_1\hat X_2\rangle_r=\pm\frac{\lambda_1\lambda_2}{\Lambda^2}\big[\langle X_{b}^2\rangle_r-\tfrac12\big]=\pm\tfrac12\sin2\theta\big[\langle X_b^2\rangle_r-\tfrac12\big]\quad(+\ \text{even},\ -\ \text{odd}).$$
  The sign follows the ground-state parity (Fig. 3(b), $\Lambda/\sqrt2=1$, plane $(\theta,\Delta/t)$).
  - *Caveat* (referee report #2, M1): in the laboratory frame (no recentring) the sign test fails in part of the domain, so the paper specifies the recentred frame.
  - $\mathrm{Cov}(X_1,X_2)$ (lab frame) has the same structure with $\mathrm{Var}(X_b)$.
- **Virtual photons.** Ground-state photons do not leak: the output field couples to the positive-frequency part of the dressed field, which annihilates the ground state (Ridolfo et al.). $F_1$ can be probed in situ through an ancillary qubit (Lolli et al.); quadrature moments become accessible after a non-adiabatic switch-off of the coupling (Garziano et al.).

### 3.8 Measurement-generated cats

- **Laboratory frame and recentring.** The inverse Lang–Firsov transformation displaces each branch by $\gamma_s$. Recentring uses $\gamma_s=\mp\Lambda/2$ and leaves $\hat B_\alpha$ in vacuum.
- **Projection.** Projecting the pseudospin on $\hat s_x$ eigenstates ($\hat P_\mp$) gives
  $$|{\rm Cat}_\pm\rangle\propto(1\pm\kappa)\big[|r,\beta\rangle\pm|r,-\beta\rangle\big],\qquad\beta=(\Lambda-\eta)/2,$$
  with probabilities $p_\pm=(1\pm o)/2$, $o=\langle\varphi_\uparrow|D(\Lambda)|\varphi_\downarrow\rangle$. κ affects $p_\pm$ and the optimal parameters, not the normalized cat shape.
- **Code sign convention.** `sign=+1` → $|{\rm Cat}_+\rangle$ (projection on $|-\rangle$); `sign=−1` → $|{\rm Cat}_-\rangle$. With the ground-state $S'$ eigenvalue $s=-1$, $|{\rm Cat}_+\rangle$ has even and $|{\rm Cat}_-\rangle$ odd joint photon parity.
- **Wigner negativity.** $\mathcal V_W=\tfrac12(\int|W|-1)$.
  - $|{\rm Cat}_-\rangle\to|1\rangle$ as $\Lambda\to0$, so $\mathcal V_W\to0.213$.
  - Fig. 4: $|{\rm Cat}_-\rangle$ at $\Lambda/\sqrt2=2$, $|{\rm Cat}_+\rangle$ at $\Lambda/\sqrt2=3$, $J/\omega_0=1$, $\theta=\pi/4$.
- **Physical cavities.** $\hat D_{b_\alpha}(\gamma)=\hat D_{a_1}(\gamma\cos\theta)\hat D_{a_2}(\mp\gamma\sin\theta)$, so the collective cat becomes a two-mode cat whose lobe orientation ($\pm\theta$) encodes the parent parity.
- **Measurement protocol** (Discussion section of the paper):
  1. A $\pi/2$ pseudospin rotation, fast compared with $\omega_0^{-1}$ and $g_i^{-1}$.
  2. Occupation-configuration readout (analogous to the quantum-capacitance parity readout of van Loo et al.).
  3. Quench of tunnelling and pairing.
  4. Joint Wigner tomography after decoupling the cavities from the dimer (Wang et al.).

  Alternative: emulate the model in deep-strong-coupling flux-qubit circuits, trapped ions or superconducting-circuit simulators.

### 3.9 Redistribution of nonclassicality

- **Marginal negativities** $\mathcal V_i=\tfrac12(\int dx_i\,dp_i\,|W_i|-1)$.
- **Pure-loss bound (App. E).** Because $\hat B_\alpha$ is in vacuum, tracing out cavity 2 (cavity 1) acts on the collective state as a pure-loss channel of transmissivity $\tau=\cos^2\theta$ ($\sin^2\theta$). The marginal Wigner function is the $s$-ordered quasi-probability of the collective state with $s=1-1/\tau$: Wigner at $\tau=1$, Husimi Q at $\tau=1/2$. Hence **$\mathcal V_i=0$ for $\tau\le1/2$**. This is known for lossy homodyne detection and the paper cites Leonhardt & Paul at this result. ⚠ The referee's formula $s=1-2\eta^{-1}$ was wrong; the correct one is $s=1-1/\tau$.
- **Fig. 5:**
  - At $\theta=n\pi/2$ one cavity carries all the local negativity and $S=0$.
  - Toward $\theta=\pi/4$ the local negativities vanish and $S\to1$ (maximally entangled two-qubit value) as $\Lambda$ grows.
  - $\mathcal V_1$ and $\mathcal V_2$ occupy disjoint windows bounded by $\cos^2\theta=1/2$ and $\sin^2\theta=1/2$.
  - Adiabatically tuning $\theta$ at fixed $\Lambda$ trades local nonclassicality for entanglement.
- **Both sectors.** For equal block parameters the odd state follows from the even one by $\theta\to-\theta$, so Fig. 5 applies to both sectors. Keeping $\delta_o=0$ while varying $\theta$ requires $\varepsilon_1-\varepsilon_2=\Lambda^2\omega_0\cos2\theta$.

### 3.10 Experimental scales (paper Discussion)

- $t,\Delta,\omega_0$ are naturally in the GHz range of superconducting resonators.
- The demanding parameter is $\lambda_i\sim1$ for well-separated cat components. Charge–photon couplings in gate-defined dots reach strong coupling and the onset of ultrastrong coupling with high-impedance resonators (Stockklauser 2017, Scarlino 2022, Burkard 2020).
- The parity-selected mode structure and its spectral consequences do not need this limit; the generative part (cats) does.

### 3.11 Confirmed accuracy numbers of (P+AP)S

From the data files, 400-point Λ sweeps.

| Quantity | J/ω0 = 0.5 | 1.0 | 1.5 |
|---|---|---|---|
| Odd block at resonance (δ_o = 0): max(1 − F) | 8.6e-4 (Λ/√2 ≈ 1.82) | 2.5e-3 (≈ 1.91) | 4.9e-3 (≈ 2.02) |
| Odd block: max (E_var − E_ex)/ω0 | 4.3e-3 | 1.4e-2 | 2.6e-2 |
| Even block (δ_e = ε̃_+ ≠ 0, ε = 0.25): max(1 − F) | 2.6e-6 | 6.0e-6 | 7.7e-6 |
| Cats, θ = π/4 cut: max infidelity Cat_+ / Cat_− | 4.4e-4 / 1.7e-3 | 1.6e-3 / 6.0e-3 | 3.5e-3 / 1.2e-2 |
| Off resonance δ_α = 0.5 (App. C inset): max(1 − F) | 4.1e-5 | 1.5e-4 | 3.1e-4 |

Deviations are confined to intermediate coupling ($\Lambda/\sqrt2\approx1.8$–$2$). Weak and strong coupling are described essentially exactly. This matches the paper's conclusion sentence and the new last sentence of the QN abstract.

---

## 4. Conventions

### 4.1 Physics notation (must be preserved exactly)

- **Photon numbers** are $\hat m_i=\hat a_i^\dagger\hat a_i$ (use $m_1,m_2$). $\hat n_i=\hat c_i^\dagger\hat c_i$ is reserved for fermion occupations. Legacy files `phonon_weight_*_m{i}_n{j}` still use `n` for photons; don't propagate that.
- **Negativity volumes:**
  - $\mathcal V_W$ (single collective mode or total two-mode) and $\mathcal V_i$ (marginal of cavity $i$).
  - Older code and figures used $\delta_W$, $\delta_i$; files keep the names `delta1`, `d1`, `dW4`. In figures the labels were changed to $\mathcal V$ (Dec 2026).
  - $\delta_\alpha$ (longitudinal field) is **not** a negativity and keeps its name.
- **Couplings and energies:** $\Lambda$, $\theta$ with $\lambda_1=\Lambda\cos\theta$, $\lambda_2=\Lambda\sin\theta$. Axes are often in $\Lambda/\sqrt2$, so $\Lambda/\sqrt2=\lambda$ when $\lambda_1=\lambda_2=\lambda$. $J_\alpha$ = $t$ (odd) or $\Delta$ (even). $\tilde\varepsilon_i$ = dressed energies; $\tilde\varepsilon_\pm=(\tilde\varepsilon_1\pm\tilde\varepsilon_2)/2$.
- **Sectors and modes:** subscripts $o$/$e$ for odd/even. $\hat b_\alpha$ = coupled collective mode, $\hat B_\alpha$ = orthogonal decoupled mode.
- **Cats:** $|{\rm Cat}_\pm\rangle$. In the code: `sign=±1`, `p_plus`/`p_minus`.
- **Variational ansatz names:** "(P+AP)S" in text; `PAPS` in file names; `PAPST` = with trisqueezing (dropped).
- **Quadratures** $X=(a+a^\dagger)/\sqrt2$, $P=(a-a^\dagger)/(i\sqrt2)$; vacuum variance 1/2.
- **Wigner normalizations:**
  - Code works in $\alpha=x+ip$ units: $W(\alpha)=(2/\pi)\sum_n(-1)^n|\langle n|D(-\alpha)|\psi\rangle|^2$, $\int W\,d^2\alpha=1$, $W\in[-2/\pi,2/\pi]$.
  - Paper figures use $x=\sqrt2\,{\rm Re}\,\alpha$, $p=\sqrt2\,{\rm Im}\,\alpha$, $W(x,p)=W(\alpha)/2$, $|W|\le1/\pi$.
  - Two-mode cuts: $W(x,p)=W(\alpha)/4$.
  - Negativity volumes are invariant under the change of variables.

### 4.2 Code conventions

- **Data/figure separation:** computation scripts write `.txt` (NumPy `savetxt`, `%.10e`–`%.16e`, header lines starting with `#` give parameters and column names); `plot_*.py` scripts only read data.
- **Recompute rules:** most data scripts skip files that already exist. Delete the file or pass `force` to recompute.
- **Parallelism:** joblib (`N_JOBS = -1` or a number; loky backend). On keldysh the production defaults were 128; edit `N_JOBS`/`THREADS` locally on keldysh rather than committing.
- **Code language:** existing comments, docstrings and printed messages are in Spanish; new ones are written in English (since 2026-12-20). Variable names are mixed English/Spanish; keep the existing names.
- **Data file names encode parameters:** `cv{J}`, `sign{±1}`, `nL{N}_nth{N}`, `eps1{..}_eps2{..}`, `L{Λ/√2}`, `dw{δω}`, `_PAPS`. Matrices are saved with rows = first axis named in the header (usually Λ, Δ or λ2) and columns = second (θ or λ1).
- **Fock truncation:** `_Mof_Lam(Λ) = min(170, max(50, ceil(4Λ²) + 25))` for the single-mode block. Two-mode exact states use M = 75 photons per cavity, padded to 85 for the recentring displacements.
- **Optional JAX:** scripts detect `jax`. Without it the Newton polish and minimum-variation steps are skipped (the paper data were generated with JAX on keldysh).

### 4.3 Figure conventions

- **Fermion parity colour code:** red = odd, blue = even (`seismic` colormap, $\tanh(\delta E/t)$). Other quantities avoid red/blue when they appear in the same figure (e.g. Fig. 3(a) cuts use `CUT_SCHEME = 'inferno-D'`). Fig. 4 ended up using the **red-blue** variant (byte-identical to `Paper_figures/fig4_wigner_cats.pdf`), consistent with its caption "Cat_+ (red), Cat_− (blue)".
- **Legends:** method names capitalised: "Variational", "Exact".
- **Axis ticks:** at most one decimal digit, with a common ×10^e multiplier (`SciFormatter`, `sci_formatter`).
- **Fonts:** LaTeX rendering (`usetex`) when available. Large font sizes (`_BASE_RC`: 26 pt labels, 22 pt ticks) because panels are shrunk in two-column layout.
- **Output formats:** PNG (300 dpi) + SVG + PDF for paper figures. The PDF is what goes into `Paper_figures/` (renamed `figN_*.pdf`).
- **Panel letters:** (a), (b), … with `LETTER_FS = 24–26`.

### 4.4 Writing conventions (manuscript and notes)

- **APS style:** "Figure 1" at the start of a sentence, "Fig. 1" elsewhere, panels "Fig. 1(a)". Figures numbered in order of first citation.
- **Concise appendices:** only what the main text needs.
- **Reviews:** report only real errors and points that strengthen the main results; no filler.
- **Writing rules:** Mermin's equation rules, the prose rules and the paper-structure guide (QTTG wiki) are kept in the project skill (§12) and are applied to every manuscript review (since 2026-12-20). Never change Juan's notation in manuscript text: point out a notation problem and let him decide.
- **Language:** since 2026-12-20 the whole project is in English: manuscript, abstracts, notes, documentation, conversations with Claude and commit messages. Older working notes (`Overleaf/Kitaev_Holstein/main.tex` and the topical notes) remain in Spanish.

### 4.5 Workflow rules (agreed)

- **Git:** Juan makes all commits and pushes. Never commit or push on his behalf.
- **Edits:** minimal diffs. Change only what was asked; never rewrite files from scratch when targeted edits were requested.
- **keldysh processes:** never kill processes that are not part of the current job. Another project (in Julia) runs on keldysh under the same user. Kill only by explicit PID or with a specific pattern such as `pkill -f do_wigner4d`, **never** `pkill -u $USER python`.
- **PowerShell commands:** commands for the PC are given for PowerShell, with real paths.
- **Data movement:** data go from keldysh to the PC with `scp`; code goes to keldysh only through git (`git pull`).
- **Physics discussions:** discuss and derive; don't write code or run analyses that were not requested. Math in chat is written in rendered LaTeX, with no single-letter abbreviations of trig or hyperbolic functions.
- **Validation:** cross-check algebra numerically whenever possible.

---

## 5. Repository map and history

### 5.1 Three generations of work

| Generation | Period (git) | Where | What |
|---|---|---|---|
| 1. Notebooks | Jul–Sep 2026 (first commit 2026-07-15) | `kitaev_holstein.ipynb`, `isometric_…`, `anisotropic_…`, `single_…` | Exact diagonalization studies, parity maps, photon observables, legacy D·S variational ansatz, first cats and Wigner functions |
| 2. Root scripts | Aug–Oct 2026 | `*.py` in the root | Marginal negativities, information-resource maps (exact and legacy variational), trisqueezing and first (P+AP) versions, conditional displacement |
| 3. Production | Oct–Dec 2026 | `variational_P_AP/` | Closed-form (P+AP)S, data/figure split, all six paper figures, optimizer test battery, δω study |

### 5.2 Top-level map

```
KitaevHolstein/
├── variational_P_AP/            ← CURRENT CODE (see §8)
│   ├── *.py                     data scripts (keldysh) and plot_*.py (PC)
│   ├── Figures/<topic>/[data/]  outputs (not in git)
│   ├── delta_omega/             detuned-cavity study (§11)
│   ├── variational_tests/       optimizer test battery (§10.1)
├── QuantumNanophotonics2027/    QN 2027 abstract + clean manuscript copy (§13, §14)
├── Overleaf/                    paper versions (Dimero_Kitaev_Cavidades_paper/) and Spanish notes (Kitaev_Holstein/) (§13)
├── Documentation/               this file + FILE_INVENTORY.md
├── system_figures/              Fig. 1 sketch drafts; fig1_mw.pdf = Fig. 1
├── *.ipynb                      generation-1 notebooks (§12.1)
├── *.py (root)                  generation-2 scripts (§12.2)
├── cat_state_information_resources_*/   exact and legacy maps (Λ, θ)
├── cat_state_variational_params_*/, variational_params_*/   legacy notebook data
├── output_dir_M12_*/, output_appendix_*/                    notebook ED data
├── Resultados*/, Observables_Variacional/, paper_figures/, figures/   legacy figures
├── writing-block-legible.md, writting_report2.md            simulated referee reports
└── .gitignore
```

### 5.3 Git state (2026-12-20)

- **End of the 2026-12-20 sessions:** HEAD `379a26b` (documentation and file inventory; `4ff1210` before it: Fig. 6 with LW = 2.0 and the analytic-band variant, §7), 108 commits, in sync with `origin/main` at the last fetch. Uncommitted: this documentation update. `Claude outputs/` now holds only `manuscript_with_labels.txt` (ignored by git as `*.txt`; see §16). The bullets below describe the state before the second session.
- 105 commits; last commits `fc75ab8` (documentation, PDF output and 𝒱 labels in the plot scripts, Appendix C work, referee reports ignored), `342b1b1` (documentation language set to English), `6c420ad`, `0b10bbf` and `5ca0232` (documentation updates, `.gitignore`, clean-up, file inventory), all 2026-12-20. Branch `main` is in sync with `origin/main`.
- 145 tracked files: all code, `isometric_kitaev_holstein.ipynb`, `system_figures/*.svg`, a few legacy data sets, 26 JSON files of the test battery, and `run_test.log`. The legacy data sets are the unsigned exact maps nL32 and nL200, the legacy variational maps nL32/200/300, and 2 `Resultados_aniso/*.txt`; the signed exact maps `…exact_sign±1_…` are not tracked.
- No uncommitted code changes: the 2026-12-14 plot-script changes (PDF output, δ→𝒱 labels) and the Appendix C work were committed in `fc75ab8`.
- Untracked, not ignored: none. `Documentation/` and `system_figures/fig1_mw.pdf` are tracked; `Overleaf/`, `QuantumNanophotonics2027/` and the referee reports `writing-block-legible.md`, `writting_report2.md` are ignored.
- `.gitignore` ignores all data/figure outputs, `*.ipynb` (with the big notebooks named explicitly), `*.txt *.json *.png *.csv *.npy *.log` and `_tmp*`, plus the referee reports, `Overleaf/` and `QuantumNanophotonics2027/` (local copies, not in the repo). `variational_P_AP/delta_omega/.gitignore` ignores `data/` and `data_test/`.
- Notable commits:
  - `e4c65d2` primer commit (07-15)
  - `4558c78` .gitignore for outputs (08-20)
  - `d60b537` stop tracking large notebooks (10-20)
  - `eb8a9b4` trisqueezing (10-20)
  - `27a6a87` A + AP ansatz (10-21)
  - `1e678d4` analytic variational ansatz (10-22)
  - `ee58fec` ansatz benchmarking (10-23)
  - `4a45598` data/figure separation (10-28)
  - `7a626b2` J/ω0 = 0.5, 1, 1.5 sub-folders (10-28)
  - `3831c4d` Fig. 2 scripts (11-21)
  - `f2e581c` parity witness tests (11-21)
  - `93629f1` 300×300 X1X2/cov grids + Fano scripts (11-22)
  - `f65f64d`…`b824c5e` Appendix C (12-08)
  - `5ca0bd9`, `8426b7f` δω study (12-09)
  - `a8554bf` BLAS fix (12-10)

---

## 6. Computing environment: PC and the keldysh cluster

### 6.1 PC (Windows)

- Folder on OneDrive: `C:\Users\yumab\OneDrive\Documentos\KitaevHolstein`. The shell is PowerShell.
- Python with NumPy, SciPy, Matplotlib (LaTeX available for `usetex`), joblib, QuTiP, optionally JAX. Jupyter for the notebooks.
- Plot scripts run here after copying data from keldysh. Heavy data scripts are run on keldysh.
- LaTeX: the manuscript is compiled on Overleaf (local copy in `Overleaf/Dimero_Kitaev_Cavidades_paper/`). The QN abstract compiles with XeLaTeX (needs Arial; Liberation Sans is a metric-compatible fallback).

### 6.2 keldysh (cluster)

- Project path `~/KitaevHolstein` = `/home/jmayorga/KitaevHolstein` (seen in `fig_appendixC.log`), user `jmayorga`.
- 128 cores (joblib reports "LokyBackend with 128 concurrent workers").
- Python 3.9 with NumPy ≤ 2.0. Consequence: matmul on non-contiguous views does not call BLAS → see §9.7.
- **Shared machine:** another project of Juan's (Julia code) runs there too. Do not kill unrelated processes (§4.5).
- **Typical cycle:**

  ```bash
  # on keldysh
  cd ~/KitaevHolstein && git pull
  cd variational_P_AP/delta_omega          # or variational_P_AP
  nohup python do_states.py > do_states.log 2>&1 &
  tail -f do_states.log                    # monitor
  top -u jmayorga                          # check load (other project's Julia processes are also there)
  kill <PID>                               # stop only our own job, by PID (or: pkill -f do_states)
  ```

  ```powershell
  # on the PC (PowerShell): copy results back, then plot
  cd C:\Users\yumab\OneDrive\Documentos\KitaevHolstein\variational_P_AP\delta_omega\data
  scp -r keldysh:~/KitaevHolstein/variational_P_AP/delta_omega/data/maps keldysh:~/KitaevHolstein/variational_P_AP/delta_omega/data/cuts keldysh:~/KitaevHolstein/variational_P_AP/delta_omega/data/checks .
  cd ..
  python plot_delta_omega.py
  python plot_delta_omega.py -1
  ```

  (`keldysh:` stands for the SSH host alias in `~/.ssh/config`; adjust it if yours is spelled differently.)
- **Local, uncommitted edits on keldysh** for the δω runs: `N_JOBS = 64` in `do_states.py`, `do_resources.py`, `do_x1x2.py`; `N_JOBS = 16`, `THREADS = 4` in `do_wigner4d.py`.
  - When patching with `sed`, account for the double space in `N_JOBS  =`, e.g. `sed -i -E 's/^N_JOBS[[:space:]]*=.*/N_JOBS = 64/' do_states.py`.
  - Optional clean-up afterwards: `git checkout -- do_states.py do_resources.py do_x1x2.py do_wigner4d.py`.
- Harmless warning at the end of joblib runs: `resource_tracker` "leaked semaphore objects".

---

## 7. Paper figures: full production pipeline

All paths relative to `variational_P_AP/` unless they start with `../`. "keldysh" = run there with `nohup … &`, then copy the `data/` folder back. Final PDFs are copied by hand into `Overleaf/Dimero_Kitaev_Cavidades_paper/Paper_figures/` and `QuantumNanophotonics2027/<paper>/Figures/` with the names below (byte identity verified 2026-12-20).

| Paper figure | Data script(s) (keldysh) | Data location | Plot script (PC) | Output used in the paper |
|---|---|---|---|---|
| **Fig. 1** system sketch + parity-selected modes | — (drawn by hand, SVG) | — | — | `../system_figures/fig1_mw.pdf` → `fig1_systemsketch.pdf` |
| **Fig. 2** parity maps $\tanh(\delta E/t)$ | `fig2_paritydiagrams.py` (`a`, `bcd` or all) | `Figures/paper_fig2/data/` | `plot_fig2_paritydiagrams.py` | `Figures/paper_fig2/parity_maps_2x2_PAPS.pdf` → `fig2_parity_maps.pdf` |
| **Fig. 3** (a) $F_1$, $(\Delta X_1)^2$ cuts; (b) $\langle X_1X_2\rangle_r$ map | `fano_lam1lam2.py` (four ε sign sets), `X1X2_theta_delta.py` (SWEEP; Fig. 3b uses ε1 = ε2 = 0.25, Λ/√2 = 1) | `Figures/fig_fano/data/`, `Figures/fig_X1X2/data/` | `plot_fig3_fano_X1X2.py` | `Figures/paper_fig3/fig3_fano_X1X2_PAPS.pdf` → `fig3_fano_X1X2.pdf` |
| **Fig. 4** Wigner functions of Cat_∓ + $\mathcal V_W(\Lambda)$ | `wigner_cats.py` (maps/cuts); `variational_P_AP_cat.py` (negativity curves) | `Figures/paper_fig4/data/`, `Figures/cat/data/cat_PAPS/negativity_*_cv1.0.txt` | `plot_wigner_cats.py` | `Figures/paper_fig4/wigner_cats_PAPS_red-blue.pdf` → `fig4_wigner_cats.pdf` |
| **Fig. 5** $S,\mathcal V_1,\mathcal V_2$ maps + θ cut | `information_resources_heatmap.py` (maps, 300×300, Λ ∈ [0.05, 6], θ ∈ [0, 2π]); `marginal_negativities.py` (exact cuts, 64 θ); `marginal_negativities_variational.py` (PAPS cuts, 301 θ) | `Figures/cat/data/cat_state_information_resources_PAPS_sign±1_…/cv*/`, `Figures/cat/data/marginal_negativity_vs_theta_*` | `plot_figure5_1x4.py +1 1.0` | `Figures/cat/info_resources/heatmaps/figure5_1x4_nLvar300_PAPS_sign+1_cv1.0.pdf` → `fig5_information_resources.pdf` |
| **Fig. 6** (App. C) benchmark | `variational_P_AP.py` (panels a, b); `variational_P_AP_cat.py` (c: `sweep_cut`, d: `sweep_params`); `fig_appendixC.py` (inset δ_α = 0.5) and `fig_appendixC.py kappa` (κ fix at Λ → 0) | `Figures/anstaz/data/`, `Figures/cat/data/cat_PAPS/`, `Figures/appendixC/data/` | `plot_fig_appendixC.py` | `Figures/appendixC/appC_2x2_infidelity_PAPS.pdf` → `fig6_appendixC.pdf` |

Since 2026-12-20, `plot_fig_appendixC.py` draws every curve with LW = 2.0 and also writes `Figures/appendixC/appC_2x2_infidelity_analytic_PAPS.{png,svg,pdf}`: Fig. 6 with the weak- and strong-coupling asymptotes of η/2, −r and κ as shaded bands in panel (d) (§10.5). That variant is not used in the paper. LW = 2.0 is the definitive Fig. 6 (Juan's working copy, decision 2026-12-20); the local `fig6_appendixC.pdf` copies in `Paper_figures/` and in the QN folder predate it and are not updated (§13.1).

PC command sequence to regenerate all paper figures from existing data (from `variational_P_AP\`):

```powershell
python plot_fig2_paritydiagrams.py
python plot_fig3_fano_X1X2.py
python plot_wigner_cats.py
python plot_figure5_1x4.py +1 1.0
python plot_fig_appendixC.py
cd delta_omega
python plot_delta_omega.py
python plot_delta_omega.py -1
```

keldysh command sequence to regenerate all paper data from scratch (order matters because of dependencies):

```bash
cd ~/KitaevHolstein/variational_P_AP
nohup python variational_P_AP.py        > vpap.log 2>&1 &     # Figures/anstaz/data
nohup python variational_P_AP_cat.py    > vpapcat.log 2>&1 &  # Figures/cat/data/cat_PAPS
nohup python fig2_paritydiagrams.py     > fig2.log 2>&1 &
nohup python fano_lam1lam2.py           > fano.log 2>&1 &
nohup python X1X2_theta_delta.py        > x1x2.log 2>&1 &
nohup python cov_theta_delta.py         > cov.log 2>&1 &      # optional (not in the paper)
nohup python wigner_cats.py             > wcats.log 2>&1 &
nohup python information_resources_heatmap.py > irh.log 2>&1 &
nohup python marginal_negativities.py   > mneg.log 2>&1 &
nohup python marginal_negativities_variational.py > mnegv.log 2>&1 &
nohup python fig_appendixC.py           > fig_appendixC.log 2>&1 &    # δ_α = 0.5 (pass 1.0, 1.5 for the others)
python fig_appendixC.py kappa                                         # after variational_P_AP_cat.py
# exact reference maps (root script):
cd .. && nohup python exact_information_resources_heatmap.py > exact_irh.log 2>&1 &
```

Don't launch all of these at once on a shared machine. Each one uses `N_JOBS = -1` or 128 cores.

---

## 8. Production code reference (`variational_P_AP/`)

### 8.1 Core modules

**`variational_P_AP.py`** — ground state of a parity block with (P+AP)S.

- **Parameters:** `omega0 = 1`, `eps1_val = eps2_val = 0.25`, `cv_list = [0.5, 1.0, 1.5]`, `KAP_MAX = 1`, `LAM_F2 = linspace(0.025, 4√2, 400)`.
- **Functions:**
  - `FockOps`/`get_ops`: generators in truncated Fock space.
  - `disp_matrix`: $\langle m'|D(\alpha)|m\rangle$ via generalized Laguerre polynomials.
  - `sector_params`: (ε, ε′, J) of each sector.
  - `_F_G`, `closed_ABC`: closed matrix elements.
  - `energy_closed`, `energy_closed_sym`: 6- and 3-parameter functionals.
  - `var_states`: Fock vectors built only at the optimum.
  - `weights_2x2`: $c_\uparrow,c_\downarrow$.
  - `_seeds`, `_bounds`, `_run_seeds`: multi-start L-BFGS-B, κ seeds (0.15, 0.5, 0).
  - `_energy_closed_jax`, `_ad`, `_polish_newton`: damped-Newton / Levenberg–Marquardt with exact ∇E and Hessian.
  - `_min_variation`: among points with $E\le E^*+10^{-12}|E^*|$, take the one closest to the previous Λ point; removes jumps between quasi-degenerate minima.
  - `minimize_sector`, `exact_ground`, `sweep_Lambda` (continuation).
  - `save_fig2`, `tests_pre`/`tests_post`.
- **Imported by** the X1X2, cov, Fano, Fig. 2, App. C and parity scripts.

**`variational_P_AP_cat.py`** — cats at resonance.

- **Constants:** `RHO = 1` (θ = π/4). Grids: `LAM_PARAMS` (200 pts to 4√2), `LAM_INFID_TWIN` (200 to 5), `LAM_INFID` (300 to 5), `LAM_CUT` (√2·linspace(0.01, 4, 300)), `LAM_NEG_EX` (200 to 7), `LAM_NEG_VAR` (300 to 7). Wigner grids `X_NEG` (−8…8, 801), `P_NEG` (−5.5…5.5, 551), `WIG_GRID` (−4.2…4.2, 301). Joint Wigner: Λ = 3√2, even sector, sign −1, N = 50, `UV_JOINT` (−3.5…3.5, 201).
- **Functions:**
  - `energy_paps_closed`, `minimize_cat`: with JAX polish and min-variation.
  - `variational_cat_vector`, `E_cat_exact`, `exact_cat_state`.
  - `_overlap_staircase`: staircase Fock cutoff for $\langle v_1|D(\Lambda)|v_2\rangle$, as in the original notebook.
  - `wigner_cat`, `wigner_pure_padded`, `wigner_negativity`.
  - `cat_bimodal`, `wigner_joint_cut_exact`.
  - `save_*`.

**`conditional_displacement.py`** — conditional mean $\langle b^\dagger\rangle_\uparrow$ and variance; closed form `mean_b_paps`.

### 8.2 Data scripts for the paper

| Script | Grid / parameters | Notes |
|---|---|---|
| `fig2_paritydiagrams.py` | (a) g, Δ ∈ [0, 2], 300×300, ε = 0.25 t, isotropic; (b–d) g1, g2 ∈ [0, 2] first quadrant, 300×300, ε1 = t, ε2 = 1.25² t, Δ/t = 0.5, 1, 1.5 | Odd sector computed once per panel (independent of Δ); continuation along rows; mirror reconstruction available (`MIRROR`) |
| `fano_lam1lam2.py` | λ1, λ2 ∈ [0, 2], 100×100 maps; cuts at λ1 = 0.6, 1.0, 1.25 with 400 points; `EPS_SETS` = (±0.25, ±0.25); Δ = t = ω0 = 1 | Sector chosen with δE; for \|δE\| ≤ `TOL_DEG` = 1e-9 the odd sector is taken (exact degeneracy on ε̃_i = 0 lines); cuts on a degenerate line use the left limit (`CUT_SHIFT`); args `eps1 eps2 [map\|val]` |
| `X1X2_theta_delta.py` | θ ∈ [0, π/2] × Δ/t ∈ [0, 2], 300×300; `SWEEP` = (0.25, 0.25, L) and (1, 1, L) for L = Λ/√2 = 1.0, 1.5, 3.0 | Saves both sectors and δE; validation (`VAL_THETA × VAL_DELTA`) vs exact lab-frame diagonalization (`lab_ground`, N 30–160); args `eps1 eps2 L [map\|val]` |
| `cov_theta_delta.py` | same as above | Lab-frame covariance; files prefixed `cov_` |
| `wigner_cats.py` | `PANELS` = (Λ/√2 = 2, sign −1), (3, +1); map 451×201 in (Re α ∈ [−4.5, 4.5], Im α ∈ [−2, 2]); exact cuts 41/25 points | Panel (c) reuses `negativity_*_cv1.0.txt` |
| `information_resources_heatmap.py` | Λ ∈ [0.05, 6] (300) × θ ∈ [0, 2π] (300), N_FOCK = 40, `CV_LIST = [1.0, 0.5, 1.5]`, signs ±1, 128 jobs | Uses `minimize_cat` (η, r, κ); adaptive Wigner grid |
| `marginal_negativities.py` | Λ = 2√2, 3√2; θ ∈ [0, π] (64); nph_wig = 85; Wigner grid x ∈ [−4.2, 4.2], p ∈ [−3, 3] (251×251) | `DENSE_EIGH = False` (Lanczos on one sector), `FAST_WIGNER = True` (qutip.wigner) |
| `marginal_negativities_variational.py` | same Λ; 301 θ | (P+AP)S two-mode cat in the site basis |
| `fig_appendixC.py` | δ_α = 0.5 (default; also 1.0, 1.5), J/ω0 = 0.5, 1, 1.5, LAM_F2 | ε = +δ, ε′ = −δ (ε̃_+ = 0); args: `[δ] [force]` or `kappa` |
| `parity_maps_eps_1x3.py` | λ, Δ ∈ [0, 1.5], 250×250, ε = 0, 0.5, 1 | Computes and plots |

### 8.3 Plot scripts

See `FILE_INVENTORY.md` for each one's outputs. Key CLI usages:

- `plot_X1X2_theta_delta.py [eps1 eps2 L]`, `plot_cov_theta_delta.py`, `plot_dE_theta_delta.py`
- `plot_fano_lam1lam2.py [eps1 eps2]`
- `plot_fig3_fano_X1X2.py [test]` (colour tests)
- `plot_figure5.py sign [J]`, `plot_figure5_1x4.py sign [J]`, `plot_figure5_1x4_2cuts.py sign [J]`, `plot_information_resources_heatmap.py sign [J]`, `plot_marginal_negativities_theta.py sign [J]`, `plot_entr_neg_relation.py sign [J]`
- `plot_variational_P_AP.py`, `plot_variational_P_AP_cat.py`, `plot_wigner_cats.py`, `plot_fig_appendixC.py`

`test_colors_wigner_cats.py` makes a colour test sheet. `migrar_cv1.py` is a one-off migration (already applied).

---

## 9. Numerical methods in detail

### 9.1 Exact diagonalization

- **Single-mode block:** $H_\alpha$ in the Fock basis of $b_\alpha$ with cutoff `_Mof_Lam(Λ)`; $D(\Lambda)$ is analytic.
- **Two-mode site basis:** Lang–Firsov frame $|m_1m_2\rangle$, cutoff M = 75 per cavity; ground state of one sector by Lanczos (`eigsh`).
- **Legacy notebooks:** M = 12 photons per cavity in the full Lang–Firsov Hamiltonian (`output_dir_M12_*`).

### 9.2 Variational optimization

1. Multi-start L-BFGS-B within bounds (|r| ≤ 1.5, κ ∈ [0, 1]), continuation in Λ (warm start).
2. Newton polish with JAX ∇E and Hessian.
3. Minimum-variation selection to follow a smooth branch.

Fock vectors are built only at the optimum, to check $E_{\rm closed}=E_{\rm Fock}$ (≤ 6e-15) and leakage into the last Fock levels (≤ 1e-20).

### 9.3 Cats and the exact overlap

- Exact cats are obtained by recentring the exact branches ($\varphi_\uparrow,\varphi_\downarrow$) and projecting.
- The exact overlap $o_{\rm ex}$ uses a staircase Fock cutoff (`_overlap_staircase`) to avoid truncation artefacts; the same cutoff is applied to $o_{\rm var}$.
- Exact curves are lightly smoothed (Savitzky–Golay / spline) only in plots.

### 9.4 Wigner functions

- **Single mode:** $W(\alpha)=(2/\pi)\sum_n(-1)^n|\langle n|D(-\alpha)|\psi\rangle|^2$ on padded Fock vectors.
- **Marginals:** from the reduced density matrix; the fast path uses `qutip.wigner`.
- **Grids:** adaptive in Λ (`wigner_grid`). Normalization $\int W$ is stored as `norm*` and checked (≥ 0.997).

### 9.5 Entanglement

- $S(\rho_1)$ and $E_N$ of the pure two-mode state (log2) from the Schmidt spectrum.
- Effective rank: eigenvalues > 1e-4.

### 9.6 Total two-mode Wigner negativity (δω study)

- Tensor $T[g,m,n]=\langle m|D(2\alpha_g)(-1)^{\hat n}|n\rangle$ (`parity_disp_tensor`), with $W(\alpha_1,\alpha_2)=(2/\pi)^2\langle\Pi_1(\alpha_1)\Pi_2(\alpha_2)\rangle$.
- For a pure state $P[m_1,m_2]$: $W[g_1,g_2]=(2/\pi)^2\sum_{kl}(P^TT_1P)_{kl}T_2(\alpha_{g_2})_{kl}$, i.e. matrix products per row of Λ.
- The inner mode (the cavity with more weight in $b$) is upsampled ×4 along Im α with splines before taking |W|.
- Production steps: dx = 0.07, dp_outer = 0.05, dp_inner = 0.025, up = 4.
- Subtracting $\mathcal V_W(\delta\omega)-\mathcal V_W(0)$ point by point on the same 4D grid cancels the discretization error.

### 9.7 Performance bug and fix (important for keldysh)

- **Cause:** in `wigner4d_negativity`, `A.real @ TR.T` used non-contiguous views. With NumPy < 2.3 (keldysh) this matmul does **not** use BLAS (~3 GFLOPS, single thread).
- **Fix** (commit `a8554bf`, `do_core.py` ~L329):

  ```python
  A = (P.T @ T1[gg] @ P).reshape(len(gg), n*n)
  AR, AI = np.ascontiguousarray(A.real), np.ascontiguousarray(A.imag)   # numpy < 2.3 no usa BLAS
  W = pref*(AR @ TR.T - AI @ TI.T)               # (c, nx·npi)           # con vistas no contiguas
  ```

- **Effect:** ×9 speed-up, identical results to the last bit. The full 4D production took 90.7 min after the fix. This also explains why check C6 took 46 min before it; `checks_summary.txt` on the PC is from that pre-fix run.

---

## 10. Validation and benchmarks

### 10.1 Optimizer test battery (`variational_P_AP/variational_tests/`)

- **Setup:** cases odd3 (production, reduced), odd6 (general functional without symmetry), even6 (production); J/ω0 = 0.5, 1, 1.5; Λ = 0.05…5.65 step 0.1 (57 values).
- **Levels:** 1 = local optimizers; 2 = global optimizers; 3 = stationary points, gradient flow, Davidenko continuation; 4 = analysis. Run with `bash run_all.sh <cores>` (or `run_all.ps1`); resumable.
- **Verdict** (`results/level4/report.txt`, run on the PC):
  - Production (odd3, even6) reaches the reference energy within 1e-9 at all but 11 `prod_warm` points (max ΔE ≈ 2e-9).
  - Spread of physical quantities between converged methods ≤ 7.8e-5; reference optima satisfy KKT with positive-definite Hessians.
  - **odd6** finds symmetry-broken minima with *lower* variational energy for Λ ≳ 3 (ΔE down to −1.4e-2 at J = 1.5), but with fidelity ≈ 0.50 against the exact state, versus 0.997–0.9998 for odd3. The exact ground state is Rabi-parity symmetric, so the symmetric reduction used in production is the physically right choice. A few Λ values have competing minima within 1e-2 (listed in section 5 of the report).

### 10.2 Appendix C runs (`fig_appendixC.log`, δ_α = 0.5)

- 3.7 min with 128 workers.
- No variational-bound violations; $|E_{\rm closed}-E_{\rm Fock}|\le6\times10^{-15}$; κ ∈ [0.002, 0.485], never at the bounds.
- max(1 − F) = 4.1e-5 / 1.5e-4 / 3.1e-4 for J/ω0 = 0.5 / 1 / 1.5. The Newton polish lowers the energy by ≤ 8e-10.

### 10.3 δω checks (`delta_omega/data/checks/checks_summary.txt`): 13 PASS, 0 FAIL

| Check | What | Result |
|---|---|---|
| C1 | δω = 0 reproduces Fig. 5(d) exact circles (δ1, δ2, E_N, S) | max \|Δ\| = 9.9e-9 |
| C2 | Joint photon parity $\langle(-1)^{m_1+m_2}\rangle=-{\rm sign}\cdot s$ | 1.2e-14; ground-state s = −1 |
| C3 | Symmetry (θ, δω) ↔ (π/2 − θ, −δω) with δ1 ↔ δ2 | 3.1e-14 |
| C4a | $\langle B^\dagger B\rangle\le(\delta\omega/\omega_0)^2\sin^22\theta\,m$ for δω/ω0 ≤ 0.1 | max ratio 0.130 |
| C4b | δω² scaling | exponents 1.96–2.00 |
| C4c | Frame identity $\langle B^\dagger B\rangle_{\rm LF}=\sum p_\pm\langle B^\dagger B\rangle_{\rm Cat\pm}$ | 8.5e-14 |
| C5 | Cutoff M = 75 vs 90 at δω/ω0 = 0.9, Λ/√2 = 4 | 5.6e-9; truncation loss ≤ 2.7e-15 |
| C6a | 4D tensor vs `wigner_joint_cut_exact` | 1.5e-8 |
| C6b | Total $\mathcal V_W$ flat in θ at δω = 0, Λ/√2 = 2, equal to the single-mode cat (0.162558) | variation 3.4e-5, deviation ≤ 4.9e-5 |
| C6c | Same at Λ/√2 = 4 (0.315612) | 1.6e-5 |
| C7a | $\langle X_1X_2\rangle_r$ vs exact lab diagonalization (12 points of Fig. 3b) | 4.7e-13 |
| C7b | Cutoff 30 vs 40 at δω/ω0 = 0.9 | 5.0e-14 |
| C7c | δω → −δω, θ → π/2 − θ | 5.8e-14 |

### 10.4 Simulated referee reports

- `writing-block-legible.md` and `writting_report2.md` independently re-derived the parity-block reduction, the unitary equivalence at $t=\Delta$, the full variational functional (App. B), the transformation chain (App. D), the quadrature correlation, and the pure-loss bound (App. E). Both report them **confirmed**.
- Figs. 2, 3, 4, 5(d) and 6 were reproduced quantitatively.
- Their critical points drove the revision (§13.3).

### 10.5 Analytic approximations: the V13 note and asymptotic parameters (2026-12-20)

An analytic note by the advisor (Spanish, "Derivación completa y auditoría de la aproximación analítica V13"; received as an attachment, no local copy kept) proposes three approximations for one Rabi block. In (P+AP)S language: the polaron Φ2 is η = r = κ = 0; K2-coh is (P+AP) with η = r = 0 and κ free (closed form through a Löwdin basis, checked against a 4×4 Ritz diagonalization to 5.6e-15); V13 is the D·S state with first-order weak-coupling parameters (κ = 0, squeezing replaced by a coherent pair), followed by a Ritz step and one Krylov (residual) step, which regenerates the antipolaron. All formulas and the note's table were reproduced; no errors. Verdict (Juan): no improvement for the paper. A Spanish reply in third person was written; it is on Overleaf and was sent to the advisor.

Resonant ladder, 46 points, Λ/√2 ∈ [0.1, 4]:

| max over Λ | J/ω0 = 0.5 | 1.0 | 1.5 |
|---|---|---|---|
| ΔE/ω0, polaron | 1.01e-1 | 3.32e-1 | 6.35e-1 |
| ΔE/ω0, K2-coh | 2.62e-2 | 8.68e-2 | 1.66e-1 |
| ΔE/ω0, V13 | 2.22e-3 | 7.54e-3 | 1.73e-2 |
| ΔE/ω0, (P+AP)S | 4.26e-3 | 1.39e-2 | 2.58e-2 |
| ΔE/ω0, (P+AP)S + one Krylov step | 1.07e-3 | 3.25e-3 | 5.71e-3 |
| 1 − F, V13 | 9.80e-4 | 4.59e-3 | 1.26e-2 |
| 1 − F, (P+AP)S | 8.55e-4 | 2.52e-3 | 4.88e-3 |
| 1 − F, (P+AP)S + one Krylov step | 2.49e-4 | 9.83e-4 | 2.60e-3 |

V13 has smaller energy errors than (P+AP)S (because of the Krylov step) but larger infidelities; the same Krylov step added to (P+AP)S beats both.

Fig. 2 parity boundaries, maximum Hausdorff distance to the exact boundary in g/t: Δ/t = 0.5: polaron 3.1e-1, K2-coh 3.8e-2, V13 4.7e-3, (P+AP)S 4.5e-4; Δ/t = 1.5: 2.8e-1, 7.2e-2, 5.8e-3, 2.1e-4. At Δ/t = 1 the boundaries are the exact lines; (P+AP)S agrees pointwise to ~1e-6 (a Hausdorff value of 1.7e-2 there is a contour artefact at (1, 2)). Panel (a) was not checked.

Asymptotic parameters of (P+AP)S at resonance (not in the paper, decision 2026-12-20):

- Weak coupling, κ-adapted: $\eta/2=\Lambda[(1+\kappa)J/(\omega_0+2J)-\kappa]/(1-\kappa)$, $r=-J\omega_0\Lambda^2/[2(\omega_0+2J)^2]+\kappa(\Lambda-\eta)^2/(1+\kappa)^2$, so η ∝ Λ and r ∝ Λ². At small Λ the energy does not fix η, r and κ separately; the κ plateau ≈ 0.146 in Fig. 6(d) comes from the continuation of the minimizer.
- Strong coupling: $\kappa\simeq J_\alpha/(\omega_0\Lambda^2)$ (antipolaron from virtual hopping): within 2.2% at Λ/√2 = 2 and ≤ 0.7% at 3 and 4 for J/ω0 = 0.5, 1, 1.5.
- Against the Fig. 6(d) data (J/ω0 = 1), the relative mismatch reaches 1%/5%/10% at Λ/√2 = 0.27/0.57/0.75 for η/2, 1%/5% at 0.31/0.75 for −r (max 7.3% up to Λ/√2 = 1.5), and 1%/5%/10% at 2.50/1.83/1.75 for κ. The bands of the analytic Fig. 6 variant use η/2 for Λ/√2 < 1.5, −r for < 1.55 and κ for > 1.65.

---

## 11. Detuned-cavity study (δω ≠ 0)

### 11.1 Purpose and setup

Answer the referee concern that $\omega_1=\omega_2$ is a structural assumption.

- **Detuning:** $\delta\omega=(\omega_1-\omega_2)/2$, $\omega_0=(\omega_1+\omega_2)/2$, $\delta\omega/\omega_0\in\{0,0.1,0.5,0.9\}$.
- **Fixed geometry:** $\lambda_i=g_i/\omega_i$ fixed so $\Lambda,\theta$ do not change with δω, and the sweet spot $\varepsilon_i=\lambda_i^2\omega_i$ keeps $\delta_o=0$.
- **Sector and symmetry:** odd sector at the sweet spot. Exact symmetries survive (U2 equivalence, $S'=s_x(-1)^{m_1+m_2}$), and the ground state is solved separately in each $S'$ subspace.
- **Grid:** Λ/√2 = 0.125…4 (32) × θ (33, including π/4); M = 75 (pad 85).

### 11.2 Pipeline (keldysh)

1. `do_checks.py`
2. `do_states.py` (states stay on keldysh, ~490 MB)
3. `do_resources.py`
4. `do_x1x2.py`
5. `do_wigner4d.py` (cut + maps)

Then copy `data/maps`, `data/cuts`, `data/checks` to the PC and run `plot_delta_omega.py` (figures A–E, +1) and `plot_delta_omega.py -1` (A and C for Cat_−). `DO_TEST=1` runs everything on small grids into `data_test/`.

### 11.3 Results (confirmed numbers)

- **Mode leakage.** $\langle B^\dagger B\rangle$ of the ground state reaches 1.65e-15 / 3.3e-4 / 1.1e-2 / 0.13 for δω/ω0 = 0 / 0.1 / 0.5 / 0.9.
  - Perturbative bound: $\langle B^\dagger B\rangle\lesssim(\delta\omega/\omega_0)^2\sin^22\theta\,m$.
  - In the dominant Cat_+: ≤ 0.074 (δω = 0.9) and 0.003 (δω = 0.5), maximal at θ = π/4.
  - The Cat_− value 0.675 occurs only where it is unphysical (Λ/√2 = 0.125, $p_-\approx0$).
- **Entropy.** $S_{\max}\approx1.0001$–$1.0008$ (excess ≤ 8e-4).
- **Parity witness.** The sign of $\langle X_1X_2\rangle_r$ matches the ground-state parity in all 9800 points per δω (min |X| from 5.3e-3 down to 2.4e-3).
- **4D total negativity.**
  - $\int W\in[0.999984,1]$; θ-flatness at δω = 0 of 1.1–1.2e-4.
  - Cat_− at δω/ω0 = 0.9 reaches max $\mathcal V=0.3189$.
  - Cat_+ $\mathcal V_W$ drops by up to −0.3 in the wedge θ ≳ π/4 at δω/ω0 = 0.9, where cavity 2 is soft ($\omega_2=0.1\omega_0$).
  - The negativity threshold shifts as ≈ $2\sqrt{\omega_0/\Omega_b(\theta)}$ with $\Omega_b=\omega_0+\delta\omega\cos2\theta$.
- **Conclusion:** the single-collective-mode picture is quantitatively robust for moderate detuning; strong detuning mainly rescales the effective collective frequency.

### 11.4 Status

- **Extra work, not included in the final paper** (decision 2026-12-20). Kept in case a referee asks about detuned cavities; §11.3 then supports a short reply or appendix.
- Data and figures A–E are on the PC. Fig. C was reviewed (Cat_+ and Cat_−); Figs. A, B, D, E were not. Not done: optional $W_b$ panel, exact θ = 0, π/2 check, spline refinement for the marginal $\mathcal V_i$, legend position in Fig. C.

---

## 12. Legacy code, notebooks and data

### 12.1 Notebooks (generation 1)

| Notebook | Cells | Content | Outputs |
|---|---|---|---|
| `kitaev_holstein.ipynb` (86 MB, untracked) | 276 | Lang–Firsov ED (M = 12), λ sweeps for many parameter sets, theory vs numerics, sweet-spot robustness, δE/photon-weight maps on many planes, convergence in M, appendix maps, photonic observables, GS Wigner functions, squeezing attempts, Rosheng et al. comparison, Fano 3D | `output_dir_*`, `output_appendix_*`, `Resultados/`, `paper_figures/` |
| `isometric_kitaev_holstein.ipynb` (tracked) | 114 | Isotropic λ1 = λ2: spectra, energy surfaces, photonic observables, cumulants, legacy D·S variational, block fidelity, sweet-spot Wigner functions, cat probabilities, ⟨X1X2⟩ | `Resultados/`, `Observables_Variacional/` |
| `anisotropic_kitaev_holstein.ipynb` (untracked) | 153 | Anisotropic: parity maps, legacy D·S heatmaps, ⟨X1X2⟩, legacy cat ansatz, Wigner and two-mode cats, marginal negativities; cell 28 = old Fig. 2 | `Resultados_aniso/`, `paper_figures/`, `variational_params_*`, `cat_state_variational_params_*` |
| `single_kitaev_holstein.ipynb` | 20 | One cavity only | `Resultados_1cav/` |

### 12.2 Root scripts (generation 2)

| Script | Status |
|---|---|
| `exact_information_resources_heatmap.py` | **Still the source of the exact reference maps** (`cat_state_information_resources_exact_sign±1_*_nL_300_nth_300/cv*`) |
| `information_resources_heatmap.py`, `marginal_negativities.py`, `plot_*.py`, `test_lam1.py` | Superseded by `variational_P_AP/` versions |
| `variational_P_AP.py`, `variational_P_AP_cat.py` (root) | First (P+AP)/(P+AP)ST implementations, superseded |
| `variational_trisqueezing.py`, `variational_trisqueezing_cat.py` | Trisqueezing, dropped |
| `conditional_displacement.py` (root) | Superseded |

### 12.3 Legacy data folders

Described folder by folder in `FILE_INVENTORY.md`.

- `output_dir_M12_*` (ED maps), `output_appendix_*` (~750 MiB), `variational_params_*`, `cat_state_variational_params_*`, `cat_state_information_resources_*` (32/200/300 grids; exact and legacy variational).
- `Resultados*`, `Observables_Variacional`, `paper_figures`, `figures`.

---

## 13. The manuscript

### 13.1 Versions and files

| File | Description |
|---|---|
| `Overleaf/Dimero_Kitaev_Cavidades_paper/paper.tex` | First draft ("A two-site Kitaev chain with on-site photonic cavities: fermion-parity readout and nonclassical-state generation") |
| `Overleaf/Dimero_Kitaev_Cavidades_paper/paper_working_draft.tex` | Working draft (pra class) with the current title; had CHSH and logical-operations subsections (later removed) |
| `Overleaf/Dimero_Kitaev_Cavidades_paper/paper_2ndver.tex` | Second version |
| `Overleaf/Dimero_Kitaev_Cavidades_paper/paper_3rdver.tex` | Revision version with the changes in red (2026-12-19); behind the working copy |
| `QuantumNanophotonics2027/<paper>/main.tex` | Clean copy (red removed), 2026-12-19; behind the working copy |
| `Overleaf/Dimero_Kitaev_Cavidades_paper/letter.tex` | Legacy letter-format draft (pre-revision: D·S ansatz, $\delta_W$ notation, old figures); abandoned, not maintained |
| `Overleaf/Kitaev_Holstein/main.tex` | Spanish working notes (5065 lines), the derivation reference |
| `gates.tex`, `gato.tex`, `observables.tex`, `rabi.tex`, `wigner.tex` | Topical notes in `Overleaf/Kitaev_Holstein/` (see the inventory) |

Since 2026-12-20 the two Overleaf folders are no longer copies: `Overleaf/Dimero_Kitaev_Cavidades_paper/` holds the manuscript versions, `letter.tex`, `PaperReferences.bib`, `Figures/` and `Paper_figures/`; `Overleaf/Kitaev_Holstein/` holds the Spanish working notes, the topical notes and their figures and bibliography.

**Definitive manuscript:** since 2026-12-20, Juan's working copy (edited on Overleaf and pasted into conversations) is the definitive text. The local copies above are no longer synced (decision 2026-12-20); they predate the writing pass (§13.5), the language pass (§13.6) and the LW = 2.0 Fig. 6.

### 13.2 Structure of the current manuscript

1. Introduction
2. Model and exact parity reduction: two-site chain with local cavities; parity-selected collective modes; dressed sweet spot and exact block equivalence
3. Ground-state methods
4. Cavity-controlled parity and optical signatures: parity crossings induced by local polaron shifts; photon fluctuations as a remote resonance probe; nonlocal quadrature as a parity witness
5. Measurement-generated nonclassical light: collective-mode squeezed cats; two-mode cat states in the physical cavities; redistribution of nonclassicality and inter-cavity entanglement
6. Discussion and conclusions

Working copy after the 2026-12-20 writing pass (§13.5): section 6 is split into 6. Experimental implementation (`sec:implementation`) and 7. Conclusions (`sec:conclusion`).

Appendices: A. Exact parity-block reduction · B. Variational energy functional · C. Benchmarking exact versus variational ground-state wave functions (Fig. 6) · D. From the collective mode to the physical cavities · E. Marginal Wigner functions and the pure-loss bound.

Counts (working copy, 2026-12-20): 54 display environments (`equation`/`align`), every numbered line labeled (71 equation labels); 47 `\cite` commands citing 53 references; figure labels `fig:system`, `fig:parity`, `fig:Fano`, `fig:cats`, `fig:marginal`, `fig:benchmark`.

### 13.3 Revision edits applied (referee-style reports)

All were drafted in conversation and applied by Juan. They are red in `paper_3rdver.tex` and clean in the QN copy.

1. **Global ground state** (§3.5): paragraph after the cat discussion. Choosing $\varepsilon_i=\lambda_i^2\omega_0$ sets $\delta_o=\delta_e=0$, and the odd (even) block is the global ground state for $t>\Delta$ ($\Delta>t$); Figs. 4–5 are unaffected; only static couplings and a fast projective measurement are needed; parity is encoded in lobe orientation.
2. **Introduction:**
   - Buonemani et al. (*Poor man's Majorana…*, PRB **114**, 165420) added.
   - Recent experiments added: single-shot parity readout (van Loo et al. 2026) and coherent parity oscillations in coupled minimal chains (Zatelli et al. 2026).
   - Circuit-QED cat-state experiments (Vlastakis 2013, Wang 2016) and a trapped-ion trisqueezing experiment (Saner 2026) added.
3. **Sec. III ansatz references:** Bera et al. (×2), Ying et al. 2015, Leroux et al. 2017 (`\cite{bera…, bera…}`, `\cite{ying…, leroux…}`).
4. **Block equivalence along both lines** $\tilde\varepsilon_1\tilde\varepsilon_2=0$ (Sec. II).
5. **Cat-state discussion restructured** into two paragraphs (former red paragraph L296): prior routes to cats (USC Rabi ground state + qubit measurement, Ashhab–Nori, Leroux; Majorana–Schrödinger cats with one cavity, Quiroga et al. 2025; two-mode cats by engineered protocols, Ourjoumtsev 2009, Wang 2016), then the present mechanism.
6. **Both parity sectors in Fig. 5** (θ → −θ) and the condition $\varepsilon_1-\varepsilon_2=\Lambda^2\omega_0\cos2\theta$ to keep $\delta_o=0$.
7. **Leonhardt & Paul** cited at the pure-loss result in App. E ("as known for lossy detection").
8. **Discussion:**
   - Experimental scales and couplings (Stockklauser 2017, Scarlino 2022, Burkard 2020).
   - Virtual ground-state photons (Ridolfo 2012); ancilla readout (Lolli 2015); non-adiabatic switch-off (Garziano 2013).
   - The projective $\hat s_x$ measurement protocol and its timescales; joint Wigner tomography (Wang 2016).
   - Emulation platforms (Yoshihara 2017, Lv 2018, Langford 2017; Frisk Kockum 2019).
9. **Conclusion:** the variational ansatz describes weak and strong coupling analytically; quantitative deviations are confined to intermediate coupling.

### 13.4 Manuscript notes

- **Fig. 4 / 6(c) caption colours:** Fig. 4 in the paper *is* the red-blue variant, so "Cat_+ (red), Cat_− (blue)" is correct. Re-check only if another variant is chosen.
- **arXiv:** the paper is not on arXiv yet. It must not be cited as "in preparation" in abstracts.
- **No text trims (decision 2026-12-20):** the optional cuts suggested in an earlier review (last sentence of L152, the quantum-nondemolition caveat at L242, sentences of the Fig. 5 paragraph at L310) were rejected. Don't propose them again.

### 13.5 Writing pass, 2026-12-20 (second session)

Every section was reviewed against the writing rules (skill §12: Mermin's equation rules, prose rules, paper-structure guide). The corrected sections were delivered in the conversation and applied by Juan in his working copy. The local `main.tex` and `paper_3rdver.tex` on disk predate them (they still contain `eq:Hel`, `eq:Hph` and a single "Discussion and conclusions" section).

Decisions confirmed by Juan:

- Hamiltonian in a compact two-line form that keeps ω_i; the labels `eq:Hel`, `eq:Hph`, `eq:Hint` no longer exist. App. A uses $\sum_i\omega_i\hat a_i^\dagger\hat a_i$ and a matrix $\tilde H_{\mathrm{el}}$.
- Discussion and conclusions split into Sec. VI "Experimental implementation" (`sec:implementation`) and Sec. VII "Conclusions"; roadmap sentence updated. Future extension in the conclusions: a longer Kitaev chain with one cavity per site, where it remains open how the parity selection of collective modes generalizes.
- `eq:varstate` is the general form of the sector state (exact or variational); the $c_s$ are called amplitudes.
- $\mathcal N_\pm$ is kept in `eq:exactcat`; before `eq:varcat` the text states that within the ansatz $|\varphi_\uparrow\rangle\pm|\varphi_\downarrow\rangle\propto|r,\beta\rangle\pm|r,-\beta\rangle$, and `eq:varcat` gives $\mathcal N_\pm=[2(1\pm\mathcal F)]^{-1/2}$.
- Two-mode coherent states keep the notation $|\beta_1,\beta_2\rangle$. Juan's notation is never changed in the text.

Main changes proposed (check against the working copy):

- Sec. II B: $\hat s_\pm^\alpha$ defined; $\hat{\mathcal D}_o=\hat{\mathcal D}_1^\dagger\hat{\mathcal D}_2$ and $\hat{\mathcal D}_e=\hat{\mathcal D}_1^\dagger\hat{\mathcal D}_2^\dagger$ linked to $\hat{\mathcal D}_\alpha$; equal cavity frequencies justified by the exactness of the reduction.
- Sec. III: $|r,\eta\rangle\equiv\hat D_{b_\alpha}(\eta)\hat S_{b_\alpha}(r)|0_{b_\alpha}\rangle$ with mode-labelled $\hat D_d$, $\hat S_d$ (as App. D assumes); 𝓕 named the generalized Franck–Condon overlap; the 2×2 pseudospin matrix $\mathsf H_\alpha$ referred to App. B.
- App. E: the complex phase-space variable is called z (α is the sector label).
- `eq:Xcorr` written with ∓ and "upper (lower) sign for α = o (e)", as in App. D; the observable is called a "correlation", not a "correlator".
- Fig. 2 and Fig. 3(b) captions state that the maps are variational.
- Abstract: a ~200-word version proposed (Juan's version ≈ 234 words).
- Introduction: relative and centre-of-mass modes qualified ("for equal couplings"); optional sentence on the limitation (order-unity couplings needed for well-separated cats).
- Conclusions: "closed-form energy functional accurate in the weak- and strong-coupling regimes" replaces "compact analytical description" (§13.3, item 9).

### 13.6 Full review and language pass, 2026-12-20 (third session)

Juan's pasted working copy was reviewed in full; he applied the changes in the working copy.

- **Physics, figures, references: no errors found.** All derivations were redone by hand (Lang–Firsov transformation, App. A blocks, Rabi parity and the block equivalence on $\tilde\varepsilon_1\tilde\varepsilon_2=0$, the App. B functional with $\mathcal F$, $\mathcal O_\alpha$, $m_s$, $\mathcal G$ and its resonance limits, the App. D transformations and $\langle\hat X_1\hat X_2\rangle$, the cat normalization, the two-mode cats, the App. E pure-loss bound). The six figures match their captions, the 53 cited keys exist in the local `PaperReferences.bib`, and the optimizer bounds quoted in App. C match `_bounds` in `variational_P_AP.py`. Not compiled by Claude (no RevTeX in its environment).
- **Labels:** every numbered equation line now has a `\label` (23 new): `eq:Fano`; App. A `eq:Hel_matrix`, `eq:Ho_bare`, `eq:He_bare`, `eq:HLF_el_matrix`, `eq:Do_collective`, `eq:De_collective`; App. B `eq:pseudospin_matrix`, `eq:energy_general`, `eq:diag_photon_number`, `eq:m_up`, `eq:m_dn`, `eq:overlap_O`, `eq:G_up`, `eq:G_dn`, `eq:FG_resonance`, `eq:energy_resonance`; App. C `eq:displacement_elements`; App. D `eq:X1X2_operator`, `eq:Xcorr_app`, `eq:Db_factorized`; App. E `eq:wigner_single`, `eq:wigner_twomode`. The retired `eq:Hel` was not reused.
- **Corrections applied:** acknowledgment ("Banco de la Rep\'ublica", "Universidad de los Andes"); "have been analyzed" (Sec. V C); "The joint Wigner function does not, however, reveal …" (an ambiguous "It"); dangling modifiers in App. A ("… we obtain the block Hamiltonian … from these identities") and App. D ("With …"); "increase(s) with increasing $\Lambda$ / $J_\alpha$" (App. C); serial commas (Sec. III, Apps. D and E); "(see also Appendix C)" in Sec. V A, so Fig. 6 is no longer cited before Fig. 5; Fig. 2 caption "$(g_1/t,g_2/t)$ plane"; `Schr\"odinger` instead of a Unicode ö; abstract "local Wigner negativity"; abstract and Introduction "recentered nonlocal quadrature correlation" (the sign witness holds for the recentered correlation, §3.7).
- **Conventions adopted:** "quantum Rabi model" without a hyphen; APS closed prefixes ("antisqueezed", "anticorrelated"); "Kitaev dimer" (= two-site Kitaev chain, linked in Sec. II A: "The system in Fig. 1, a Kitaev dimer with one cavity per site, …") names the model, while "minimal Kitaev chain/devices" is reserved for the experimental platform and the cited works (Sec. V B now reads "a Kitaev dimer with local cavities"); square brackets only around figure and section cross-references, parentheses for appendix pointers; figures cited in numerical order.
- **Optional items:** "inter-cavity" → "intercavity" (9×), linking "Kitaev dimer" in the abstract, and "$(g_1/t,g_2/t)$" in the Sec. IV A text. Juan reported that all suggestions were applied; whether that includes these three, and the final text after the last two fixes, were not checked.

---

## 14. Conferences, talks and communications

### 14.1 Quantum Nanophotonics 2027 (Benasque, 28 Mar – 2 Apr 2027)

**Rules:**

- Abstract deadline **8 Jan 2027**; decisions 15 Jan.
- **Registration is required before submitting the abstract**: the form closes 28 Feb; student fee 270 EUR before 14 Feb.
- Submission is a one-page PDF; the form allows choosing talk and/or poster.

**Decisions:**

- Aim for a talk, also ticking poster as a fallback.
- Keep the wording "entangled coherent states".
- Presenter: Juan J. Mayorga-Bonilla, jmayorgab@unal.edu.co. Affiliation line as in the paper.
- Co-authors by full name: Ferney J. Rodríguez, Luis Quiroga, Carlos Tejedor.
- Figure: Fig. 1 at half-column width.
- Acknowledgment identical to the LAOP 2026 abstract: Banco de la República Project 5228; Universidad de los Andes INV-2025-213-3449.
- Do not cite the paper itself and do not write "in preparation". Content and notation must be renewed with respect to the LAOP 2026 abstract.

**Template:** US Letter, 0.8 in margins, Arial 10 pt, justified, title centred bold in capitals, authors centred, no sections, one page, figure + italic caption, references at the bottom.

**Title:** *PARITY-SELECTED CAVITY MODES AND ENTANGLED COHERENT STATES FROM A STRONGLY COUPLED MINIMAL KITAEV CHAIN*

**Structure:**

1. P1 — minimal Kitaev chains, poor man's Majoranas, parity qubits, single-shot readout, coherent control in coupled chains, single-mode cavity embedding, the claim.
2. P2 — Lang–Firsov → two displaced Rabi models with $b_{o,e}$.
3. P3 — three consequences: degeneracy at t = Δ on ε̃1ε̃2 = 0; the ⟨X1X2⟩ witness; squeezed cat / entangled coherent state with lobes at ±θ.
4. P4 — pure-loss channel (transmissivity > 1/2 needed for negativity), Λ², global ground state for t > Δ (Δ > t), "only static couplings and a fast projective measurement", and the ansatz sentence.
5. P5 — parity-to-light transducer; how close platforms come to the couplings; access to virtual photons.

9 references: Leijnse, Dvir, van Loo, Zatelli 2026 (Nature 660, 65), Gómez-León, Quiroga, Frisk Kockum, Wang, Scarlino. Fernandez Becerra and Yoshihara were dropped for space.

**Files:**

- `QuantumNanophotonics2027/QN2027_abstract_MayorgaBonilla.docx` (v1, 2026-12-18) and `QN2027_abstract_MayorgaBonilla.pdf` (rebuilt from the LaTeX version on 2026-12-20: one US Letter page, Arial embedded).
- **v2** (`QN2027_abstract_MayorgaBonilla_v2.docx`) was delivered separately and is not in this folder now.
- `QN2027_abstract_LaTeX/abstract_QN2027.tex` + `Figures/fig1_systemsketch.pdf`: one page, no overfull boxes.
- `AbstractTemplate.doc` (official template); `~$…` files are Word lock files.

**Last sentence of P4**, identical in the `.tex`, the `.docx` and the PDF since 2026-12-20 ("analytically" removed): *"A polaron–antipolaron ansatz describes the weak- and strong-coupling regimes, with deviations from exact diagonalization confined to intermediate coupling."* The rest of the `.docx` has not been compared with the `.tex`.

### 14.2 Other events and communications

- **LAOP 2026:** oral talk (slides in English) based on a preliminary version of the paper.
- **Seminar talk** titled like the paper (Spanish version prepared).
- **Email to the advisor** (Spanish) listing the four variational-ansatz papers with two-line descriptions:
  - Bera et al., *Stabilizing spin coherence…*
  - Bera et al., *Generalized multipolaron expansion…*
  - Ying et al., *Ground-state phase diagram of the quantum Rabi model*
  - Leroux, Govia & Clerk, *Simple variational ground state…*
- **Neutral-atom emulation idea:** emulate the dimer with on-site cavities on a neutral-atom platform, by parity sector if the full dimer is too hard, targeting the joint two-cavity state to measure inter-cavity entanglement and Wigner negativity in the future.

---

## 15. Open questions and ideas

### 15.1 Superradiant-like transition (exploratory discussion 2026-12-19; not pursued, not verified numerically)

At $\tilde\varepsilon_i=0$ each block is an unbiased Rabi model. In code convention: $\Omega=2J$, coupling $G=\omega_0\Lambda/2$.

- **Critical point.** Mean field, exact in the limit $J/\omega_0\to\infty$: $E(\alpha)=\omega_0\alpha^2-\sqrt{J^2+\omega_0^2\Lambda^2\alpha^2}$ gives $g^2\equiv\omega_0\Lambda^2/(2J)$, $g_c=1$.
- **Ordered phase.** For $g>1$: $\alpha^2=\frac{J}{2\omega_0}(g^2-g^{-2})$, $|\langle s_z\rangle|=\sqrt{1-g^{-4}}$, $E=-\frac J2(g^2+g^{-2})$; for $g<1$, $E=-J$.
- **Limit to take.** Lowering $\omega_0$ at fixed bare coupling $G$ crosses the transition at $\omega_0=2G^2/J$; lowering it at fixed dimensionless $\Lambda$ decouples instead.
- **What breaks.** The broken $\mathbb Z_2$ is $\hat{\mathcal S}_\alpha$, not fermion parity. In the odd sector $s_z=n_1-n_2$: cavity-induced charge localization. Two transitions, $\Lambda_c^2=2t/\omega_0$ and $2\Delta/\omega_0$; the inter-block gap in the ordered phase scales as $(t^2-\Delta^2)/(\omega_0\Lambda^2)$ (mean field).
- **Entanglement.**
  - The order parameter is a product of local coherent states, so it carries no entanglement.
  - Gaussian fluctuations give critical entanglement: a squeezed $b$ plus vacuum $B$ through a θ beam splitter, $E_N=r$ at θ = π/4 with $r_{\rm np}=-\tfrac14\ln(1-g^2)$, $r_{\rm sp}=-\tfrac14\ln(1-g^{-4})$. This diverges logarithmically at $g_c$ and has zero Wigner negativity.
  - Non-Gaussian entanglement is GHZ-like with the fermion; entangled coherent states appear only after the $\hat s_x$ measurement, with $p_\pm\to1/2$.
- **Photons.** Still virtual in the ground state; the ordered phase adds a static coherent field (zero frequency).
- **Caveats:** a bias turns the transition into a crossover; no-go theorems for photon condensation (A²/gauge) need checking; requires $J\gg\omega_0\gg k_BT$.

### 15.2 Exact Bargmann/Laplace representation (`rabi.tex`)

Ground state as a superposition of coherent states on the segment between the polaron centres, with exact edge exponents. Open: solving the connection problem efficiently and using it to improve the ansatz.

### 15.3 Experimental protocol details

Cavity loss, measurement back-action and a concrete joint-quadrature protocol are acknowledged in the paper as needed for a realistic implementation (`gato.tex` has a draft protocol).

---

## 16. Pending tasks

As of the end of the third 2026-12-20 session:

1. Quantum Nanophotonics 2027: register, then submit the abstract PDF by 8 Jan 2027 (Juan; §14.1).
2. Compile the working copy once on Overleaf and check for undefined-reference or duplicate-label warnings after the language pass (§13.6).
3. `Claude outputs/manuscript_with_labels.txt` (labeled manuscript delivered 2026-12-20, ignored by git): superseded by the working copy; delete it when no longer needed (ask first).

Not pursued (decision 2026-12-20): syncing the local manuscript copies and the local `fig6_appendixC.pdf` copies with the working copy (§13.1).

Optional clean-up candidates remain in §17; the δω study (§11) is kept for a possible referee question.

---

## 17. Known issues, quirks and clean-up candidates

**Naming quirks**

- `variational_P_AP/Figures/anstaz/` is a typo for "ansatz", but scripts depend on the name. Don't rename without updating `variational_P_AP.py`, `plot_variational_P_AP.py` and `plot_fig_appendixC.py`.
- `writting_report2.md`: typo in the file name.
- `variational_params_*_nl1_20_nl2_20/cv_*`: all file names say `_0.5_`, even in `cv_1.0` and `cv_1.5`. The header line holds the true cv.
- `variational_params_omega01.0_eps11.00_eps20.56_*`: "eps20.56" means ε2 = 0.5625 = 0.75² (not 1.25² as in Fig. 2).
- Legacy photon-weight files use `n` for the cavity-2 photon number (`phonon_weight_*_m0_n1`) and "phonon" for photons (from the Holstein origin of the project).
- In code and data, `delta1`/`delta2`/`d1`/`d2`/`dW4` are negativity volumes ($\mathcal V$ in the paper).

**Superseded data**

- `Figures/paper_fig4/data/` files with `x401`, `x441`, `n401`, `n441`, `n45` are older resolutions. Current: `x451_p201`, cuts `n451`/`n201` (variational) and `n41`/`n25` (exact).
- `Figures/paper_fig2/data/Eodd_2d_eps…` (without `Q1`) is the older full-plane version.

**Clean-up candidates** (Juan decides; ask before deleting)

- Deleted 2026-12-20: Word lock files `QuantumNanophotonics2027/~$*`, `anisotropic_kitaev_holstein_backup.ipynb`, `variational_P_AP/Figures/cat/_old_flat/`, `variational_P_AP/_tmp_test/`, `spectraldensity/`, `spectraldensity copy/`, and a stale copy of the QN abstract in `QuantumNanophotonics2027/<paper>/abstract_QN2027.tex`.
- `Resultados_variational_*` and root legacy scripts: superseded but keep for history unless space matters.
- Large legacy data: `output_appendix_*` (~750 MiB), `output_dir_*_nx500_ny500` (~150 MiB each), `output_dir_*_nl600_nD600`.

**Other**

- `checks_summary.txt` reports 46.9 min because it predates the BLAS fix.
- The docstring of `fig2_paritydiagrams.py` says 200×200 grids, but the script uses `n_grid = 300`; the paper data are `_n300_PAPS` (§8.2 corrected 2026-12-20).
- `_Mof_Lam` caps the Fock cutoff at 170, `min(170, max(50, ⌈4Λ²⌉+25))`, while App. C states $M=\max(50,\lceil4\Lambda^2\rceil+25)$. The cap is inactive for Λ/√2 ≤ 4.26, which covers the paper figures (Fig. 6 up to 4, Fig. 4(c) up to 3.5; Figs. 2–3 have Λ ≤ 2√2).
- `test_colors_wigner_cats.py` and `plot_fig3_fano_X1X2.py test` write to `color_tests/` folders that currently do not exist (they were removed or never kept).

---

## 18. Glossary

| Term | Meaning |
|---|---|
| Poor man's Majoranas | Zero-energy Majorana-like modes of a two-site Kitaev chain at its sweet spot (t = Δ, ε = 0) |
| Lang–Firsov (LF) frame | Polaron frame after $\hat U=e^{\sum\lambda_i\hat n_i(a_i^\dagger-a_i)}$ |
| Dressed sweet spot | $\tilde\varepsilon_1=\tilde\varepsilon_2=0$, $t=\Delta$ |
| Collective modes $b_\alpha$, $B_\alpha$ | Coupled / decoupled combinations of $a_1,a_2$ selected by the parity sector |
| cv | $J_\alpha/\omega_0$ ($t/\omega_0=\Delta/\omega_0$ in sweeps) |
| (P+AP)S, PAPS | Polaron + antipolaron squeezed ansatz |
| PAPST, D·S·T | Variants with trisqueezing (dropped) |
| D·S | Original displaced–squeezed ansatz (legacy) |
| Cat_± | Cat states after projecting the pseudospin on $s_x$ eigenstates; `sign=±1` |
| $p_\pm$ | Probabilities of the two measurement outcomes |
| β̃, θ̃ | Effective cat amplitude and branch angle derived from the overlap (figures `theta_tilde_*`, panel (b) of the 2×2 cat figures) |
| $\mathcal V_W$, $\mathcal V_i$ | Wigner negativity volume (collective or total) and marginal negativity of cavity $i$ |
| S, E_N | Entanglement entropy $S(\rho_1)$ and logarithmic negativity (log2) |
| Recentred frame | Lab frame displaced so each branch is centred ($\gamma_s=\mp\Lambda/2$); $B_\alpha$ in vacuum |
| δω | Half detuning $(\omega_1-\omega_2)/2$ |
| S′ | Exact symmetry $s_x(-1)^{m_1+m_2}$ of the odd sector at the sweet spot (δω study) |
| keldysh | The 128-core cluster used for production runs |

---

## 19. Notes for future Claude sessions

**Before starting**

- Read §4 and this section, then the relevant part of §7–§13. Check `git status` (read-only commands). Through the device bridge (Linux) use `git --no-optional-locks -c core.autocrlf=true status`: `--no-optional-locks` keeps git from writing lock files into `.git/`, and without `core.autocrlf=true` the Linux git sees the Windows line endings (CRLF) of the working files as changes and reports many unchanged tracked files as modified (≈80 on 2026-12-20). Juan's git on Windows is not affected.
- The production code is `variational_P_AP/`. Don't edit legacy root scripts unless asked.

**Editing rules**

- Edit with minimal diffs in Juan's files and verify with `git diff` (ignore CR). Never commit or push.
- Keep variable names and notation exactly (m_i photons, n_i fermions; 𝒱 for negativity volumes in figures).
- Figures: "Variational" / "Exact" capitalised; tick labels with at most one decimal and a ×10^e multiplier; save PNG + SVG + PDF for paper figures.

**keldysh**

- Give commands; never suggest broad kills.
- Watch for the NumPy < 2.3 BLAS pitfall with non-contiguous arrays.
- Estimate runtimes from measured timing lines, not guesses.

**PC**

- PowerShell commands with real paths.
- Plotting with LaTeX can be disabled in `plot_delta_omega.py` via `PLOT_NO_TEX=1`.

**Conversations**

- In physics discussions, discuss and derive in rendered LaTeX. Don't produce code or files unless asked.
- In reviews, report only real errors and points that strengthen the results.
- Manuscript reviews: check each section against the skill's writing rules (§12) and give the corrected section. Never change Juan's notation; point out the problem and let him decide.
- Juan's working copy (Overleaf) is the definitive manuscript; the local copies are not synced (decision 2026-12-20) and lag behind it, so don't propose syncing them. Before citing labels or quoting text, use the text he pastes or ask.
- Check new manuscript text against the language conventions of §13.6.
- Read the whole appendix and its figure before saying something is missing (2026-12-20: the off-resonance benchmark is the inset of Fig. 6(a)).

**Keeping this file current**

- When a task ends, update §16 and the section concerned (one or two lines).
- Regenerate `FILE_INVENTORY.md` if many files changed.
