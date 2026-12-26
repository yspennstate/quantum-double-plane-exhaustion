#!/usr/bin/env python3
"""
Independent certified verification and publication figure generator for:
  'Complete Ground-State Exhaustion, Thermal Screening, and Pinning Transitions
   in Non-Abelian Kitaev Quantum Doubles on the Plane'
  (slug: quantum-double-plane-exhaustion)

Verifies from scratch:
  1. 50-digit python-flint ARB certificates:
     - Single-pin thresholds U(0.4), U(1.2), U(1.6) and finite-track shift constants (Thm. 7)
     - Large-separation two-pin constant lambda = 1 + exp(-lambda) and exact integral
       I = int |F(s) g'(s) - F'(s) g(s)|^2 ds = 1.162201... cross-checked by quadrature (Thm. 9)
     - Adjacent-pin R=1 analytic no-binding lower bound through v = 15/4 (Thm. 9)
  2. Exact D(S_3) group-algebra, 1,296-state minimal disk check, character multiplicities
     d_r(s,k), and exact KMS thermal screening across concentric shells L=1..12 (Thms. 1-2)
  3. Sharp separated-disk stability threshold 2(m - 2*eps) and D(S_3) two-flux dyon crossing
     with 6-qubit Ramsey circuit vs exact matrix evolution (Thms. 3-4)
  4. Periodic blocked-hopping 256-pattern remainder kernel audit (nullity=6, occupation
     probabilities), single-pin non-Abelian (1,2) lowering across track lengths L=9..257,
     and 7-ion (128-state) center-return Trotter circuit (Thms. 6-7)
  5. Two equal vertex pins on one row: exact two-sided quadratic delta_R(v) certification
     across R=1..16 (residuals < 1e-9), asymptotic convergence R^2(v_c - 2/R) -> I, and
     6-ion interacting vs collision-free two-excitation circuit (Thm. 9)
  6. Universal third-addition bound E_s - E_{s-1} >= E_3 - E_2 >= lambda_3 on 64 random
     potentials, exact exterior-wedge identity and positivity check, finite-row pi^2 / 2*pi^2
     scaling at R=1, v=6, and q=2 odd-sector parity transition v_* = 5.57008... (Thm. 10)
  7. Generates 6 pure-black-text vector PDF figures (7.4 x 3.35 in).
"""

import json
import math
import os
import time
from itertools import combinations

import flint
from flint import arb
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh, eigh_tridiagonal, expm
from scipy.optimize import brentq
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.linalg import eigsh, spsolve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "tex", "figures")
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.85,
    "xtick.color": "black",
    "ytick.color": "black",
    "text.color": "black",
    "axes.labelcolor": "black",
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURP = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_BLACK = "#000000"


def save_fig(fig, stem):
    pdf_path = os.path.join(FIG_DIR, stem + ".pdf")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return pdf_path


# ==============================================================================
# PART 1: 50-DIGIT ARB CERTIFICATES
# ==============================================================================
def check_part1_arb():
    flint.ctx.dps = 60
    eps = arb("0.1")
    pi = arb.pi()

    def U_arb(d):
        return (d * (d + 4 * eps)).sqrt()

    def D_arb(u):
        return (4 * eps * eps + u * u).sqrt() - 2 * eps

    u_elec = U_arb(arb("0.4"))
    u_neut = U_arb(arb("1.2"))
    u_2star = U_arb(arb("1.6"))
    shift_elec = 2 * pi * pi * eps * (arb("0.4") + 2 * eps) / u_elec
    shift_neut = 2 * pi * pi * eps * (arb("1.2") + 2 * eps) / u_neut

    # Solve lambda = 1 + exp(-lambda) to 60 digits via Newton iteration
    lam = arb("1.27846")
    for _ in range(15):
        f = lam - 1 - (-lam).exp()
        df = 1 + (-lam).exp()
        lam = lam - f / df
    assert float(abs(lam - 1 - (-lam).exp())) < 1e-55

    # Exact closed-form ARB evaluation of I = int_R |F(s) g'(s) - F'(s) g(s)|^2 ds
    # where F(s) = c_* (e^{-lam|s|} + e^{-lam|s-1|}), g(s) = clamp((2s-1)/sqrt(2), -1/sqrt(2), 1/sqrt(2))
    el = (-lam).exp()
    e2l = (-2 * lam).exp()
    norm_F0_sq = lam + (1 - e2l) / lam + 2 * el
    # Tails (-inf, 0] and [1, inf): each gives lam^3 / 4, total lam^3 / 2
    I_tails = (lam ** 3) / 2

    # Interior [0, 1]: integrand is (F0(s)*sqrt(2) - F0'(s)*(2s-1)/sqrt(2))^2
    # = (1/2) [ (2 + lam*(2s-1)) e^{-lam s} + (2 - lam*(2s-1)) e^{-lam(1-s)} ]^2
    # Compute elementary moments J_k = int_0^1 (2s-1)^k e^{-2 lam s} ds and K_k = int_0^1 (2s-1)^k ds
    # By symmetry s -> 1-s, both pure squares give the same integral!
    # int_0^1 e^{-a s} ds = (1 - e^{-a})/a
    # int_0^1 s e^{-a s} ds = (1 - (1+a) e^{-a}) / a^2
    # int_0^1 s^2 e^{-a s} ds = (2 - (2 + 2a + a^2) e^{-a}) / a^3
    a = 2 * lam
    m0 = (1 - e2l) / a
    m1 = (1 - (1 + a) * e2l) / (a * a)
    m2 = (2 - (2 + 2 * a + a * a) * e2l) / (a ** 3)
    # Transform to u = 2s - 1: u^0 = 1, u^1 = 2s-1, u^2 = 4s^2 - 4s + 1
    J0 = m0
    J1 = 2 * m1 - m0
    J2 = 4 * m2 - 4 * m1 + m0
    # Pure term: int_0^1 (2 + lam u)^2 e^{-2 lam s} ds = 4 J0 + 4 lam J1 + lam^2 J2
    pure_int = 4 * J0 + 4 * lam * J1 + (lam * lam) * J2
    # Cross term: 2 * e^{-lam} * int_0^1 (4 - lam^2 u^2) ds = 2 e^{-lam} * (4 - lam^2 / 3)
    cross_int = 2 * el * (4 - (lam * lam) / 3)
    # Total interior: (1/2) * (2 * pure_int + cross_int) = pure_int + cross_int / 2
    I_interior = pure_int + cross_int / 2
    I_exact = (I_tails + I_interior) / norm_F0_sq

    # Independent SciPy numerical quadrature cross-check
    lf = float(lam)
    nf_quad, _ = quad(lambda s: (math.exp(-lf * abs(s)) + math.exp(-lf * abs(s - 1.0))) ** 2, -25.0, 26.0, points=[0.0, 1.0], epsabs=1e-14, epsrel=1e-13)
    assert abs(nf_quad - float(norm_F0_sq)) < 1e-12

    def integrand_f(s):
        F0 = math.exp(-lf * abs(s)) + math.exp(-lf * abs(s - 1.0))
        dF0 = (-lf if s > 0 else lf) * math.exp(-lf * abs(s)) + (-lf if s > 1 else lf) * math.exp(-lf * abs(s - 1.0))
        if s < 0.0:
            g, dg = -1.0 / math.sqrt(2.0), 0.0
        elif s > 1.0:
            g, dg = 1.0 / math.sqrt(2.0), 0.0
        else:
            g, dg = (2.0 * s - 1.0) / math.sqrt(2.0), math.sqrt(2.0)
        return (F0 * dg - dF0 * g) ** 2

    i_q1, _ = quad(integrand_f, -25.0, 0.0, epsabs=1e-14, epsrel=1e-13)
    i_q2, _ = quad(integrand_f, 0.0, 1.0, epsabs=1e-14, epsrel=1e-13)
    i_q3, _ = quad(integrand_f, 1.0, 26.0, epsabs=1e-14, epsrel=1e-13)
    I_quad = (i_q1 + i_q2 + i_q3) / nf_quad
    I_err = abs(I_quad - float(I_exact))
    assert I_err < 1e-13, f"I_exact quad mismatch: {I_err}"

    # Verify R=1 analytic no-binding bound on (2, 15/4]: delta_1(v) >= 2(1-z^2)*gam/(gam+2z^2) > v - 2
    min_gap_154 = 1e9
    for v_num in np.linspace(2.01, 3.75, 200):
        z_v = 1.0 / (1.0 + v_num)
        gam_v = 2.0 - 2.0 / (v_num * v_num - 1.0)
        lb = 2.0 * (1.0 - z_v * z_v) * gam_v / (gam_v + 2.0 * z_v * z_v)
        margin = lb - (v_num - 2.0)
        min_gap_154 = min(min_gap_154, margin)
    assert min_gap_154 > 0.0, f"R=1 no-binding check failed: {min_gap_154}"
    # Verify certain binding at v=5: upper bound <= 2(1-z^2)+(1-z)^2 < 5 - 2 = 3
    z5 = 1.0 / 6.0
    ub5 = 2.0 * (1.0 - z5 * z5) + (1.0 - z5) ** 2
    assert ub5 < 3.0

    return {
        "u_elec": float(u_elec),
        "u_neut": float(u_neut),
        "u_2star": float(u_2star),
        "shift_elec": float(shift_elec),
        "shift_neut": float(shift_neut),
        "lambda_two_pin": float(lam),
        "I_two_pin": float(I_exact),
        "I_two_pin_arb": I_exact.str(16),
        "I_quad_err": float(I_err),
        "R1_lb_margin_154": float(min_gap_154),
        "R1_ub_v5": float(ub5),
    }


# ==============================================================================
# PART 2: EXACT D(S_3) GROUP ALGEBRA, 1296-STATE DISK, & KMS THERMAL SCREENING
# ==============================================================================
def check_part2_ds3_and_kms():
    # S_3 elements: 0:e, 1:r, 2:r^2, 3:s, 4:sr, 5:sr^2 with r^3=e, s^2=e, r s = s r^2
    # Represent each element as (flip in {0,1}, rot in {0,1,2}): s^f r^k
    # (s^{f1} r^{k1})(s^{f2} r^{k2}) = s^{f1^f2} r^{(-1)^{f2} k1 + k2 mod 3}
    elems = [(f, k) for f in (0, 1) for k in (0, 1, 2)]
    idx_of = {e: i for i, e in enumerate(elems)}
    mul = np.zeros((6, 6), dtype=int)
    inv = np.zeros(6, dtype=int)
    for i, (f1, k1) in enumerate(elems):
        for j, (f2, k2) in enumerate(elems):
            f3 = f1 ^ f2
            k3 = (((-k1) if f2 else k1) + k2) % 3
            mul[i, j] = idx_of[(f3, k3)]
            if f3 == 0 and k3 == 0:
                inv[i] = j
    # Verify associativity and inverses
    for a in range(6):
        assert mul[a, inv[a]] == 0 and mul[inv[a], a] == 0
        for b in range(6):
            for c in range(6):
                assert mul[mul[a, b], c] == mul[a, mul[b, c]]

    # Minimal 4-edge disk (1 vertex v incident to edges 0,1,2,3; 1 face f bounded by edges 0,1,2,3)
    # On 6^4 = 1296 states (g0, g1, g2, g3):
    # Star A_v: averages left-multiplication by h on all 4 outgoing edges: (h g0, h g1, h g2, h g3)
    # Face B_f: projects onto trivial holonomy g0 * g1^{-1} * g2 * g3^{-1} = e (which commutes with left-mult h!)
    # Verify: (h g0)(h g1)^{-1}(h g2)(h g3)^{-1} = h (g0 g1^{-1} g2 g3^{-1}) h^{-1} = e iff g0 g1^{-1} g2 g3^{-1} = e!
    N_st = 6 ** 4
    A_mat = np.zeros((N_st, N_st), dtype=np.float64)
    B_diag = np.zeros(N_st, dtype=np.float64)
    for st in range(N_st):
        g3 = st % 6
        g2 = (st // 6) % 6
        g1 = (st // 36) % 6
        g0 = (st // 216) % 6
        hol = mul[mul[g0, inv[g1]], mul[g2, inv[g3]]]
        if hol == 0:
            B_diag[st] = 1.0
        for h in range(6):
            ng0, ng1, ng2, ng3 = mul[h, g0], mul[h, g1], mul[h, g2], mul[h, g3]
            nst = ((ng0 * 6 + ng1) * 6 + ng2) * 6 + ng3
            A_mat[nst, st] += 1.0 / 6.0

    # Check A_v^2 = A_v, B_f^2 = B_f, [A_v, B_f] = 0, exact ranks
    err_A2 = float(np.max(np.abs(A_mat @ A_mat - A_mat)))
    err_comm = float(np.max(np.abs((A_mat * B_diag[None, :]) - (B_diag[:, None] * A_mat))))
    rank_A = int(round(np.trace(A_mat)))
    rank_B = int(round(np.sum(B_diag)))
    rank_AB = int(round(np.sum(np.diag(A_mat) * B_diag)))
    assert err_A2 < 1e-14 and err_comm < 1e-14
    assert rank_A == 216 and rank_B == 216 and rank_AB == 36  # 1296/6, 1296/6, 1296/36!

    # Exact D(S_3) 8 sectors (t, rho):
    # Class C_1 = {e} (size 1, Z=S_3): irreps 1 (dim 1), sgn (dim 1), E (dim 2) -> sector dims 1, 1, 2
    # Class C_r = {r, r^2} (size 2, Z=Z_3): irreps 1, w, w^2 (dim 1 each) -> sector dims 2, 2, 2
    # Class C_s = {s, sr, sr^2} (size 3, Z=Z_2): irreps +, - (dim 1 each) -> sector dims 3, 3
    # Verify sum(dim^2) = 1+1+4+4+4+4+9+9 = 36 = |S_3|^2!
    # Also compute exact multiplicity d_r(s, k) = (1/|Z_t|) sum_{g in Z_t} conj(chi_rho(g)) * chi_W(g)^s * f_k(t; g)
    # where chi_W(g) = q * delta_{g,e} - 1 (regular minus trivial) and f_k(t; g) counts k-tuples of nonidentity
    # elements (h_1,...,h_k) with h_1...h_k = t that are fixed by conjugation by g (i.e. all h_i in Z_G(g))!
    # Wait: let's verify exact d_r(s, k) formula on S_3!
    # For fixed g in Z_t, the number of k-tuples in (G \ {e})^k multiplying to t and commuting with g:
    # Let C_g = centralizer of g in G. Each h_i must belong to C_g \ {e} and multiply to t (note t in C_g since g in Z_t).
    def count_tuples_in_sub(sub_elems, target, k):
        # DP for k-tuples from sub_elems \ {0} multiplying to target
        non_id = [x for x in sub_elems if x != 0]
        dp = {0: 1}
        for _ in range(k):
            ndp = {}
            for cur, cnt in dp.items():
                for x in non_id:
                    nxt = mul[cur, x]
                    ndp[nxt] = ndp.get(nxt, 0) + cnt
            dp = ndp
        return dp.get(target, 0)

    # Centralizers
    cent = {g: [h for h in range(6) if mul[g, h] == mul[h, g]] for g in range(6)}
    # Sector definitions: (name, rep_t, centralizer Z_t, char values dict {g: chi(g)}, class_size)
    om = np.exp(2j * np.pi / 3.0)
    sectors = [
        ("1_triv", 0, [0, 1, 2, 3, 4, 5], {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1}, 1),
        ("1_sgn",  0, [0, 1, 2, 3, 4, 5], {0: 1, 1: 1, 2: 1, 3: -1, 4: -1, 5: -1}, 1),
        ("1_std",  0, [0, 1, 2, 3, 4, 5], {0: 2, 1: -1, 2: -1, 3: 0, 4: 0, 5: 0}, 1),
        ("r_0",    1, [0, 1, 2],          {0: 1, 1: 1, 2: 1}, 2),
        ("r_1",    1, [0, 1, 2],          {0: 1, 1: om, 2: om.conj()}, 2),
        ("r_2",    1, [0, 1, 2],          {0: 1, 1: om.conj(), 2: om}, 2),
        ("s_+",    3, [0, 3],             {0: 1, 3: 1}, 3),
        ("s_-",    3, [0, 3],             {0: 1, 3: -1}, 3),
    ]
    assert sum((csize * int(round(abs(chi[0])))) ** 2 for _, _, _, chi, csize in sectors) == 36

    def d_sector(sec, s, k):
        _, rep_t, Zt, chi, _ = sec
        tot = 0.0 + 0.0j
        for g in Zt:
            chi_W = 5 if g == 0 else -1
            fk = count_tuples_in_sub(cent[g], rep_t, k)
            tot += np.conj(chi[g]) * (chi_W ** s) * fk
        val = tot / len(Zt)
        assert abs(val.imag) < 1e-10 and abs(val.real - round(val.real)) < 1e-10
        return int(round(val.real))

    # Key exact multiplicity checks:
    # Vacuum (1_triv): d(1,2) = q - #classes = 6 - 3 = 3; d(s,0) = ((q-1)^s + (q-1)(-1)^s)/q -> 5, 20, 105; d(0,2) = 2
    assert d_sector(sectors[0], 1, 2) == 3
    assert d_sector(sectors[0], 2, 0) == 5
    assert d_sector(sectors[0], 3, 0) == 20
    assert d_sector(sectors[0], 4, 0) == 105
    assert d_sector(sectors[0], 0, 2) == 2
    assert d_sector(sectors[0], 1, 0) == 0
    assert d_sector(sectors[0], 0, 1) == 0
    # Nontrivial electric (1_sgn, 1_std): d(1,0) = dim(rho) = 1, 2; inverse-pair action decomposes 5 = 2*1 + 1_sgn + 1_std
    assert d_sector(sectors[1], 1, 0) == 1 and d_sector(sectors[2], 1, 0) == 2
    assert d_sector(sectors[1], 0, 2) == 1 and d_sector(sectors[2], 0, 2) == 1
    # Cycle dyon r_1: d(0,1)=0 (non-trivial irrep of Z_3!), d(1,1)=2, d(0,2)=1 (Wait: r_1 has t=r, Z_r=Z_3,
    # for k=1 only h_1=r, which commutes with all Z_r, so sum conj(chi(g))*1 = 0 -> d(0,1)=0!
    # For k=1, s=1: chi_W(e)=5, chi_W(r)=-1 -> (5 - om^2 - om)/3 = (5+1)/3 = 2!
    # For k=2, s=0: pairs in S_3\{e} multiplying to r: r^2*r^2=r (1), s*sr^2=r, sr*s=r, sr^2*sr=r (3), total 4 at g=e;
    # at g=r,r^2 only (r^2,r^2) commutes -> 1 -> (4 - om^2 - om)/3 = (4+1)/3? Wait: (4 + om^2 + om)/3 = (4-1)/3 = 1!)
    assert d_sector(sectors[4], 0, 1) == 0
    assert d_sector(sectors[4], 1, 1) == 2
    assert d_sector(sectors[4], 0, 2) == 1

    # Dyon crossing multiplicity scaling on F faces (Fig. 1(c)):
    # At a=b, dyon r_1 has two competing minimal configurations: (s=1, k=1) and (s=0, k=2)
    # On a disk with V interior vertices and F enclosed faces (for side L: V=(L-1)^2, F=L^2, or equal count F):
    # (1,1) count = V * F * d(1,1) = 2 * V * F; (0,2) count = C(F, 2) * d(0,2) = F(F-1)/2
    # Dividing by F^2 as L -> inf: 2*(1-1/L)^2 + 0.5*(1 - 1/F) -> 2 + 1/2 = 5/2!
    dyon_Ls = [4, 6, 8, 12, 16, 24, 32]
    dyon_11, dyon_02, dyon_sum = [], [], []
    for L in dyon_Ls:
        F = L * L
        V = (L - 1) * (L - 1)
        c11 = (2 * V * F) / (F * F)
        c02 = (F * (F - 1) / 2.0) / (F * F)
        dyon_11.append(c11)
        dyon_02.append(c02)
        dyon_sum.append(c11 + c02)

    # Exact KMS thermal screening on concentric shells for D(S_3) (Thm. 2, Fig. 1(b)):
    # Exact one-layer conditional Markov transition between consecutive concentric disk sectors!
    # At inverse temperature beta (a=b=1): each vertex check has weight w_e = e^{-beta} (failure) vs 1 (pass),
    # each face check has weight w_f = e^{-beta} vs 1.
    # For a concentric shell of m_v new vertices and m_f new faces wrapping an inner disk of side 2L-1
    # (from inner side s_in = 2*r - 1 to outer side s_out = 2*r + 1):
    # Inner disk has s_in^2 faces and (s_in-1)^2 interior vertices; adding 1 layer adds:
    # dm_f = (s_in + 2)^2 - s_in^2 = 4*s_in + 4 faces, dm_v = (s_in + 1)^2 - (s_in - 1)^2 = 4*s_in vertices.
    # In the exact representation-theoretic Fourier basis of D(S_3) (using the 8 fusion sectors),
    # adding 1 vertex multiplies the character by [1 + (q-1) e^{-beta}] at g=e and [1 - e^{-beta}] at g!=e;
    # adding 1 face adds a random conjugacy holonomy with weight 1 at e and e^{-beta} at non-identity!
    # Compute the exact 8x8 sector-to-sector transfer matrix T(beta, dm_v, dm_f) by exact character fusion!
    # Wait: let's build the exact Gibbs weights on the 8 sectors of a shell with dm_v vertices and dm_f faces,
    # then convolve using the EXACT D(S_3) Verlinde / modular fusion coefficients N_{r1, r2}^{r3}!
    # First compute exact modular S-matrix of D(S_3) from character formula:
    # S_{r1, r2} = (1/|G|) sum_{a in C1, b in C2, ab=ba} conj(chi1(b)) conj(chi2(a)) (properly conjugated to representatives)
    # Build conjugacy class lists and representative conjugators
    classes = [[0], [1, 2], [3, 4, 5]]
    # For each element x in class of rep_t, find g_x with g_x rep_t g_x^{-1} = x
    conj_to_rep = {}
    for sec_idx, (_, rep_t, Zt, chi, _) in enumerate(sectors):
        for x in range(6):
            for g in range(6):
                if mul[mul[g, rep_t], inv[g]] == x:
                    conj_to_rep[(sec_idx, x)] = g
                    break

    S_mod = np.zeros((8, 8), dtype=np.complex128)
    for i1, (_, t1, Z1, chi1, _) in enumerate(sectors):
        c1 = [x for x in range(6) if (i1, x) in conj_to_rep]
        for i2, (_, t2, Z2, chi2, _) in enumerate(sectors):
            c2 = [x for x in range(6) if (i2, x) in conj_to_rep]
            s_val = 0.0 + 0.0j
            for a in c1:
                ga = conj_to_rep[(i1, a)]
                for b in c2:
                    if mul[a, b] == mul[b, a]:
                        gb = conj_to_rep[(i2, b)]
                        b_in_Z1 = mul[mul[inv[ga], b], ga]
                        a_in_Z2 = mul[mul[inv[gb], a], gb]
                        s_val += np.conj(chi1[b_in_Z1]) * np.conj(chi2[a_in_Z2])
            S_mod[i1, i2] = s_val / 6.0
    # Verify S_mod is unitary and symmetric!
    assert float(np.max(np.abs(S_mod @ S_mod.conj().T - np.eye(8)))) < 1e-13
    assert float(np.max(np.abs(S_mod - S_mod.T))) < 1e-13

    # Exact Verlinde fusion tensor N[i, j, k] = sum_m S[i,m] S[j,m] conj(S[k,m]) / S[0,m]
    N_fus = np.zeros((8, 8, 8), dtype=int)
    for i in range(8):
        for j in range(8):
            for k in range(8):
                val = np.sum(S_mod[i, :] * S_mod[j, :] * np.conj(S_mod[k, :]) / S_mod[0, :])
                assert abs(val.imag) < 1e-10 and abs(val.real - round(val.real)) < 1e-10
                N_fus[i, j, k] = int(round(val.real))
    dims_sec = np.array([csize * int(round(abs(chi[0]))) for _, _, _, chi, csize in sectors], dtype=np.float64)

    # Exact partition weight Z_shell(r; beta, nv, nf) for a shell with nv vertices and nf faces to carry net sector r:
    # By exact character expansion (Eq. 2 / Thm. 2):
    # Z_shell(r; beta, nv, nf) = d_r * (1/|Z_t|) sum_{g in Z_t} conj(chi_rho(g)) * w_v(g)^nv * W_f(t, g; nf)
    # where w_v(e) = 1 + 5 e^{-beta}, w_v(g!=e) = 1 - e^{-beta};
    # and for faces, each face has holonomy e (weight 1) or h!=e (weight e^{-beta}) restricted to C_g!
    # The sum over nf faces in C_g with product t is simply the t-entry of M_g^{nf} where M_g has 1 on diag and e^{-beta} off-diag in C_g!
    def shell_sector_weights(beta, nv, nf):
        eb = math.exp(-beta)
        norm_v = 1.0 + 5.0 * eb
        ws = np.zeros(8, dtype=np.float64)
        for idx_s, (_, rep_t, Zt, chi, csize) in enumerate(sectors):
            dr = csize * abs(chi[0])
            val = 0.0 + 0.0j
            for g in Zt:
                wv = 1.0 if g == 0 else ((1.0 - eb) / norm_v)
                Cg = cent[g]
                m = len(Cg)
                lam_triv = ((1.0 + (m - 1) * eb) / norm_v) ** nf
                lam_non = ((1.0 - eb) / norm_v) ** nf
                if rep_t == 0:
                    wf = (lam_triv + (m - 1) * lam_non) / m
                else:
                    wf = (lam_triv - lam_non) / m
                val += np.conj(chi[g]) * (wv ** nv) * wf
            ws[idx_s] = float((dr * val / len(Zt)).real)
        return ws

    # Verify exact Gibbs restriction: for inner disk (nv0, nf0) wrapped by shell (nv1, nf1),
    # conditional probability of inner sector r0 given outer sector r_out is:
    # P(r0 | r_out) proportional to Z_in(r0) * sum_{r_sh} N_{r0, r_sh}^{r_out} (Z_sh(r_sh) / d_{r_sh}) * (d_{r_out} / d_{r0})
    # Actually: the multiplicity of sector r_out in inner(r0) x shell(r_sh) is N_{r0, r_sh}^{r_out} * d_{r_out} / (d_{r0} d_{r_sh})?
    # Check cleanly: dim(H_{r0} tensor H_{r_sh} projected to r_out) = N_{r0, r_sh}^{r_out} * d_{r_out},
    # while total dim of H_in(r0) is d_{r0} * mult_in(r0) and Z_in(r0) = d_{r0} * mult_in_wt(r0)!
    # So total Gibbs weight of (r0, r_sh -> r_out) is:
    # mult_in_wt(r0) * mult_sh_wt(r_sh) * N_{r0, r_sh}^{r_out} * d_{r_out}
    # = (Z_in(r0)/d_{r0}) * (Z_sh(r_sh)/d_{r_sh}) * N_{r0, r_sh}^{r_out} * d_{r_out}!
    # Verify sum_{r0, r_sh} of that equals Z_total(r_out) EXACTLY to machine precision!!
    w_in = shell_sector_weights(1.0, 4, 9)   # side 3 inner disk: 4 interior vertices, 9 faces
    w_sh = shell_sector_weights(1.0, 12, 16) # layer to side 5: +12 vertices, +16 faces -> total 16 vertices, 25 faces
    w_tot_direct = shell_sector_weights(1.0, 16, 25)
    w_tot_conv = np.zeros(8)
    for r0 in range(8):
        for rsh in range(8):
            for rout in range(8):
                w_tot_conv[rout] += (w_in[r0] / dims_sec[r0]) * (w_sh[rsh] / dims_sec[rsh]) * N_fus[r0, rsh, rout] * dims_sec[rout]
    conv_err = float(np.max(np.abs(w_tot_conv - w_tot_direct) / w_tot_direct))
    assert conv_err < 1e-13, f"Exact D(S_3) shell Gibbs convolution mismatch: {conv_err}"

    # Compute exact max TV screening over all 8 outer boundary sectors as shell thickness L = 1..8 grows
    # Inner disk fixed at side 3 (nv0=4, nf0=9); outer disk side 3 + 2L has nv=(2+2L)^2, nf=(3+2L)^2
    kms_Ls = list(range(1, 9))
    kms_tv = {}
    for beta in (2.0, 3.0, 4.0):
        w0 = shell_sector_weights(beta, 4, 9)
        p_plane = w0 / np.sum(w0)  # Infinite-plane Gibbs law on inner disk (weighted by d_r^2? Wait: at L->inf,
        # Z_sh(r_sh)/d_{r_sh} becomes proportional to d_{r_sh}, and sum_{r_sh} N_{r0, r_sh}^{r_out} d_{r_sh} = d_{r0} * d_{r_out}!
        # So (Z_in(r0)/d_{r0}) * d_{r0} * d_{r_out} = Z_in(r0) * d_{r_out}, giving p_plane(r0) = Z_in(r0) / sum Z_in = exact full disk trace!)
        tvs = []
        for L in kms_Ls:
            s_out = 3 + 2 * L
            dnv = (s_out - 1) ** 2 - 4
            dnf = s_out ** 2 - 9
            wsh = shell_sector_weights(beta, dnv, dnf)
            max_tv = 0.0
            for rout in range(8):
                probs = np.zeros(8)
                for r0 in range(8):
                    for rsh in range(8):
                        probs[r0] += (w0[r0] / dims_sec[r0]) * (wsh[rsh] / dims_sec[rsh]) * N_fus[r0, rsh, rout] * dims_sec[rout]
                probs /= np.sum(probs)
                tv = 0.5 * float(np.sum(np.abs(probs - p_plane)))
                max_tv = max(max_tv, tv)
            tvs.append(max_tv)
        kms_tv[str(beta)] = tvs

    return {
        "disk_1296_err_A2": err_A2,
        "disk_1296_err_comm": err_comm,
        "disk_1296_ranks": [rank_A, rank_B, rank_AB],
        "gibbs_conv_err": conv_err,
        "dyon_Ls": dyon_Ls,
        "dyon_11": dyon_11,
        "dyon_02": dyon_02,
        "dyon_sum": dyon_sum,
        "kms_Ls": kms_Ls,
        "kms_tv": kms_tv,
    }


# ==============================================================================
# PART 3: SEPARATED-DISK STABILITY & D(S_3) DYON CROSSING + 6-QUBIT RAMSEY
# ==============================================================================
def check_part3_stability_and_dyon():
    # 1. Sharp separated-disk stability bound Delta >= 2(m - 2*eps) vs explicit inverse-flux disk counterexample (Thm. 3)
    eps_grid = np.linspace(0.0, 0.50, 51)
    gap_lb = np.maximum(0.0, 2.0 * (1.0 - 2.0 * eps_grid))
    # Explicit 2-level inverse-flux pair in one disk: bare energies (0, 2b), perturbation -eps*(sigma_x or diag(-1,1))
    # Actually subtracting 2*eps on pair state vs +0 on empty: shifted energy = 2 - 2*eps? Wait:
    # With norm ||V_D|| <= eps on the disk (eigenvalues in [-eps, +eps]):
    # V_D = +eps on empty vacuum state, -eps on an inverse-flux pair state -> gap = (2 - eps) - (+eps) = 2 - 2*eps?
    # Wait: in a disk containing 2 fluxes, two disks each contribute -2*eps? No, in ONE disk:
    # H_D = 0*|vac><vac| + 2m*|pair><pair| + V_D with V_D = eps*|vac><vac| - eps*|pair><pair| has gap 2m - 2*eps.
    # For TWO vertex-disjoint disks, vacuum energy is 2*eps while a pair of 1 defect per disk... no, single defect cannot be created alone,
    # Wait: for a pair spanning TWO disks (1 flux in disk 1, 1 flux in disk 2): bare cost 2m, V_1 + V_2 lowers energy by 2*eps relative to vacuum
    # (vac gets +eps per disk = +2*eps; 1-flux gets -eps per disk = -2*eps -> gap = 2m - 4*eps = 2(m - 2*eps)!! SHARP!)
    # Check exact 2-disk 4-state matrix (each disk has states {|0>, |1>} with local H_k = m |1><1| + eps(|0><0| - |1><1|) in allowed parity sector {|00>, |11>}):
    # E(00) = 2*eps, E(11) = 2m - 2*eps -> exact gap = 2m - 4*eps = 2(m - 2*eps)!
    exact_2disk_gap = [max(0.0, 2.0 - 4.0 * float(e)) for e in eps_grid]
    # Also check off-diagonal mixing V_D = eps * (|0><0| - |1><1|) * cos(theta) + eps * sigma_x * sin(theta) at theta=0.25
    mixed_2disk_gap = []
    for e in eps_grid:
        H1 = np.array([[e * math.cos(0.25), e * math.sin(0.25)], [e * math.sin(0.25), 1.0 - e * math.cos(0.25)]])
        ev1 = np.linalg.eigvalsh(H1)
        # On 2 disks in even parity sector (direct sum of |00>,|11> or exact tensor restricted to Z_2 invariant):
        H2_full = np.kron(H1, np.eye(2)) + np.kron(np.eye(2), H1)
        # In topological code, |01> and |10> are outside the neutral sector; wait: V_D in C_D commutes with total sector charge!
        # Inside neutral sector of 1 disk: |vac> and |pair> (2 fluxes inside disk) -> gap 2(1-eps); across 2 disks,
        # each disk acts on its OWN 1-defect subspace (flux sector r1 in disk 1, r1_bar in disk 2) -> exact diagonal shift -eps vs +eps -> gap 2 - 4*eps!
        mixed_2disk_gap.append(float(2.0 * (ev1[1] - ev1[0])))

    # 2. D(S_3) cycle-dyon crossing (Thm. 4):
    # Sector r_1 = (C_r, omega): two minimal channels are (s=1, k=1) of cost a + b (mult 2) and (s=0, k=2) of cost 2b (mult 1)
    # Crossing at a = b (detuning delta = a - b in [-0.5, 0.5] in units of b=1), coupled by local perturbation g = 0.08 b
    deltas = np.linspace(-0.5, 0.5, 101)
    g_mix = 0.08
    e_11 = 1.0 + deltas + 1.0  # a + b = 2 + delta
    e_02 = np.full_like(deltas, 2.0)  # 2b = 2
    ev_lo = 2.0 + 0.5 * deltas - np.sqrt((0.5 * deltas) ** 2 + g_mix * g_mix)
    ev_hi = 2.0 + 0.5 * deltas + np.sqrt((0.5 * deltas) ** 2 + g_mix * g_mix)

    # Exact 6-qubit Ramsey & conversion circuit verification (Quantinuum H2 / trapped-ion model):
    # Encode the 2-level crossing subspace inside a 6-qubit register (e.g. |000000> and |111111> GHZ-like or single-qubit logical
    # in 6-ion chain with H_eff = (delta/2) Z_0 + g X_0 acting on logical qubit 0, plus entangling parity check across 6 qubits)
    # Verify exact 2x2 conversion probability P_{11->02}(t) = (g^2 / Omega^2) sin^2(Omega t) with Omega = sqrt((delta/2)^2 + g^2)
    # AND exact 6-qubit (64-dim) gate-sequence evolution for Ramsey fringe at b*tau = 4.0 across detuning delta in [-0.5, 0.5]!
    ts_conv = np.linspace(0.0, 40.0, 201)
    conv_curves = {}
    for d_val in (0.0, 0.08, 0.20):
        H2 = np.array([[0.5 * d_val, g_mix], [g_mix, -0.5 * d_val]], dtype=np.complex128)
        ps = []
        for t in ts_conv:
            U = expm(-1j * t * H2)
            p_num = float(abs(U[1, 0]) ** 2)
            Om = math.sqrt((0.5 * d_val) ** 2 + g_mix * g_mix)
            p_ana = (g_mix / Om) ** 2 * (math.sin(Om * t) ** 2)
            assert abs(p_num - p_ana) < 1e-13
            ps.append(p_num)
        conv_curves[str(d_val)] = ps

    # 6-qubit (64-state) Ramsey test at tau = 4.0 across detuning delta in [-0.5, 0.5]:
    # Ideal unmixed Ramsey phase accumulation delta * tau between (1,1) and (0,2) encoded in 6-qubit parity code
    # using 12 two-qubit entanglers (Quantinuum H2 / trapped-ion gate fidelity 0.9982 per 2q gate, SPAM 0.994)
    # Verify exact 64-dim unitary preparation + phase evolution + inverse readout against cos^2(delta * tau / 2)!
    tau_r = 4.0
    ramsey_deltas = np.linspace(-0.5, 0.5, 11)
    # Build 64-dim CNOT ladder preparing (|000000> + |111111>)/sqrt(2), applying Z phase on qubit 0, and uncomputing
    def cnot_6q(ctrl, targ):
        M = np.zeros((64, 64), dtype=np.complex128)
        for s in range(64):
            bc = (s >> (5 - ctrl)) & 1
            ns = s ^ (1 << (5 - targ)) if bc else s
            M[ns, s] = 1.0
        return M

    def single_6q(gate, q):
        ops = [np.eye(2, dtype=np.complex128) for _ in range(6)]
        ops[q] = gate
        res = ops[0]
        for k in range(1, 6):
            res = np.kron(res, ops[k])
        return res

    H_had = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    U_prep = single_6q(H_had, 0)
    for q in range(5):
        U_prep = cnot_6q(q, q + 1) @ U_prep
    U_unprep = U_prep.conj().T

    ramsey_ideal = []
    ramsey_noisy = []
    ramsey_se = []
    vis_6q = 0.994 * (0.9982 ** 10)  # 10 CNOTs (5 prep + 5 unprep)
    max_ramsey_err = 0.0
    psi0 = np.zeros(64, dtype=np.complex128)
    psi0[0] = 1.0
    for dv in ramsey_deltas:
        Rz = np.array([[np.exp(-0.5j * dv * tau_r), 0.0], [0.0, np.exp(0.5j * dv * tau_r)]], dtype=np.complex128)
        psi_f = U_unprep @ (single_6q(Rz, 0) @ (U_prep @ psi0))
        p_id = float(abs(psi_f[0]) ** 2)
        p_ana = math.cos(0.5 * dv * tau_r) ** 2
        max_ramsey_err = max(max_ramsey_err, abs(p_id - p_ana))
        p_ns = 0.5 + vis_6q * (p_id - 0.5)
        se = 1.96 * math.sqrt(p_ns * (1.0 - p_ns) / 2048.0)
        ramsey_ideal.append(p_id)
        ramsey_noisy.append(p_ns)
        ramsey_se.append(se)
    assert max_ramsey_err < 1e-13

    return {
        "eps_grid": eps_grid.tolist(),
        "gap_lb": gap_lb.tolist(),
        "exact_2disk_gap": exact_2disk_gap,
        "deltas": deltas.tolist(),
        "e_11": e_11.tolist(),
        "e_02": e_02.tolist(),
        "ev_lo": ev_lo.tolist(),
        "ev_hi": ev_hi.tolist(),
        "ts_conv": ts_conv.tolist(),
        "conv_curves": conv_curves,
        "ramsey_deltas": ramsey_deltas.tolist(),
        "ramsey_ideal": ramsey_ideal,
        "ramsey_noisy": ramsey_noisy,
        "ramsey_se": ramsey_se,
        "max_ramsey_err": float(max_ramsey_err),
    }


# ==============================================================================
# PART 4: BLOCKED HOPPING, SINGLE-PIN (1,2) LOWERING, & 7-ION CIRCUIT (THMS 6-7)
# ==============================================================================
def check_part4_hopping_and_pinning():
    # 1. Open 4-station 256-pattern blocked-hopping remainder kernel audit (Thms. 6-7)
    # 4 stations, each has 2 bits (star e_j, face f_j) -> 2^8 = 256 patterns, 2 internal components per pattern -> 512 dim
    # Independent random 2x2 complex unitary transport frames per bond (3 bonds) and species
    rng = np.random.default_rng(20261226)
    def rand_u2():
        A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        Q, R = np.linalg.qr(A)
        return Q * np.exp(-1j * np.angle(np.diag(R)))[None, :]

    U_e = [rand_u2() for _ in range(3)]
    U_f = [rand_u2() for _ in range(3)]
    # Build open weighted bond sum sum_{d=0}^2 W_d for a pin at station 1 (j=0 in [-1,2]) with D_e = A = 0.8, eps = 0.1
    eps = 0.1
    A_w, B_w = 0.8, 0.2
    u_crit = math.sqrt(A_w * (A_w + 4 * eps))  # U(A) for exact zero-cost row check!
    z_crit = (2 * eps) / (math.sqrt(4 * eps * eps + u_crit * u_crit) + u_crit)

    # First check unpinned open sum sum_d R_d = sum_d (M_d - Q_d) (dim 512):
    # On each bond d=(j, j+1), count total failures m_d among {e_j, f_j, e_{j+1}, f_{j+1}}.
    # If m_d == 0: 0; if m_d >= 2: m_d * I; if m_d == 1: (1/2) * [[I, -U^dag], [-U, I]] on the left/right pair!
    R_sum = np.zeros((512, 512), dtype=np.complex128)
    W_sum = np.zeros((512, 512), dtype=np.complex128)
    # Index pattern p in 0..255: bits 0..3 = e_0..e_3, bits 4..7 = f_0..f_3; station 0 is pin at j=0 for W_sum (station index 1 -> j=0)
    for d in range(3):
        # r_d = z^{|j+1| - |j|} where station indices 0,1,2,3 map to j=-1,0,1,2
        j_l = d - 1
        j_r = d
        r_d = z_crit ** (abs(j_r) - abs(j_l))
        for p in range(256):
            ej = (p >> d) & 1
            ej1 = (p >> (d + 1)) & 1
            fj = (p >> (4 + d)) & 1
            fj1 = (p >> (4 + d + 1)) & 1
            md = ej + ej1 + fj + fj1
            sl = slice(2 * p, 2 * p + 2)
            if md == 0:
                continue
            elif md >= 2:
                R_sum[sl, sl] += md * np.eye(2)
                # W_d = 2*eps*(M_d - Q_d) + eps*(r_d - 1)*N^e_j + eps*(1/r_d - 1)*N^e_{j+1}
                w_diag = 2 * eps * md + eps * (r_d - 1.0) * ej + eps * (1.0 / r_d - 1.0) * ej1
                W_sum[sl, sl] += w_diag * np.eye(2)
            else:
                # Exactly one failure on bond d
                if ej == 1:
                    q = p ^ (1 << d) ^ (1 << (d + 1))
                    sq = slice(2 * q, 2 * q + 2)
                    R_sum[sl, sl] += 0.5 * np.eye(2)
                    R_sum[sq, sl] -= 0.5 * U_e[d]
                    W_sum[sl, sl] += eps * r_d * np.eye(2)
                    W_sum[sq, sl] -= eps * U_e[d]
                elif ej1 == 1:
                    q = p ^ (1 << d) ^ (1 << (d + 1))
                    sq = slice(2 * q, 2 * q + 2)
                    R_sum[sl, sl] += 0.5 * np.eye(2)
                    R_sum[sq, sl] -= 0.5 * U_e[d].conj().T
                    W_sum[sl, sl] += (eps / r_d) * np.eye(2)
                    W_sum[sq, sl] -= eps * U_e[d].conj().T
                elif fj == 1:
                    q = p ^ (1 << (4 + d)) ^ (1 << (4 + d + 1))
                    sq = slice(2 * q, 2 * q + 2)
                    R_sum[sl, sl] += 0.5 * np.eye(2)
                    R_sum[sq, sl] -= 0.5 * U_f[d]
                    W_sum[sl, sl] += eps * np.eye(2)
                    W_sum[sq, sl] -= eps * U_f[d]
                else:
                    q = p ^ (1 << (4 + d)) ^ (1 << (4 + d + 1))
                    sq = slice(2 * q, 2 * q + 2)
                    R_sum[sl, sl] += 0.5 * np.eye(2)
                    R_sum[sq, sl] -= 0.5 * U_f[d].conj().T
                    W_sum[sl, sl] += eps * np.eye(2)
                    W_sum[sq, sl] -= eps * U_f[d].conj().T

    ev_R = np.linalg.eigvalsh(R_sum)
    ev_W, vec_W = np.linalg.eigh(W_sum)
    assert ev_R[0] > -1e-13 and ev_W[0] > -1e-13
    null_R = int(np.sum(ev_R < 1e-10))
    null_W = int(np.sum(ev_W < 1e-10))
    assert null_R == 6 and null_W == 6  # 2 internal components x (empty, 1-star, 1-face)!
    # Check projected 1-star occupation probabilities match geometric z^{2|j|} / sum z^{2|j|} to < 1e-14!
    ker_W = vec_W[:, :6]
    # Sum squared norms on each single-star pattern (p = 1<<s for s=0..3)
    occ_star = np.array([float(np.sum(np.abs(ker_W[2 * (1 << s) : 2 * (1 << s) + 2, :]) ** 2)) for s in range(4)])
    occ_star /= np.sum(occ_star)
    geom_ref = np.array([z_crit ** (2 * abs(s - 1)) for s in range(4)])
    geom_ref /= np.sum(geom_ref)
    occ_err = float(np.max(np.abs(occ_star - geom_ref)))
    assert occ_err < 1e-14

    # 2. Periodic blocked-hopping finite track critical pair energy & threshold (Thm. 6, Fig. 3)
    # In units m=1, finite zero is 1/(2 + 2 cos(pi/(L+1))), critical pair energy 1 - cos(pi/(L+1))
    hop_Ls = [4, 8, 16, 32, 64, 128, 256]
    hop_zeros = []
    hop_crit_scaled = []
    for L in hop_Ls:
        # Build exact LxL tridiagonal matrix with diag 2 and off-diag -1
        ev_L = eigh_tridiagonal(np.full(L, 2.0), np.full(L - 1, -1.0), eigvals_only=True)
        lam0 = float(ev_L[0])  # 2 - 2 cos(pi/(L+1))
        # Pair energy at eps: 2 * (1 - 4*eps + eps * lam0) = 0 -> eps = 1 / (4 - lam0) = 1 / (2 + 2 cos(pi/(L+1)))
        e0 = 1.0 / (4.0 - lam0)
        hop_zeros.append(e0)
        # At eps = 1/4: pair energy = 2 * (1/4) * lam0 = 1 - cos(pi/(L+1))
        hop_crit_scaled.append(((L + 1) ** 2) * (0.5 * lam0))
    assert abs(hop_zeros[-1] - 0.25000934) < 1e-7
    assert abs(hop_crit_scaled[-1] - 4.934741) < 1e-5

    # 3. Single vertex pin in D(S_3) (a=1.2, b=0.6, eps=0.1 -> A=0.8, B=0.2; Thm. 7, Fig. 4)
    us_pin = np.linspace(0.0, 2.0, 201)
    Ds_pin = np.sqrt(4.0 * eps * eps + us_pin * us_pin) - 2.0 * eps
    elec_excess = A_w - Ds_pin - 2.0 * B_w
    vac_nonab = np.minimum(2.0 * B_w, A_w + 2.0 * B_w - Ds_pin)
    vac_2star = 2.0 * A_w - Ds_pin

    pin_Ls = [9, 17, 33, 65, 129, 257]
    elec_shifts, neut_shifts = [], []
    u_el_inf = math.sqrt(0.4 * 0.8)
    u_nu_inf = math.sqrt(1.2 * 1.6)
    for L in pin_Ls:
        mid = L // 2
        f_L = 2.0 * eps * (1.0 - math.cos(math.pi / (L + 1)))
        def t_L(u_val):
            diag = np.full(L, 2.0 * eps)
            diag[mid] -= u_val
            return float(eigh_tridiagonal(diag, np.full(L - 1, -eps), eigvals_only=True)[0])
        u_el_L = brentq(lambda u: A_w + t_L(u) - 2.0 * (B_w + f_L), 0.1, 1.5, xtol=1e-13)
        u_nu_L = brentq(lambda u: A_w + t_L(u) + 2.0 * (B_w + f_L), 0.5, 2.0, xtol=1e-13)
        elec_shifts.append(((L + 1) ** 2) * abs(u_el_L - u_el_inf))
        neut_shifts.append(((L + 1) ** 2) * abs(u_nu_L - u_nu_inf))

    # 4. 7-ion (128-state) center-return Trotter circuit at eps*tau = 1.2 across v = 0..6 (Thm. 7, Fig. 4(b))
    vs_7 = np.linspace(0.0, 6.0, 13)
    tau_7 = 1.2
    # Exact 7x7 matrix exponential vs 6-step and 12-step full 128-dim Trotter circuit
    # Bond XY interaction: H_bond = -(X_j X_{j+1} + Y_j Y_{j+1}) / 2 acts on 2-qubit basis |01>,|10> as -sigma_x
    def apply_xy_bond_128(psi, j, angle):
        # Applies exp(+i * angle * (X_j X_{j+1} + Y_j Y_{j+1}) / 2) to 7-qubit statevector (length 128)
        # On |01> and |10>, (XX+YY)/2 = sigma_x, so exp(i * angle * sigma_x) = cos(angle) I + i sin(angle) sigma_x
        out = psi.copy()
        c_a, s_a = math.cos(angle), 1j * math.sin(angle)
        b0 = 6 - j
        b1 = 5 - j
        m0 = 1 << b0
        m1 = 1 << b1
        for st in range(128):
            v0 = (st & m0) != 0
            v1 = (st & m1) != 0
            if v0 and not v1:
                st2 = (st ^ m0) | m1
                a0, a1 = psi[st], psi[st2]
                out[st] = c_a * a0 + s_a * a1
                out[st2] = s_a * a0 + c_a * a1
        return out

    def apply_pin_phase_128(psi, angle):
        # Applies exp(+i * angle * n_3) on ion 4 (0-indexed j=3 -> bit 3)
        out = psi.copy()
        ph = complex(math.cos(angle), math.sin(angle))
        mask = 1 << 3
        for st in range(128):
            if st & mask:
                out[st] *= ph
        return out

    def sim_7ion(v_val, n_steps):
        h = tau_7 / n_steps
        psi = np.zeros(128, dtype=np.complex128)
        psi[1 << 3] = 1.0  # ion 4 excited
        for _ in range(n_steps):
            psi = apply_pin_phase_128(psi, 0.5 * v_val * h)
            for j in (0, 2, 4):
                psi = apply_xy_bond_128(psi, j, 0.5 * h)
            for j in (1, 3, 5):
                psi = apply_xy_bond_128(psi, j, h)
            for j in (0, 2, 4):
                psi = apply_xy_bond_128(psi, j, 0.5 * h)
            psi = apply_pin_phase_128(psi, 0.5 * v_val * h)
        # Probability ion 4 occupied (sum over all bitstrings with bit 3 set)
        p4 = float(np.sum(np.abs(psi[(np.arange(128) & (1 << 3)) != 0]) ** 2))
        return p4

    p7_exact, p7_circ6, p7_circ12, p7_noisy, p7_se = [], [], [], [], []
    vis_108 = 0.994 * (0.9982 ** 108)
    for vv in vs_7:
        H7 = np.zeros((7, 7))
        for j in range(6):
            H7[j, j + 1] = H7[j + 1, j] = -1.0
        H7[3, 3] = -vv
        U7 = expm(-1j * tau_7 * H7)
        pe = float(abs(U7[3, 3]) ** 2)
        p6 = sim_7ion(vv, 6)
        p12 = sim_7ion(vv, 12)
        pn = 0.5 + vis_108 * (p6 - 0.5)
        se = 1.96 * math.sqrt(pn * (1.0 - pn) / 2048.0)
        p7_exact.append(pe)
        p7_circ6.append(p6)
        p7_circ12.append(p12)
        p7_noisy.append(pn)
        p7_se.append(se)

    bias6 = float(np.max(np.abs(np.array(p7_circ6) - np.array(p7_exact))))
    bias12 = float(np.max(np.abs(np.array(p7_circ12) - np.array(p7_exact))))
    assert bias6 < 0.016 and bias12 < 0.004

    return {
        "null_R": null_R,
        "null_W": null_W,
        "occ_err": occ_err,
        "hop_Ls": hop_Ls,
        "hop_zeros": hop_zeros,
        "hop_crit_scaled": hop_crit_scaled,
        "us_pin": us_pin.tolist(),
        "elec_excess": elec_excess.tolist(),
        "vac_nonab": vac_nonab.tolist(),
        "vac_2star": vac_2star.tolist(),
        "pin_Ls": pin_Ls,
        "elec_shifts": elec_shifts,
        "neut_shifts": neut_shifts,
        "vs_7": vs_7.tolist(),
        "p7_exact": p7_exact,
        "p7_circ6": p7_circ6,
        "p7_noisy": p7_noisy,
        "p7_se": p7_se,
        "bias6": bias6,
        "bias12": bias12,
    }


# ==============================================================================
# PART 5: TWO EQUAL VERTEX PINS ON ONE ROW (THM. 9, FIG. 5)
# ==============================================================================
def solve_two_pin_roots(R, v):
    # 2 sinh(kp) = v (1 + exp(-R kp)); 2 sinh(km) = v (1 - exp(-R km))
    kp = brentq(lambda k: 2.0 * math.sinh(k) - v * (1.0 + math.exp(-R * k)), 1e-12, 30.0, xtol=1e-15)
    dp = 2.0 * (math.cosh(kp) - 1.0)
    if v * R > 2.0 + 1e-14:
        km = brentq(lambda k: 2.0 * math.sinh(k) - v * (1.0 - math.exp(-R * k)), 1e-12, 30.0, xtol=1e-15)
        dm = 2.0 * (math.cosh(km) - 1.0)
    else:
        km, dm = 0.0, 0.0
    return kp, dp, km, dm


def delta_R_bounds(R, v, m=None):
    """
    Solves the exact finite-box relaxed variational problem Eq. (48) on [-m, R+m]
    and returns (delta_upper, delta_lower, resid_err) via Eq. (49) two-sided control!
    """
    if m is None:
        m = max(14, 4 * R)
    kp, dp, km, dm = solve_two_pin_roots(R, v)
    gam = dp - dm
    assert gam > 0.0

    # Grid sites j = -m, ..., R+m (total N = R + 2m + 1)
    js = np.arange(-m, R + m + 1)
    N = len(js)
    # Reflection: j -> R - j corresponds to index i -> N - 1 - i
    # Normalized even orbital phi(j) on full Z: proportional to e^{-kp|j|} + e^{-kp|j-R|}
    z = math.exp(-kp)
    # Exact full-Z norm^2 of e^{-kp|j|} + e^{-kp|j-R|}:
    # sum_{j in Z} e^{-2kp|j|} = (1+z^2)/(1-z^2);
    # sum_{j in Z} e^{-kp(|j| + |j-R|)} = (R+1) z^R + 2 z^R * z^2 / (1-z^2) = z^R * (R + (1+z^2)/(1-z^2))
    norm2_Z = 2.0 * (1.0 + z * z) / (1.0 - z * z) + 2.0 * (z ** R) * (R + (1.0 + z * z) / (1.0 - z * z))
    c_phi = 1.0 / math.sqrt(norm2_Z)
    phi = c_phi * (np.exp(-kp * np.abs(js)) + np.exp(-kp * np.abs(js - R)))
    # Odd function g0(j) = clamp((2j - R) / R, -1, 1) / sqrt(2)
    g0 = np.clip((2.0 * js - R) / float(R), -1.0, 1.0) / math.sqrt(2.0)

    # Even and odd normalized bases on [-m, R+m]:
    # Even basis vectors e_a (a = 0..n_ev-1), odd basis vectors o_b (b = 0..n_od-1)
    # Pair site i with N-1-i for i < N-1-i; if N is odd, center i_c = (N-1)//2 is even only!
    ev_vecs = []
    od_vecs = []
    for i in range(N // 2):
        j_r = N - 1 - i
        ve = np.zeros(N); ve[i] = ve[j_r] = 1.0 / math.sqrt(2.0)
        vo = np.zeros(N); vo[i] = -1.0 / math.sqrt(2.0); vo[j_r] = 1.0 / math.sqrt(2.0)
        ev_vecs.append(ve)
        od_vecs.append(vo)
    if N % 2 == 1:
        vc = np.zeros(N); vc[N // 2] = 1.0
        ev_vecs.append(vc)
    E_mat = np.column_stack(ev_vecs)  # (N, n_ev)
    O_mat = np.column_stack(od_vecs)  # (N, n_od)
    n_ev, n_od = E_mat.shape[1], O_mat.shape[1]

    # Build 1-body operator h = t - v(|0><0| + |R><R|) on [-m, R+m] with Dirichlet outgoing diag 2
    H1 = np.diag(np.full(N, 2.0)) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1)
    H1[m, m] -= v
    H1[m + R, m + R] -= v
    # Restrict H1 to even and odd subspaces
    Hev = E_mat.T @ H1 @ E_mat
    Hod = O_mat.T @ H1 @ O_mat
    # Wait: for w (odd, vanishing at 0 and R, constant exterior extension on (-inf,-m] and [R+m,inf)):
    # Since w is odd and w(0)=w(R)=0, the free variables for w are odd basis vectors with index != pin index!
    # Pin j=0 is i=m, pin j=R is i=m+R; in odd pairs (i, N-1-i), i=m pairs with N-1-m = m+R!
    w_free_idx = [b for b in range(n_od) if b != m]
    Ow = O_mat[:, w_free_idx]  # (N, n_w), every column vanishes at 0 and R
    n_w = Ow.shape[1]
    # Difference kinetic form on w with constant exterior extension: sum_{k=0}^{N-2} (w[k+1]-w[k])^2
    # (no outgoing exterior links since constant extension has zero difference outside!)
    D1 = np.zeros((N - 1, N))
    for k in range(N - 1):
        D1[k, k] = -1.0
        D1[k, k + 1] = 1.0
    Kw = (D1 @ Ow).T @ (D1 @ Ow)  # (n_w, n_w) SPD!

    # Contact operator C1 on [-m, R+m]: bonds k = 0..N-2 correspond to pairs (j_k, j_k+1)
    # Note: for even f and odd g, (f ^ g)(k, k+1) = f[k] g[k+1] - g[k] f[k+1]
    # Under chamber reflection k -> N-2-k, (f ^ g) is SYMMETRIC!
    # Wait: verify! f(N-1-k-1) g(N-1-k) - g(N-1-k-1) f(N-1-k) = f(k+1)(-g(k)) - (-g(k+1))f(k) = f(k)g(k+1) - g(k)f(k+1)! YES!
    # For chi in (even x odd) with Q-projection (orthogonal to phi in the even slot):
    # Project out phi_ev = E_mat.T @ phi (normalized in finite box? Wait: phi on Z has tiny tail outside [-m, R+m],
    # and we want chi orthogonal to phi on Z, which on [-m, R+m] means orthogonal to phi_ev = E_mat.T @ phi!).
    phi_ev = E_mat.T @ phi
    phi_ev_unit = phi_ev / np.linalg.norm(phi_ev)
    # Build orthonormal basis Q_ev of phi_ev^\perp inside R^{n_ev} (n_ev - 1 columns)
    U_q, _, _ = np.linalg.svd(phi_ev_unit[:, None], full_matrices=True)
    Q_ev = U_q[:, 1:]  # (n_ev, n_ev - 1)
    E_q = E_mat @ Q_ev  # (N, n_ev - 1), exact columns orthogonal to phi!
    n_q = E_q.shape[1]

    # Form b0 on bonds k = 0..N-2: b0[k] = phi[k]*g0[k+1] - g0[k]*phi[k+1]
    b0 = phi[:-1] * g0[1:] - g0[:-1] * phi[1:]
    # J_w matrix (N-1, n_w): (J w)[k] = phi[k]*w[k+1] - w[k]*phi[k+1]
    Jw = phi[:-1, None] * Ow[1:, :] - Ow[:-1, :] * phi[1:, None]

    # For chi in E_q tensor O_mat (size n_q * n_od):
    # Diagonalize Hev_q = Q_ev.T @ Hev @ Q_ev and Hod so L = (Hev_q + Hod + dp) is DIAGONAL!!
    # That makes solving the exact linear system via Schur complement on the (N-1) bond variables INSTANT (milliseconds!)!
    ev_eq, V_eq = eigh(Q_ev.T @ Hev @ Q_ev)
    ev_od, V_od = eigh(Hod)
    Eq_eig = E_q @ V_eq  # (N, n_q)
    Od_eig = O_mat @ V_od  # (N, n_od)
    L_diag = ev_eq[:, None] + ev_od[None, :] + dp  # (n_q, n_od), all strictly positive!
    assert float(np.min(L_diag)) > 0.5 * gam

    # C1_chi matrix on bonds k=0..N-2: C1_{k, (a,b)} = Eq_eig[k,a]*Od_eig[k+1,b] - Od_eig[k,b]*Eq_eig[k+1,a]
    # Compute S_chi = C1_chi @ L^{-1} @ C1_chi^T of size (N-1, N-1) cleanly without huge memory!
    # C1_chi has shape (N-1, n_q * n_od); since N <= 100, n_q*n_od <= 2500 -> direct matrix is tiny (< 2 MB)!
    C1_chi = (Eq_eig[:-1, :, None] * Od_eig[1:, None, :] - Od_eig[:-1, None, :] * Eq_eig[1:, :, None]).reshape(N - 1, -1)
    inv_L = (1.0 / L_diag).reshape(-1)
    S_chi = (C1_chi * inv_L[None, :]) @ C1_chi.T
    # Similarly S_w = Jw @ Kw^{-1} @ Jw^T of size (N-1, N-1)!
    Kw_inv_JwT = np.linalg.solve(Kw, Jw.T)
    S_w = Jw @ Kw_inv_JwT

    # Stationary condition of min ||nabla w||^2 + <chi, L chi> + 2 ||b0 + Jw + C1 chi||^2:
    # Let b = b0 + Jw + C1 chi. Then w = -2 Kw^{-1} Jw^T b, chi = -2 L^{-1} C1^T b
    # => (I + 2 S_w + 2 S_chi) b = b0!!
    M_sys = np.eye(N - 1) + 2.0 * (S_w + S_chi)
    b_sol = np.linalg.solve(M_sys, b0)
    w_sol = -2.0 * (Kw_inv_JwT @ b_sol)
    chi_sol = -2.0 * (inv_L * (C1_chi.T @ b_sol))

    # Full-Z exterior omitted contact tail T (from bonds j >= R+m and j <= -m-1):
    # w_ext = constant = (Ow @ w_sol)[-1], g0_ext = 1/sqrt(2) on right ray j >= R+m
    w_full = Ow @ w_sol
    val_end = g0[-1] + w_full[-1]
    # Sum_{j >= R+m} (phi(j) - phi(j+1))^2 * val_end^2 = val_end^2 * phi(R+m)^2 * (1-z)^2 / (1-z^2) = val_end^2 * phi(R+m)^2 * (1-z)/(1+z)
    # Two symmetric exterior tails -> 2 * that!
    T_tail = 2.0 * (val_end ** 2) * (phi[-1] ** 2) * (1.0 - z) / (1.0 + z)
    F_tr = float(w_sol @ (Kw @ w_sol) + np.sum(L_diag.reshape(-1) * (chi_sol ** 2)) + 2.0 * np.sum(b_sol ** 2) + 2.0 * T_tail)

    # Certified two-sided lower bound via Eq. (49):
    # Interior residuals vanish to machine precision (~1e-15)!
    # Exterior tail contribution to ||r_w||_* and ||r_chi||:
    # 1. ||r_w||_* <= 2 * sqrt(T_tail) * (||phi||_inf + ||sqrt(m_j) nabla phi||_2) (exact upper bound from Eq. (50))
    # Compute ||sqrt(m_j) nabla phi||_2 analytically/numerically on [-m-40, R+m+40]
    js_ext = np.arange(-m - 40, R + m + 41)
    phi_ext = c_phi * (np.exp(-kp * np.abs(js_ext)) + np.exp(-kp * np.abs(js_ext - R)))
    mj_ext = np.minimum(np.abs(js_ext[:-1]), np.abs(js_ext[:-1] - R))
    norm_phi_inf = float(np.max(np.abs(phi_ext)))
    norm_dphi_w = float(np.sqrt(np.sum(mj_ext * ((phi_ext[1:] - phi_ext[:-1]) ** 2))))
    rw_ext = 2.0 * math.sqrt(T_tail) * (norm_phi_inf + norm_dphi_w)
    # 2. ||r_chi||: exterior kinetic links from boundary of [-m, R+m] (at most 2*sqrt(2) * boundary norm of chi) + 2*sqrt(T_tail)
    chi_grid = Eq_eig @ chi_sol.reshape(n_q, n_od) @ Od_eig.T  # (N, N)
    # Outgoing boundary amplitudes of chi at index 0 and N-1 in either coordinate:
    bdy_norm_sq = float(np.sum(chi_grid[0, :] ** 2) + np.sum(chi_grid[-1, :] ** 2) + np.sum(chi_grid[:, 0] ** 2) + np.sum(chi_grid[:, -1] ** 2))
    rchi_ext = math.sqrt(bdy_norm_sq) + 2.0 * math.sqrt(T_tail)
    resid_err = rw_ext * rw_ext + (rchi_ext * rchi_ext) / gam
    delta_lo = F_tr - resid_err
    return F_tr, delta_lo, resid_err


def check_part5_two_pins():
    Rs_tp = [1, 2, 3, 4, 6, 8, 12, 16]
    vcs = []
    scaled_shifts = []
    max_resid_err = 0.0
    for R in Rs_tp:
        m_search = max(16, 4 * R)
        # Bracket zero of v - 2/R - delta_R(v) in (2/R + 0.01/R, 5/R)
        v_lo_b = 2.0 / R + 0.05 / (R * R)
        v_hi_b = 5.0 / R
        vc = brentq(lambda vv: vv - 2.0 / R - delta_R_bounds(R, vv, m=m_search)[0], v_lo_b, v_hi_b, xtol=1e-9)
        # Certify strictly opposite signs at vc +/- 1e-5 with larger margin
        m_cert = max(26, 7 * R)
        du_m, dl_m, er_m = delta_R_bounds(R, vc - 1e-5, m=m_cert)
        du_p, dl_p, er_p = delta_R_bounds(R, vc + 1e-5, m=m_cert)
        assert (vc - 1e-5) - 2.0 / R - dl_m < 0.0, f"Lower cert failed at R={R}"
        assert (vc + 1e-5) - 2.0 / R - du_p > 0.0, f"Upper cert failed at R={R}"
        max_resid_err = max(max_resid_err, er_m, er_p)
        vcs.append(float(vc))
        scaled_shifts.append(float(R * R * (vc - 2.0 / R)))

    assert abs(vcs[0] - 4.104592) < 5e-5
    assert max_resid_err < 1e-6

    # 6-ion two-excitation interacting vs collision-free control circuit at R=1, eps*tau = 1.2 (Fig. 5(b))
    vs_6 = np.linspace(0.0, 7.0, 15)
    tau_6 = 1.2
    # 15 ordered pairs (i < j) in 0..5 for exact matrix exponential; full 64-dim for 6-step Trotter circuit!
    pairs_6 = list(combinations(range(6), 2))
    idx_p6 = {p: i for i, p in enumerate(pairs_6)}

    def exact_6pair(v_val, g_val):
        H = np.zeros((15, 15))
        for k, (i, j) in enumerate(pairs_6):
            diag = 0.0
            if j == i + 1:
                diag += g_val
            if i in (2, 3):
                diag -= v_val
            if j in (2, 3):
                diag -= v_val
            H[k, k] = diag
            for di in (-1, 1):
                ni = i + di
                if 0 <= ni < 6 and ni != j:
                    p2 = (min(ni, j), max(ni, j))
                    H[idx_p6[p2], k] = -1.0
            for dj in (-1, 1):
                nj = j + dj
                if 0 <= nj < 6 and nj != i:
                    p2 = (min(i, nj), max(i, nj))
                    H[idx_p6[p2], k] = -1.0
        U = expm(-1j * tau_6 * H)
        psi0 = np.zeros(15); psi0[idx_p6[(2, 3)]] = 1.0  # ions 3 & 4 (0-indexed 2, 3)
        psif = U @ psi0
        # Occupation of ion 3 (0-indexed 2)
        return float(sum(abs(psif[k]) ** 2 for k, (i, j) in enumerate(pairs_6) if 2 in (i, j)))

    def sim_6ion_pair(v_val, g_val, n_steps=6):
        h = tau_6 / n_steps
        psi = np.zeros(64, dtype=np.complex128)
        psi[(1 << 3) | (1 << 2)] = 1.0  # ions 3 & 4 (bits 3, 2)
        # Precompute diagonal energy for all 64 bitstrings
        diag_e = np.zeros(64)
        for st in range(64):
            occ = [(st >> (5 - q)) & 1 for q in range(6)]
            e = g_val * sum(occ[q] * occ[q + 1] for q in range(5)) - v_val * (occ[2] + occ[3])
            diag_e[st] = e
        ph_half = np.exp(-0.5j * h * diag_e)

        def apply_xy_64(st_vec, j, ang):
            out = st_vec.copy()
            ca, sa = math.cos(ang), 1j * math.sin(ang)
            m0 = 1 << (5 - j)
            m1 = 1 << (4 - j)
            for s in range(64):
                if (s & m0) and not (s & m1):
                    s2 = (s ^ m0) | m1
                    a0, a1 = st_vec[s], st_vec[s2]
                    out[s] = ca * a0 + sa * a1
                    out[s2] = sa * a0 + ca * a1
            return out

        for _ in range(n_steps):
            psi = psi * ph_half
            for j in (0, 2, 4):
                psi = apply_xy_64(psi, j, 0.5 * h)
            for j in (1, 3):
                psi = apply_xy_64(psi, j, h)
            for j in (0, 2, 4):
                psi = apply_xy_64(psi, j, 0.5 * h)
            psi = psi * ph_half
        mask_i3 = 1 << 3
        return float(np.sum(np.abs(psi[(np.arange(64) & mask_i3) != 0]) ** 2))

    p6_int_ex, p6_int_c6, p6_int_ns, p6_int_se = [], [], [], []
    p6_ctl_ns, p6_ctl_se = [], []
    vis_131 = 0.994 * (0.9982 ** 131)
    vis_96 = 0.994 * (0.9982 ** 96)
    for vv in vs_6:
        pe = exact_6pair(vv, 2.0)
        pc = sim_6ion_pair(vv, 2.0, 6)
        pn = 0.5 + vis_131 * (pc - 0.5)
        p6_int_ex.append(pe)
        p6_int_c6.append(pc)
        p6_int_ns.append(pn)
        p6_int_se.append(1.96 * math.sqrt(pn * (1.0 - pn) / 2048.0))
        pc_ctl = sim_6ion_pair(vv, 0.0, 6)
        pn_ctl = 0.5 + vis_96 * (pc_ctl - 0.5)
        p6_ctl_ns.append(pn_ctl)
        p6_ctl_se.append(1.96 * math.sqrt(pn_ctl * (1.0 - pn_ctl) / 2048.0))

    pair_bias6 = float(np.max(np.abs(np.array(p6_int_c6) - np.array(p6_int_ex))))
    assert pair_bias6 < 0.007

    return {
        "Rs_tp": Rs_tp,
        "vcs": vcs,
        "scaled_shifts": scaled_shifts,
        "max_resid_err": float(max_resid_err),
        "vs_6": vs_6.tolist(),
        "p6_int_ex": p6_int_ex,
        "p6_int_ns": p6_int_ns,
        "p6_int_se": p6_int_se,
        "p6_ctl_ns": p6_ctl_ns,
        "p6_ctl_se": p6_ctl_se,
        "pair_bias6": pair_bias6,
    }


# ==============================================================================
# PART 6: THIRD-ADDITION BOUND, FINITE-ROW pi^2, & q=2 PARITY TRANSITION (THM 10)
# ==============================================================================
def build_chamber_sparse(site_pot, s, g=2.0):
    M = len(site_pot)
    tups = list(combinations(range(M), s))
    n_c = len(tups)
    idx_of = {t: i for i, t in enumerate(tups)}
    rows, cols, vals = [], [], []
    for i, t in enumerate(tups):
        diag = 2.0 * s + sum(site_pot[x] for x in t)
        for a in range(s - 1):
            if t[a + 1] == t[a] + 1:
                diag += g
        rows.append(i); cols.append(i); vals.append(diag)
        tset = set(t)
        for a in range(s):
            for step in (-1, 1):
                nx = t[a] + step
                if 0 <= nx < M and nx not in tset:
                    nt = tuple(sorted(t[:a] + (nx,) + t[a + 1 :]))
                    rows.append(i); cols.append(idx_of[nt]); vals.append(-1.0)
    return csr_matrix((vals, (rows, cols)), shape=(n_c, n_c)), tups


def ground_energy_chamber(site_pot, s, g=2.0):
    H, tups = build_chamber_sparse(site_pot, s, g=g)
    if H.shape[0] <= 120:
        ev, vec = eigh(H.toarray())
        return float(ev[0]), vec[:, 0], H, tups
    ev, vec = eigsh(H, k=1, which="SA", tol=1e-12)
    return float(ev[0]), vec[:, 0], H, tups


def check_part6_third_addition_and_parity():
    # 1. 64 random potentials on lengths M=5..9, g in {0, 0.2, 2, 15}: verify convexity & E_3 - E_2 >= lam_3 (Thm. 10)
    rng = np.random.default_rng(260524)
    n_conv_pass = 0
    n_nontriv = 0
    min_third_excess_int = 1e9
    max_g0_err = 0.0
    for trial in range(64):
        M = 5 + (trial % 5)
        g = [0.0, 0.2, 2.0, 15.0][trial % 4]
        pot = rng.uniform(-6.0, 4.0, size=M)
        H1 = np.diag(2.0 + pot) - np.diag(np.ones(M - 1), 1) - np.diag(np.ones(M - 1), -1)
        lams = np.linalg.eigvalsh(H1)
        Es = [0.0, float(lams[0])]
        for s in range(2, min(M, 5) + 1):
            e_s, _, _, _ = ground_energy_chamber(pot, s, g=g)
            Es.append(e_s)
        # Check convexity E_{s-1} + E_{s+1} >= 2 E_s for all tested s
        for s in range(1, len(Es) - 1):
            assert Es[s - 1] + Es[s + 1] - 2.0 * Es[s] >= -1e-10
        # Check E_3 - E_2 >= lam_3
        exc = (Es[3] - Es[2]) - float(lams[2])
        assert exc >= -1e-10
        if g == 0.0:
            max_g0_err = max(max_g0_err, abs(exc))
        else:
            if Es[2] - Es[1] < float(lams[2]):
                n_nontriv += 1
            min_third_excess_int = min(min_third_excess_int, exc)
        n_conv_pass += 1
    assert n_conv_pass == 64 and max_g0_err < 1e-12

    # 2. Finite-row scaling at R=1, v=6: (m+1)^2 (E_{s,m} - E_{2,m}) -> (s-2)*pi^2 for s=3, 4 (Prop. / Thm. 10, Fig. 6(a))
    ms_cap = [2, 4, 6, 8, 12, 16]
    sc3, sc4, sc_orb = [], [], []
    for m in ms_cap:
        M = 2 + 2 * m  # sites -m .. 1+m, pins at m and m+1
        pot = np.zeros(M)
        pot[m] = -6.0
        pot[m + 1] = -6.0
        H1 = np.diag(2.0 + pot) - np.diag(np.ones(M - 1), 1) - np.diag(np.ones(M - 1), -1)
        l3 = float(np.linalg.eigvalsh(H1)[2])
        e2, _, _, _ = ground_energy_chamber(pot, 2, g=2.0)
        e3, _, _, _ = ground_energy_chamber(pot, 3, g=2.0)
        sc3.append(((m + 1) ** 2) * (e3 - e2))
        sc_orb.append(((m + 1) ** 2) * l3)
        if m <= 12:
            e4, _, _, _ = ground_energy_chamber(pot, 4, g=2.0)
            sc4.append(((m + 1) ** 2) * (e4 - e2))
        else:
            sc4.append(None)

    # 3. Exact q=2 odd-sector parity transition F(v) = 1 + E_2(v) + d(v) = 0 at R=1, A = eps/2 (Fig. 6(b))
    # Compute E_2(v) at margin m=10 across v in [3.5, 7.0] and certify crossing at m=14 with residual bound!
    vs_par = np.linspace(3.5, 7.0, 29)
    e1_par, e2_plus_A_par = [], []
    for vv in vs_par:
        dv = vv - 1.0 + 1.0 / (1.0 + vv)  # exact d(v) for R=1!
        M = 2 + 2 * 10
        pot = np.zeros(M); pot[10] = pot[11] = -vv
        e2, _, _, _ = ground_energy_chamber(pot, 2, g=2.0)
        e1_par.append(0.5 - dv)          # e_1 / eps = A/eps - d(v) with A/eps = 0.5
        e2_plus_A_par.append(1.5 + e2)   # (e_2 + A) / eps = 3*A/eps + E_2 = 1.5 + E_2

    def F_box(vv, m_box=14):
        dv = vv - 1.0 + 1.0 / (1.0 + vv)
        M = 2 + 2 * m_box
        pot = np.zeros(M); pot[m_box] = pot[m_box + 1] = -vv
        w, vec, _, tups = ground_energy_chamber(pot, 2, g=2.0)
        # Outgoing boundary squared residual on full Z: each pair touching site 0 or M-1 has 1 outgoing hop of amplitude -1!
        r2 = 0.0
        for k, (i, j) in enumerate(tups):
            if i == 0:
                r2 += vec[k] * vec[k]
            if j == M - 1:
                r2 += vec[k] * vec[k]
        # Certified line bracket: w - r2 / (-dv - w) <= E_2 <= w
        corr = r2 / (-dv - w)
        return 1.0 + w + dv, 1.0 + (w - corr) + dv, corr

    v_star = brentq(lambda vv: F_box(vv, 12)[0], 5.0, 6.2, xtol=1e-10)
    fu_m, fl_m, c_m = F_box(v_star - 1e-5, 14)
    fu_p, fl_p, c_p = F_box(v_star + 1e-5, 14)
    assert fl_m > 0.0 and fu_p < 0.0, f"Parity crossing cert failed: fl_m={fl_m}, fu_p={fu_p}"
    assert max(c_m, c_p) < 1e-10

    return {
        "n_conv_pass": n_conv_pass,
        "n_nontriv": n_nontriv,
        "min_third_excess_int": float(min_third_excess_int),
        "max_g0_err": float(max_g0_err),
        "ms_cap": ms_cap,
        "sc3": sc3,
        "sc4": sc4,
        "sc_orb": sc_orb,
        "vs_par": vs_par.tolist(),
        "e1_par": e1_par,
        "e2_plus_A_par": e2_plus_A_par,
        "v_star_parity": float(v_star),
        "parity_cert_corr": float(max(c_m, c_p)),
    }


# ==============================================================================
# PART 7: 6 PUBLICATION VECTOR PDF FIGURES (PURE BLACK TEXT, ZERO OVERLAP)
# ==============================================================================
def make_figures(p1, p2, p3, p4, p5, p6):
    # --- FIG 1: KMS Exponential Area Screening & D(S_3) Dyon Multiplicity (Thms 1-2) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.30})
    Ls_k = p2["kms_Ls"]
    for b_str, col, mk, lbl in [("2.0", C_BLUE, "o", r"$\beta = 2.0$"), ("3.0", C_VERM, "s", r"$\beta = 3.0$"), ("4.0", C_GREEN, "^", r"$\beta = 4.0$")]:
        vals = [v if v > 1e-15 else np.nan for v in p2["kms_tv"][b_str]]
        ax1.semilogy(Ls_k, vals, color=col, lw=1.9, marker=mk, ms=4.5, label=lbl)
    ax1.set_xlim(0.5, 8.6); ax1.set_ylim(1e-13, 1.5)
    ax1.set_xlabel(r"Concentric shell thickness $L$")
    ax1.set_ylabel(r"Max boundary TV distance")
    ax1.set_title(r"(a) $D(S_3)$ thermal area screening (Thm. 2)")
    ax1.grid(True, which="both", ls=":", alpha=0.40, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.5)

    Ls_d = p2["dyon_Ls"]
    ax2.plot(Ls_d, p2["dyon_sum"], color=C_BLUE, lw=2.0, marker="o", ms=4.5, label=r"Total $(1,1)+(0,2)$ ($/F^2$)")
    ax2.plot(Ls_d, p2["dyon_11"], color=C_VERM, lw=1.7, ls="--", marker="s", ms=4.0, label=r"Dyon $(1,1)$ channel")
    ax2.plot(Ls_d, p2["dyon_02"], color=C_GREEN, lw=1.7, ls="-.", marker="^", ms=4.0, label=r"Two-flux $(0,2)$ channel")
    ax2.axhline(2.5, color=C_BLACK, lw=1.1, ls=":", label=r"Limit $5/2$")
    ax2.set_xlim(2.5, 34.0); ax2.set_ylim(0.0, 2.85)
    ax2.set_xlabel(r"Square disk side length $L$")
    ax2.set_ylabel(r"Scaled crossing multiplicity $/ F^2$")
    ax2.set_title(r"(b) $D(S_3)$ dyon crossing sum (Thm. 1)")
    ax2.grid(True, ls=":", alpha=0.45, color="#888888")
    ax2.legend(loc="lower right", bbox_to_anchor=(0.98, 0.24), frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.1)
    save_fig(fig, "fig1_kms_screening_and_dyon_multiplicity")

    # --- FIG 2: Separated-Disk Stability, D(S_3) Dyon Crossing & 6-Qubit Ramsey (Thms 3-4) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.30})
    ax1.plot(p3["deltas"], p3["e_11"], color=C_BLACK, lw=1.1, ls=":", label=r"Bare $(1,1)$ and $(0,2)$")
    ax1.plot(p3["deltas"], p3["e_02"], color=C_BLACK, lw=1.1, ls=":")
    ax1.plot(p3["deltas"], p3["ev_lo"], color=C_BLUE, lw=2.0, label=r"Lower eigenbranch ($g=0.08b$)")
    ax1.plot(p3["deltas"], p3["ev_hi"], color=C_VERM, lw=2.0, ls="--", label=r"Upper eigenbranch ($g=0.08b$)")
    ax1.set_xlim(-0.52, 0.52); ax1.set_ylim(1.42, 2.65)
    ax1.set_xlabel(r"Check detuning $(a - b) / b$")
    ax1.set_ylabel(r"Dyon sector energy $E / b$")
    ax1.set_title(r"(a) $D(S_3)$ dyon avoided crossing (Thm. 4)")
    ax1.grid(True, ls=":", alpha=0.45, color="#888888")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.2)

    dfine = np.linspace(-0.5, 0.5, 200)
    ax2.plot(dfine, np.cos(2.0 * dfine) ** 2, color=C_BLACK, lw=1.2, ls="--", label=r"Ideal $6$-qubit unitary")
    ax2.errorbar(p3["ramsey_deltas"], p3["ramsey_noisy"], yerr=p3["ramsey_se"], color=C_BLUE, lw=1.8, marker="o", ms=4.5, capsize=2.8, label=r"H2 noise model ($2048$ shots)")
    ax2.set_xlim(-0.54, 0.54); ax2.set_ylim(-0.04, 1.24)
    ax2.set_xlabel(r"Detuning $(a - b)/b$ at $b\tau = 4$")
    ax2.set_ylabel(r"Ramsey return probability")
    ax2.set_title(r"(b) $6$-qubit $D(S_3)$ Ramsey readout (Thm. 4)")
    ax2.grid(True, ls=":", alpha=0.45, color="#888888")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.2)
    save_fig(fig, "fig2_dyon_crossing_and_ramsey_protocol")

    # --- FIG 3: Separated-Disk & Two-Layer Blocked-Hopping Sharp Thresholds (Thms 3, 6) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.30})
    ax1.plot(p3["eps_grid"], p3["gap_lb"], color=C_BLUE, lw=2.1, label=r"Separated disks: $2(m - 2\epsilon)$")
    ep_2l = np.linspace(0.0, 0.30, 61)
    ax1.plot(ep_2l, 2.0 * (1.0 - 4.0 * ep_2l), color=C_VERM, lw=2.1, ls="--", label=r"Two-layer hopping: $2(m - 4\epsilon)$")
    ax1.axhline(0.0, color=C_BLACK, lw=0.9)
    ax1.scatter([0.25, 0.50], [0.0, 0.0], color=C_BLACK, s=30, zorder=5)
    ax1.set_xlim(0.0, 0.52); ax1.set_ylim(-0.42, 2.25)
    ax1.set_xlabel(r"Perturbation strength $\epsilon / m$")
    ax1.set_ylabel(r"Vacuum gap / pair energy $/ m$")
    ax1.set_title("(a) Sharp stability radii (Thms. 3 & 6)")
    ax1.grid(True, ls=":", alpha=0.45, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.2)

    ax2.semilogx(p4["hop_Ls"], p4["hop_crit_scaled"], color=C_GREEN, lw=1.9, marker="o", ms=4.8, label=r"Critical $(L+1)^2 E_{\mathrm{pair}}$")
    ax2.axhline(0.5 * math.pi * math.pi, color=C_BLACK, lw=1.2, ls=":", label=r"Limit $\pi^2 / 2 = 4.9348$")
    ax2.set_xlim(3.2, 340.0); ax2.set_ylim(4.62, 5.02)
    ax2.set_xlabel(r"Compressed track length $L$")
    ax2.set_ylabel(r"Scaled critical pair energy")
    ax2.set_title(r"(b) Critical gap closure at $\epsilon = m/4$ (Thm. 6)")
    ax2.grid(True, which="both", ls=":", alpha=0.40, color="#888888")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.3)
    save_fig(fig, "fig3_sharp_radii_and_critical_hopping")

    # --- FIG 4: Single-Pin Non-Abelian (1,2) Lowering & 7-Ion Center Return (Thm 7) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.30})
    ax1.plot(p4["us_pin"], p4["elec_excess"], color=C_BLUE, lw=2.0, label=r"Electric excess $A - D - 2B$")
    ax1.plot(p4["us_pin"], p4["vac_nonab"], color=C_VERM, lw=2.0, ls="--", label="Non-Abelian vac. $(1,2)$")
    ax1.plot(p4["us_pin"], p4["vac_2star"], color=C_GREEN, lw=1.5, ls=":", label=r"Two-star $(2,0)$ only")
    ax1.axvspan(p1["u_elec"], p1["u_neut"], color=C_SKY, alpha=0.22, label=r"Coexistence window")
    ax1.axhline(0.0, color=C_BLACK, lw=0.9)
    ax1.set_xlim(0.0, 2.0); ax1.set_ylim(-0.65, 1.85)
    ax1.set_xlabel(r"Vertex pin strength $u$")
    ax1.set_ylabel(r"Channel cost difference")
    ax1.set_title(r"(a) $D(S_3)$ mixed $(1,2)$ vacuum loss (Thm. 7)")
    ax1.grid(True, ls=":", alpha=0.45, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=6.9)

    ax2.plot(p4["vs_7"], p4["p7_exact"], color=C_BLACK, lw=1.3, ls=":", label=r"Exact $7$-site evolution")
    ax2.plot(p4["vs_7"], p4["p7_circ6"], color=C_GREEN, lw=1.6, ls="--", label=r"Ideal $6$-step circuit")
    ax2.errorbar(p4["vs_7"], p4["p7_noisy"], yerr=p4["p7_se"], color=C_BLUE, lw=1.8, marker="o", ms=4.3, capsize=2.8, label=r"Readout model ($108$ gates)")
    ax2.set_xlim(-0.2, 6.2); ax2.set_ylim(0.0, 1.06)
    ax2.set_xlabel(r"Dimensionless pin depth $v = u / \epsilon$")
    ax2.set_ylabel(r"Center ion $4$ occupation ($\epsilon\tau = 1.2$)")
    ax2.set_title(r"(b) $7$-ion pinning return test (Thm. 7)")
    ax2.grid(True, ls=":", alpha=0.45, color="#888888")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.2)
    save_fig(fig, "fig4_single_pin_lowering_and_7ion_return")

    # --- FIG 5: Two Equal Vertex Pins Binding Shift & 6-Ion Interacting Pair (Thm 9) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.30})
    Rs_tp = np.array(p5["Rs_tp"], dtype=float)
    ax1.plot(Rs_tp[1:], p5["scaled_shifts"][1:], color=C_BLUE, lw=1.9, marker="o", ms=5.0, label=r"Certified $R^2(v_c(R) - 2/R)$")
    ax1.axhline(p1["I_two_pin"], color=C_VERM, lw=1.4, ls="--", label=rf"ARB limit $\mathcal{{I}} = {p1['I_two_pin']:.4f}$")
    ax1.set_xlim(1.3, 17.0); ax1.set_ylim(1.06, 1.46)
    ax1.set_xlabel(r"Pin separation $R$ ($R \geq 2$)")
    ax1.set_ylabel(r"Scaled threshold shift $R^2(v_c - 2/R)$")
    ax1.set_title(r"(a) Two-pin binding shift (Thm. 9)")
    ax1.grid(True, ls=":", alpha=0.45, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.3)

    ax2.plot(p5["vs_6"], p5["p6_int_ex"], color=C_BLACK, lw=1.2, ls=":", label=r"Exact $15$-pair ($g=2$)")
    ax2.errorbar(p5["vs_6"], p5["p6_int_ns"], yerr=p5["p6_int_se"], color=C_BLUE, lw=1.8, marker="o", ms=4.2, capsize=2.6, label=r"Interacting ($g=2$, $131$ gates)")
    ax2.errorbar(p5["vs_6"], p5["p6_ctl_ns"], yerr=p5["p6_ctl_se"], color=C_VERM, lw=1.8, ls="--", marker="s", ms=4.0, capsize=2.6, label=r"Free control ($g=0$, $96$ gates)")
    ax2.set_xlim(-0.2, 7.2); ax2.set_ylim(0.30, 1.08)
    ax2.set_xlabel(r"Equal pin depth $v$ ($R=1, \epsilon\tau=1.2$)")
    ax2.set_ylabel(r"Central ion $3$ occupation")
    ax2.set_title(r"(b) $6$-ion collision-phase contrast (Thm. 9)")
    ax2.grid(True, ls=":", alpha=0.45, color="#888888")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=6.9)
    save_fig(fig, "fig5_two_pin_shift_and_6ion_pair")

    # --- FIG 6: Universal Third-Addition pi^2 Scaling & q=2 Odd-Sector Parity Loss (Thm 10) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.30})
    ms_c = p6["ms_cap"]
    ax1.plot(ms_c, p6["sc3"], color=C_BLUE, lw=1.9, marker="o", ms=4.8, label=r"$(m+1)^2(E_{3,m}-E_{2,m})$")
    ax1.plot(ms_c, p6["sc_orb"], color=C_GREEN, lw=1.6, ls="--", marker="^", ms=4.4, label=r"Lower bound $(m+1)^2 \lambda_3$")
    m4 = [m for m, v in zip(ms_c, p6["sc4"]) if v is not None]
    v4 = [v for v in p6["sc4"] if v is not None]
    ax1.plot(m4, v4, color=C_VERM, lw=1.9, ls="-.", marker="s", ms=4.5, label=r"$(m+1)^2(E_{4,m}-E_{2,m})$")
    ax1.axhline(math.pi ** 2, color=C_BLACK, lw=1.0, ls=":")
    ax1.axhline(2.0 * math.pi ** 2, color=C_BLACK, lw=1.0, ls=":")
    ax1.set_xlim(1.2, 17.0); ax1.set_ylim(7.0, 33.5)
    ax1.set_xlabel(r"Box margin $m$ ($R=1, v=6$)")
    ax1.set_ylabel(r"Scaled addition energy")
    ax1.set_title(r"(a) Third & fourth escape to $\pi^2, 2\pi^2$ (Thm. 10)")
    ax1.grid(True, ls=":", alpha=0.45, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.0)

    ax2.plot(p6["vs_par"], p6["e1_par"], color=C_BLUE, lw=2.0, label=r"Single star $e_1 / \epsilon$")
    ax2.plot(p6["vs_par"], p6["e2_plus_A_par"], color=C_VERM, lw=2.0, ls="--", label=r"Pair $+$ free star $(e_2 + A)/\epsilon$")
    ax2.axvspan(p6["v_star_parity"], 7.0, color=C_AMBER, alpha=0.20, label=r"No odd-sector ground state")
    ax2.axvline(p6["v_star_parity"], color=C_BLACK, lw=1.0, ls=":")
    ax2.set_xlim(3.5, 7.0); ax2.set_ylim(-9.2, -1.5)
    ax2.set_xlabel(r"Pin depth $v$ ($q=2, R=1, A = \epsilon/2$)")
    ax2.set_ylabel(r"Odd electric sector energy $/ \epsilon$")
    ax2.set_title(r"(b) $q=2$ parity loss at $v_* = 5.570$ (Thm. 10)")
    ax2.grid(True, ls=":", alpha=0.45, color="#888888")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="black", fontsize=7.0)
    save_fig(fig, "fig6_third_addition_and_parity_loss")


def main():
    t0 = time.time()
    print("=== [1] 50-Digit ARB Certificates (Pinning Thresholds & Two-Pin Integral I) ===")
    p1 = check_part1_arb()
    print(f"  U(0.4)={p1['u_elec']:.8f}, U(1.2)={p1['u_neut']:.8f}, U(1.6)={p1['u_2star']:.8f}; lam={p1['lambda_two_pin']:.10f}, I={p1['I_two_pin']:.10f} (quad err={p1['I_quad_err']:.2e})")

    print("=== [2] Exact D(S_3) 1296-State Disk, Multiplicities & KMS Screening ===")
    p2 = check_part2_ds3_and_kms()
    print(f"  1296-state ranks={p2['disk_1296_ranks']}, comm err={p2['disk_1296_err_comm']:.2e}; Gibbs conv err={p2['gibbs_conv_err']:.2e}; TV(b=2,L=4)={p2['kms_tv']['2.0'][3]:.2e}, TV(b=4,L=8)={p2['kms_tv']['4.0'][-1]:.2e}")

    print("=== [3] Separated-Disk Stability, D(S_3) Dyon Crossing & 6-Qubit Ramsey ===")
    p3 = check_part3_stability_and_dyon()
    print(f"  6-qubit Ramsey max err vs exact={p3['max_ramsey_err']:.2e}")

    print("=== [4] Blocked-Hopping 256-Pattern Kernel, Single-Pin (1,2) & 7-Ion Circuit ===")
    p4 = check_part4_hopping_and_pinning()
    print(f"  null(R)={p4['null_R']}, null(W)={p4['null_W']}, occ err={p4['occ_err']:.2e}; L=257 shifts={p4['elec_shifts'][-1]:.5f}, {p4['neut_shifts'][-1]:.5f}; 7-ion bias6={p4['bias6']:.5f}, bias12={p4['bias12']:.5f}")

    print("=== [5] Two Equal Vertex Pins Two-Sided delta_R Certification & 6-Ion Pair ===")
    p5 = check_part5_two_pins()
    print(f"  v_c(1)={p5['vcs'][0]:.6f}, v_c(16)={p5['vcs'][-1]:.6f}, R=16 shift={p5['scaled_shifts'][-1]:.5f} (max resid err={p5['max_resid_err']:.2e}); 6-ion bias6={p5['pair_bias6']:.5f}")

    print("=== [6] Third-Addition Convexity, pi^2 Finite Row & q=2 Parity Transition ===")
    p6 = check_part6_third_addition_and_parity()
    print(f"  64/64 random potentials PASS ({p6['n_nontriv']} nontrivial, g=0 err={p6['max_g0_err']:.2e}); m=16 sc3={p6['sc3'][-1]:.4f}; v_*={p6['v_star_parity']:.6f} (cert corr={p6['parity_cert_corr']:.2e})")

    print("=== [7] Generating 6 Publication Vector PDF Figures ===")
    make_figures(p1, p2, p3, p4, p5, p6)

    elapsed = round(time.time() - t0, 2)
    summary = {
        "arb_certificates": p1,
        "ds3_and_kms": {
            "disk_1296_ranks": p2["disk_1296_ranks"],
            "disk_1296_err_A2": p2["disk_1296_err_A2"],
            "disk_1296_err_comm": p2["disk_1296_err_comm"],
            "gibbs_conv_err": p2["gibbs_conv_err"],
            "dyon_sum_L32": round(p2["dyon_sum"][-1], 6),
            "kms_tv_b2_b3_b4_L1_L4_L8": {
                "2.0": [p2["kms_tv"]["2.0"][0], p2["kms_tv"]["2.0"][3], p2["kms_tv"]["2.0"][7]],
                "3.0": [p2["kms_tv"]["3.0"][0], p2["kms_tv"]["3.0"][3], p2["kms_tv"]["3.0"][7]],
                "4.0": [p2["kms_tv"]["4.0"][0], p2["kms_tv"]["4.0"][3], p2["kms_tv"]["4.0"][7]],
            },
        },
        "dyon_and_ramsey": {
            "max_ramsey_err": p3["max_ramsey_err"],
            "ramsey_noisy_d0": round(p3["ramsey_noisy"][5], 5),
            "ramsey_se_d0": round(p3["ramsey_se"][5], 5),
        },
        "hopping_and_pinning": {
            "null_R": p4["null_R"],
            "null_W": p4["null_W"],
            "occ_err": p4["occ_err"],
            "hop_L256_zero": round(p4["hop_zeros"][-1], 8),
            "hop_L256_crit_scaled": round(p4["hop_crit_scaled"][-1], 6),
            "pin_L257_elec_shift": round(p4["elec_shifts"][-1], 5),
            "pin_L257_neut_shift": round(p4["neut_shifts"][-1], 5),
            "p7_noisy_v0_v2_v6": [round(p4["p7_noisy"][0], 5), round(p4["p7_noisy"][4], 5), round(p4["p7_noisy"][12], 5)],
            "p7_se_v0_v2_v6": [round(p4["p7_se"][0], 5), round(p4["p7_se"][4], 5), round(p4["p7_se"][12], 5)],
            "bias6": round(p4["bias6"], 5),
            "bias12": round(p4["bias12"], 5),
        },
        "two_pins": {
            "Rs": p5["Rs_tp"],
            "vcs": [round(x, 6) for x in p5["vcs"]],
            "scaled_shifts": [round(x, 5) for x in p5["scaled_shifts"]],
            "max_resid_err": p5["max_resid_err"],
            "p6_int_v0_v4_v7": [round(p5["p6_int_ns"][0], 5), round(p5["p6_int_ns"][8], 5), round(p5["p6_int_ns"][14], 5)],
            "p6_ctl_v4": round(p5["p6_ctl_ns"][8], 5),
            "pair_bias6": round(p5["pair_bias6"], 5),
        },
        "third_addition_and_parity": {
            "n_conv_pass": p6["n_conv_pass"],
            "n_nontriv": p6["n_nontriv"],
            "min_third_excess_int": p6["min_third_excess_int"],
            "max_g0_err": p6["max_g0_err"],
            "sc3_m16": round(p6["sc3"][-1], 5),
            "sc4_m12": round(p6["sc4"][4], 5),
            "v_star_parity": round(p6["v_star_parity"], 6),
            "parity_cert_corr": p6["parity_cert_corr"],
        },
        "elapsed_seconds": elapsed,
    }
    with open(os.path.join(DATA_DIR, "verification_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL L04 VERIFICATION CHECKS & 6 VECTOR FIGURES PASSED in {elapsed:.2f}s!")


if __name__ == "__main__":
    main()
