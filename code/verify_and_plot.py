"""Independent numerical verification and publication-grade vector PDF figure generation
for 'A sharp critical Lieb-Thirring inequality with a winding correction on a magnetic ring'.

Independently checks:
  1) Half-flux & quarter-flux random scalar/matrix configurations (Theorems 1.1-1.2, Corollaries 1.3 & 2.3);
  2) All nonintegral fluxes a in (0, 1/2] including c = cos(2*pi*a) in [-1, 2/3] and c > 2/3
     (Theorems 1.4-1.7, Propositions 2.1, 2.2, 3.1, 5.2, 5.3);
  3) Ten-site ordered-sum reversal witness (Proposition 5.2);
  4) Plane-wave Fourier diagonalization for the proposed rotating 6Li optical-ring spectroscopy
     (width scan, flux scan, seven-mode negative-eigenvalue verification, and compact semicircle scan).
Generates 8 publication-grade vector PDF figures (Sections 2-6) with pure black typography (>=7.5 pt rendered).
"""
import json
import math
import pathlib
import numpy as np
from scipy import optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12.2,
        "axes.labelsize": 12.6,
        "axes.titlesize": 12.6,
        "legend.fontsize": 10.8,
        "xtick.labelsize": 11.4,
        "ytick.labelsize": 11.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })


def W_c(u, c):
    """Dimensionless sharp weight W_c(u) = 2u (cosh u - c) / sinh u on unit circle L = 1."""
    if u < 1e-7:
        return 2.0 * (1.0 - c) + u * u * (2.0 + c) / 3.0
    if u > 40.0:
        return 2.0 * u
    return 2.0 * u * (math.cosh(u) - c) / math.sinh(u)


def K_c_inv(m, c):
    """Inverse of W_c(u) = m for m > 2(1-c), else 0 (valid for c <= 0 where W_c strictly increases)."""
    thresh = 2.0 * (1.0 - c)
    if m <= thresh:
        return 0.0
    hi = max(1.0, m)
    while W_c(hi, c) < m:
        hi *= 2.0
    return optimize.brentq(lambda u: W_c(u, c) - m, 1e-12, hi, xtol=1e-13)


def G_matrix(xs, u, a):
    """Free Green function matrix G_u(x_i - x_j) on unit circle L=1 with twist z = exp(2*pi*i*a)."""
    theta = 2.0 * math.pi * a
    z = complex(math.cos(theta), math.sin(theta))
    c = math.cos(theta)
    n = len(xs)
    G = np.zeros((n, n), dtype=complex)
    if u < 1e-8:
        for i in range(n):
            for j in range(n):
                diff = xs[i] - xs[j]
                if diff >= 0.0:
                    G[i, j] = ((1.0 - diff) + z * diff) / (2.0 * (1.0 - c))
                else:
                    d = -diff
                    G[i, j] = (((1.0 - d) + z * d) / (2.0 * (1.0 - c))).conjugate()
        return G
    for i in range(n):
        for j in range(n):
            diff = xs[i] - xs[j]
            d = diff if diff >= 0.0 else -diff
            if u > 40.0:
                val = (math.exp(-u * d) + z * math.exp(-u * (1.0 - d))) / (2.0 * u)
            else:
                val = (math.sinh(u * (1.0 - d)) + z * math.sinh(u * d)) / (2.0 * u * (math.cosh(u) - c))
            G[i, j] = val if diff >= 0.0 else val.conjugate()
    return G


def find_point_momenta(xs, gram, a):
    """Find all strictly negative bound-state momenta kappa_j > 0 (on unit circle L=1)."""
    M0 = gram * G_matrix(xs, 0.0, a)
    M0 = 0.5 * (M0 + M0.conj().T)
    e0 = np.sort(np.linalg.eigvalsh(M0))[::-1]
    N_neg = int(np.sum(e0 > 1.0 + 1e-11))
    if N_neg == 0:
        return np.array([])
    M_tot = float(np.real(np.trace(gram)))
    u_hi = max(2.0, M_tot + 5.0)

    def nth_eval(u, idx):
        Mu = gram * G_matrix(xs, u, a)
        Mu = 0.5 * (Mu + Mu.conj().T)
        ev = np.sort(np.linalg.eigvalsh(Mu))[::-1]
        return float(ev[idx])

    qs = []
    for idx in range(N_neg):
        hi = u_hi
        while nth_eval(hi, idx) >= 1.0:
            hi *= 2.0
        q = optimize.brentq(lambda u: nth_eval(u, idx) - 1.0, 0.0, hi, xtol=1e-12, rtol=1e-12)
        qs.append(q)
    return np.array(qs)


def verify_point_theorems():
    """Verify Theorems 1.1-1.7, Corollaries 1.3 & 2.3, and Proposition 5.2."""
    rng = np.random.default_rng(20261224)

    # 1. Antipodal half-flux scalar test (masses 7 and 11 on L=1)
    gram_scalar_7_11 = np.array([[7.0, math.sqrt(77.0)], [math.sqrt(77.0), 11.0]])
    xs_anti = np.array([0.0, 0.5])
    qs_anti = find_point_momenta(xs_anti, gram_scalar_7_11, 0.5)
    assert len(qs_anti) == 2
    cost_anti = sum(W_c(q, -1.0) for q in qs_anti)
    assert abs(cost_anti - 18.0) < 1e-10

    seps = np.linspace(0.01, 0.5, 60)
    sep_q1, sep_q2, sep_w = [], [], []
    for d in seps:
        qs = find_point_momenta(np.array([0.0, d]), gram_scalar_7_11, 0.5)
        sep_q1.append(qs[0])
        sep_q2.append(qs[1] if len(qs) > 1 else np.nan)
        sep_w.append(sum(W_c(q, -1.0) for q in qs))

    # 2. Random tests across half flux, quarter flux, intermediate c <= 2/3, and general fluxes
    max_frac_half = 0.0
    max_frac_quarter = 0.0
    max_frac_c_le_23 = 0.0
    max_frac_low_lin = 0.0
    max_frac_3site = 0.0
    max_frac_semi = 0.0
    rand_half_pts = []
    rand_qtr_pts = []
    rand_flux_pts = []

    for trial in range(120):
        k_sites = int(rng.integers(2, 7))
        xs = rng.uniform(0.0, 1.0, k_sites)
        V = rng.normal(size=(k_sites, 3)) + 1j * rng.normal(size=(k_sites, 3))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        ms = rng.uniform(0.5, 8.0, k_sites)
        gram = (V * np.sqrt(ms)[:, None]) @ (V * np.sqrt(ms)[:, None]).conj().T
        M = float(np.sum(ms))
        qs = find_point_momenta(xs, gram, 0.5)
        if len(qs) > 0:
            frac = sum(W_c(q, -1.0) for q in qs) / M
            max_frac_half = max(max_frac_half, frac)
            assert frac <= 1.0 + 1e-9
            assert float(np.sum(qs)) <= K_c_inv(M, -1.0) + 1e-8
            assert np.sum(qs * qs) <= K_c_inv(M - 4.0 * (len(qs) - 1), -1.0) ** 2 + 1e-8
            if M <= 32.0:
                rand_half_pts.append((M, float(np.sum(qs))))

        Vr = rng.normal(size=(k_sites, 3))
        Vr /= np.linalg.norm(Vr, axis=1, keepdims=True)
        gram_r = (Vr * np.sqrt(ms)[:, None]) @ (Vr * np.sqrt(ms)[:, None]).T
        qs_q = find_point_momenta(xs, gram_r, 0.25)
        if len(qs_q) > 0:
            frac_q = sum(W_c(q, 0.0) for q in qs_q) / M
            max_frac_quarter = max(max_frac_quarter, frac_q)
            assert frac_q <= 1.0 + 1e-9
            if M <= 32.0:
                rand_qtr_pts.append((M, float(np.sum(qs_q))))

        a = float(rng.uniform(0.02, 0.49))
        th = 2.0 * math.pi * a
        c = math.cos(th)
        ka = 1.0 if c <= 0.0 else 1.0 / math.sin(th)
        qs_g = find_point_momenta(xs, gram_r, a)
        if len(qs_g) > 0:
            lin_frac = float(np.sum(qs_g)) / (0.5 * ka * M)
            max_frac_low_lin = max(max_frac_low_lin, lin_frac)
            assert lin_frac <= 1.0 + 1e-9
            rand_flux_pts.append((a, float(np.sum(qs_g)) / M))
            if c <= 2.0 / 3.0:
                wc_frac = sum(W_c(q, c) for q in qs_g) / M
                max_frac_c_le_23 = max(max_frac_c_le_23, wc_frac)
                assert wc_frac <= 1.0 + 1e-9

    # Deep low-flux 3-site (Theorem 1.6) and semicircle (Theorem 1.7) with L*kappa_1 > 5.5
    for trial in range(60):
        a = float(rng.uniform(0.01, 0.13))
        c = math.cos(2.0 * math.pi * a)
        xs3 = rng.uniform(0.0, 1.0, 3)
        V3 = rng.normal(size=(3, 2)); V3 /= np.linalg.norm(V3, axis=1, keepdims=True)
        ms3 = rng.uniform(12.0, 26.0, 3)
        g3 = (V3 * np.sqrt(ms3)[:, None]) @ (V3 * np.sqrt(ms3)[:, None]).T
        q3 = find_point_momenta(xs3, g3, a)
        assert len(q3) > 0 and q3[0] > 5.5
        f3 = sum(W_c(q, c) for q in q3) / float(np.sum(ms3))
        max_frac_3site = max(max_frac_3site, f3)
        assert f3 <= 1.0 + 1e-9

        xs6 = rng.uniform(0.0, 0.5, 6)
        V6 = rng.normal(size=(6, 3)); V6 /= np.linalg.norm(V6, axis=1, keepdims=True)
        ms6 = rng.uniform(8.0, 20.0, 6)
        g6 = (V6 * np.sqrt(ms6)[:, None]) @ (V6 * np.sqrt(ms6)[:, None]).T
        q6 = find_point_momenta(xs6, g6, a)
        assert len(q6) > 0 and q6[0] > 5.5
        f6 = sum(W_c(q, c) for q in q6) / float(np.sum(ms6))
        max_frac_semi = max(max_frac_semi, f6)
        assert f6 <= 1.0 + 1e-9

    # 3. Proposition 5.2 reversal witness at 10 equally spaced sites
    U0, delta0, eta0, a_rev = 11.5, 0.002, 0.000015, 1e-4
    w0_U = 2.0 * U0 * math.tanh(U0 / 2.0)
    idx10 = np.arange(10)
    P_m2 = np.cos(4.0 * math.pi * (idx10[:, None] - idx10[None, :]) / 10.0) / 5.0
    d10 = ((idx10[:, None] - idx10[None, :]) % 10) / 10.0
    F0_U = np.cosh(U0 * (0.5 - d10)) / math.cosh(U0 / 2.0)
    B_rev = w0_U * (np.eye(10) + delta0 - eta0 * P_m2) / F0_U
    B_rev = 0.5 * (B_rev + B_rev.T)
    min_eig_B = float(np.min(np.linalg.eigvalsh(B_rev)))
    assert min_eig_B > 8.0
    xs10 = idx10 / 10.0
    q_rev = find_point_momenta(xs10, B_rev, a_rev)
    c_rev = math.cos(2.0 * math.pi * a_rev)

    def S8_at(u):
        T = B_rev * G_matrix(xs10, u, a_rev) * W_c(u, c_rev)
        T = 0.5 * (T + T.conj().T)
        ev = np.sort(np.linalg.eigvalsh(T))[::-1]
        return float(np.sum(ev[:8]))

    u_rev_grid = np.linspace(q_rev[8] - 0.00004, q_rev[7] + 0.00004, 41)
    s8_curve = np.array([S8_at(float(u)) for u in u_rev_grid])
    s8_q8 = S8_at(float(q_rev[7]))
    s8_q9 = S8_at(float(q_rev[8]))
    s8_diff = s8_q9 - s8_q8
    total_def_rev = float(np.trace(B_rev)) - sum(W_c(q, c_rev) for q in q_rev)
    assert s8_diff < -1e-9 and total_def_rev > 0.02

    rev_plot = (q_rev, u_rev_grid, s8_curve, s8_q8, s8_q9)
    return {
        "antipodal_7_11_momenta": [round(float(x), 8) for x in qs_anti],
        "antipodal_7_11_cost": round(cost_anti, 10),
        "max_frac_half": round(max_frac_half, 8),
        "max_frac_quarter": round(max_frac_quarter, 8),
        "max_frac_c_le_23": round(max_frac_c_le_23, 8),
        "max_frac_low_lin": round(max_frac_low_lin, 8),
        "max_frac_3site_deep": round(max_frac_3site, 8),
        "max_frac_semicircle_deep": round(max_frac_semi, 8),
        "prop14_min_eig_B": round(min_eig_B, 5),
        "prop14_q8": round(float(q_rev[7]), 11),
        "prop14_q9": round(float(q_rev[8]), 11),
        "prop14_S8_diff": float(f"{s8_diff:.6e}"),
        "prop14_total_deficit": round(total_def_rev, 8),
    }, (seps, sep_q1, sep_q2, sep_w, rand_half_pts, rand_qtr_pts, rand_flux_pts, rev_plot)


def solve_gaussian_ring(a, sigma_um, m1=7.0, m2=11.0, R0_um=4.0, P=64):
    """Exact plane-wave matrix diagonalization for two antipodal wrapped Gaussians on a 6Li ring."""
    D = 840.18
    L = 2.0 * math.pi * R0_um
    f_L = D / (L * L)
    ns = np.arange(-P, P + 1)
    diff = ns[:, None] - ns[None, :]
    H = np.diag((2.0 * math.pi * (ns + a)) ** 2).astype(float)
    gauss = np.exp(-2.0 * (math.pi ** 2) * (diff ** 2) * ((sigma_um / L) ** 2))
    alt = np.where(diff % 2 == 0, 1.0, -1.0)
    H -= gauss * (m1 + m2 * alt)
    evals = np.linalg.eigvalsh(H)
    return evals[:4] * f_L, evals[:4]


def solve_semicircle_cos4(a, b_um, m1=20.0, m2=14.0, sep=0.35, R0_um=4.0, P=100):
    """Exact plane-wave diagonalization for two cos^4 compact wells on one semicircle."""
    D = 840.18
    L = 2.0 * math.pi * R0_um
    f_L = D / (L * L)
    ns = np.arange(-P, P + 1)
    k = ns[:, None] - ns[None, :]
    t = 2.0 * k * (b_um / L)
    p_hat = (np.sinc(t) + (2.0 / 3.0) * (np.sinc(t - 1.0) + np.sinc(t + 1.0))
             + (1.0 / 6.0) * (np.sinc(t - 2.0) + np.sinc(t + 2.0)))
    H = np.diag((2.0 * math.pi * (ns + a)) ** 2).astype(complex)
    H -= (m1 + m2 * np.exp(-2j * math.pi * sep * k)) * p_hat
    evals = np.linalg.eigvalsh(H)
    return evals[:4] * f_L, evals[:4]


def verify_spectroscopy():
    """Verify the 6Li rotating-ring spectroscopy predictions."""
    D = 840.18
    R0 = 4.0
    L = 2.0 * math.pi * R0
    f_L = D / (L * L)

    conv = {}
    for P in (12, 24, 48, 120):
        ev_hz, _ = solve_gaussian_ring(0.5, 0.55, P=P)
        conv[str(P)] = [round(float(x), 6) for x in ev_hz[:3]]

    grid_a = np.linspace(0.25, 0.50, 26)
    grid_s = np.linspace(0.16, 1.12, 25)
    for a_chk in grid_a:
        for s_chk in grid_s:
            ev7, _ = solve_gaussian_ring(float(a_chk), float(s_chk), P=3)
            assert ev7[0] < 0.0 and ev7[1] < 0.0

    sigmas = np.linspace(0.16, 1.12, 33)
    w_y1, w_y2, w_F, w_unw = [], [], [], []
    for sig in sigmas:
        ev_hz, ev_dim = solve_gaussian_ring(0.5, sig, P=64)
        y1, y2 = -ev_hz[0], -ev_hz[1]
        q1, q2 = math.sqrt(-ev_dim[0]), math.sqrt(-ev_dim[1])
        w_y1.append(y1); w_y2.append(y2)
        w_F.append((W_c(q1, -1.0) + W_c(q2, -1.0)) / 18.0)
        w_unw.append(2.0 * (q1 + q2) / 18.0)

    ev_nom, ev_nom_d = solve_gaussian_ring(0.5, 0.55, P=80)
    q1n, q2n = math.sqrt(-ev_nom_d[0]), math.sqrt(-ev_nom_d[1])
    F_nom = (W_c(q1n, -1.0) + W_c(q2n, -1.0)) / 18.0
    U_nom = 2.0 * (q1n + q2n) / 18.0

    ascan = np.linspace(0.25, 0.50, 51)
    f_F, f_U, f_y1, f_y2 = [], [], [], []
    flux_table = {}
    for a in ascan:
        c = math.cos(2.0 * math.pi * a)
        ev_hz, ev_dim = solve_gaussian_ring(a, 0.55, P=64)
        q1, q2 = math.sqrt(-ev_dim[0]), math.sqrt(-ev_dim[1])
        f_y1.append(-float(ev_hz[0])); f_y2.append(-float(ev_hz[1]))
        f_F.append((W_c(q1, c) + W_c(q2, c)) / 18.0)
        f_U.append(2.0 * (q1 + q2) / 18.0)
    for a_lbl, a_val in [("1/4", 0.25), ("3/8", 0.375), ("1/2", 0.50)]:
        c = math.cos(2.0 * math.pi * a_val)
        ev_hz, ev_dim = solve_gaussian_ring(a_val, 0.55, P=80)
        q1, q2 = math.sqrt(-ev_dim[0]), math.sqrt(-ev_dim[1])
        flux_table[a_lbl] = {
            "rot_Hz": round(2.0 * a_val * D / (R0 * R0), 3),
            "y1_Hz": round(float(-ev_hz[0]), 2),
            "y2_Hz": round(float(-ev_hz[1]), 2),
            "F_weighted": round((W_c(q1, c) + W_c(q2, c)) / 18.0, 4),
            "F_unweighted": round(2.0 * (q1 + q2) / 18.0, 4),
        }

    c08 = math.cos(2.0 * math.pi * 0.08)
    semi_table = {}
    bs = np.linspace(1.10, 1.80, 29)
    semi_y1, semi_y2, semi_F12 = [], [], []
    for b_um in bs:
        ev_hz, ev_dim = solve_semicircle_cos4(0.08, b_um, P=96)
        q1, q2 = math.sqrt(-ev_dim[0]), math.sqrt(-ev_dim[1])
        semi_y1.append(-ev_hz[0]); semi_y2.append(-ev_hz[1])
        semi_F12.append((W_c(q1, c08) + W_c(q2, c08)) / 34.0)
    for b_um in (1.10, 1.50, 1.80):
        ev_hz, ev_dim = solve_semicircle_cos4(0.08, b_um, P=110)
        q1, q2 = math.sqrt(-ev_dim[0]), math.sqrt(-ev_dim[1])
        semi_table[f"{b_um:.2f}"] = {
            "y1_Hz": round(float(-ev_hz[0]), 2),
            "y2_Hz": round(float(-ev_hz[1]), 2),
            "q1": round(q1, 4),
            "q2": round(q2, 4),
            "F_exact12": round((W_c(q1, c08) + W_c(q2, c08)) / 34.0, 4),
        }

    return {
        "f_L_Hz": round(f_L, 5),
        "seven_mode_two_neg_grid": "26x25 (650 points on [0.25,0.50]x[0.16,1.12] um)",
        "convergence_sigma055": conv,
        "nominal_sigma055": {"y1_Hz": round(float(-ev_nom[0]), 4), "y2_Hz": round(float(-ev_nom[1]), 4),
                             "F_weighted": round(F_nom, 4), "F_unweighted": round(U_nom, 4)},
        "flux_scan_table": flux_table,
        "semicircle_a008_table": semi_table,
    }, (sigmas, w_y1, w_y2, w_F, w_unw, ascan, f_F, f_U, f_y1, f_y2, bs, semi_y1, semi_y2, semi_F12)


def p_curv(x, u):
    """Curvature kernel p(x) = h''(x) = 2u (ux coth(ux) - 1) / sinh^2(ux)."""
    x = np.asarray(x, dtype=float)
    z = u * x
    out = np.empty_like(z)
    small = z < 1e-4
    zs = z[small]
    out[small] = (2.0 * u / 3.0) * (1.0 - (zs ** 2) / 5.0 + (2.0 / 63.0) * (zs ** 4))
    zl = z[~small]
    out[~small] = 2.0 * u * (zl / np.tanh(zl) - 1.0) / (np.sinh(zl) ** 2)
    return out


def make_figures(fig_dir, pt_data, sp_data):
    seps, sep_q1, sep_q2, sep_w, rand_half, rand_qtr, rand_flux, rev_plot = pt_data
    sigmas, w_y1, w_y2, w_F, w_unw, ascan, f_F, f_U, f_y1, f_y2, bs, semi_y1, semi_y2, semi_F12 = sp_data

    # ------------------------------------------------------------------
    # Fig 1 (Sec 2.1): Normalized twisted Green kernel |F_u(d)| & winding weights W_c(u)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
    d_grid = np.linspace(0.0, 1.0, 400)
    u0 = 3.0
    for c_val, col, ls, lbl in [
        (-1.0, "#1a365d", "-", r"$c=-1$ (half flux)"),
        (0.0, "#2b6cb0", "--", r"$c=0$ (quarter flux)"),
        (2.0 / 3.0, "#2f855a", "-.", r"$c=2/3$ (threshold)"),
        (0.90, "#c53030", ":", r"$c=0.90$ (low flux)"),
    ]:
        th = math.acos(c_val)
        z = complex(math.cos(th), math.sin(th))
        F = (np.sinh(u0 * (1.0 - d_grid)) + z * np.sinh(u0 * d_grid)) / math.sinh(u0)
        ax1.plot(d_grid, np.abs(F), color=col, ls=ls, lw=1.9, label=lbl)
    ax1.axvline(0.5, color="#718096", ls=":", lw=1.0)
    ax1.set_xlabel(r"Arc distance $d/L$ along $\mathbb{T}_L$")
    ax1.set_ylabel(r"Kernel modulus $|G_t(d)/G_t(0)|$")
    ax1.set_title(r"(a) Twisted Green modulus ($Lt=3$)")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.08)
    ax1.legend(loc="upper center", frameon=True, framealpha=0.93, fontsize=10.4)
    ax1.grid(alpha=0.22)

    u_grid = np.linspace(0.0, 4.5, 300)
    ax2.plot(u_grid, 2.0 * u_grid, ":", color="#4a5568", lw=1.4, label=r"Line weight $2u$")
    ax2.plot(u_grid, [W_c(u, -1.0) for u in u_grid], "-", color="#1a365d", lw=1.9, label=r"$W_{-1}(u)=w_{L/2}$")
    ax2.plot(u_grid, [W_c(u, 0.0) for u in u_grid], "--", color="#2b6cb0", lw=1.8, label=r"$W_0(u)=w_L$")
    c_hi = 0.85
    th_hi = math.acos(c_hi)
    u_star = math.acosh(1.0 / c_hi)
    ax2.plot(u_grid, [W_c(u, c_hi) for u in u_grid], "-.", color="#c53030", lw=1.9, label=r"$W_{0.85}(u)$")
    ax2.plot(u_grid, 2.0 * math.sin(th_hi) * u_grid, "-", color="#c53030", lw=1.0, alpha=0.55)
    ax2.scatter([u_star], [W_c(u_star, c_hi)], s=48, color="#c53030", zorder=5)
    ax2.annotate(r"Tangent $Lt_*$", xy=(u_star, W_c(u_star, c_hi)), xytext=(1.35, 0.85),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1.1), fontsize=10.8, color="black")
    ax2.set_xlabel(r"Dimensionless momentum $u = Lt$")
    ax2.set_ylabel(r"Winding weight $LW_c(u/L)$")
    ax2.set_title(r"(b) Winding weights and low-flux tangent")
    ax2.set_xlim(0.0, 4.5)
    ax2.set_ylim(0.0, 9.6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=10.4)
    ax2.grid(alpha=0.22)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig1_ring_green.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_ring_green.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2 (Sec 2.2): Sharp fixed-mass envelopes (Thm 1.2) + antipodal saturation (Thm 1.1)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
    Ms = np.linspace(0.0, 32.0, 200)
    k_half = [K_c_inv(m, -1.0) for m in Ms]
    k_qtr = [K_c_inv(m, 0.0) for m in Ms]
    ax1.plot(Ms, 0.5 * Ms, ":", color="#4a5568", lw=1.4, label=r"Line bound $ML/2$")
    ax1.plot(Ms, k_qtr, "--", color="#2b6cb0", lw=1.9, label=r"Quarter flux $K_L(M)$")
    ax1.plot(Ms, k_half, "-", color="#1a365d", lw=2.0, label=r"Half flux $K_{L/2}(M)$")
    if rand_half:
        rh = np.array(rand_half)
        ax1.scatter(rh[:, 0], rh[:, 1], s=14, color="#c53030", alpha=0.65, label=r"Random matrices ($a=1/2$)")
    if rand_qtr:
        rq = np.array(rand_qtr)
        ax1.scatter(rq[:, 0], rq[:, 1], s=12, marker="^", color="#2f855a", alpha=0.55, label=r"Random matrices ($a=1/4$)")
    ax1.set_xlabel(r"Dimensionless trace mass $ML$")
    ax1.set_ylabel(r"Half-moment sum $\sum_j L\kappa_j$")
    ax1.set_title(r"(a) Sharp fixed-mass envelopes (Theorem 1.2)")
    ax1.set_xlim(0, 32)
    ax1.set_ylim(0, 17.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=10.2)
    ax1.grid(alpha=0.22)

    ax2.axhline(18.0, color="#4a5568", ls=":", lw=1.4, label=r"Mass budget $ML=18$")
    ax2.plot(seps, sep_w, "-", color="#1a365d", lw=2.0, label=r"Total $\sum_j w_{L/2}(\kappa_j)$")
    w1_only = [W_c(q, -1.0) for q in sep_q1]
    ax2.plot(seps, w1_only, "--", color="#c53030", lw=1.8, label=r"Ground $w_{L/2}(\kappa_1)$")
    ax2.scatter([0.5], [18.0], s=55, color="#1a365d", zorder=5)
    ax2.set_xlabel(r"Separation $d/L$ between masses $7$ and $11$")
    ax2.set_ylabel(r"Winding-corrected cost")
    ax2.set_title(r"(b) Antipodal saturation at $a=1/2$ (Theorem 1.1)")
    ax2.set_xlim(0.0, 0.52)
    ax2.set_ylim(5.0, 19.2)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=10.5)
    ax2.grid(alpha=0.22)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig2_envelopes.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_envelopes.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3 (Sec 3): Curvature kernel p(x) & Fourier coefficient threshold c=2/3 (Thm 1.4 / Prop 3.1)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
    x_grid = np.linspace(0.0, 1.0, 300)
    for u_val, col, ls in [(2.0, "#2b6cb0", "--"), (5.5, "#1a365d", "-"), (12.0, "#c53030", "-.")]:
        px = p_curv(x_grid, u_val)
        ax1.plot(x_grid, px / (2.0 * u_val / 3.0), color=col, ls=ls, lw=1.9, label=rf"$u={u_val:g}$")
    ax1.fill_between(x_grid[x_grid <= 0.45], 0.0, 0.25, color="#ecc94b", alpha=0.35, label=r"Layer slice $\mathbf{1}_{|x|\leq r}$")
    ax1.set_xlabel(r"Coordinate $x \in [0,1]$")
    ax1.set_ylabel(r"Normalized curvature $p(x)/p(0)$")
    ax1.set_title(r"(a) Decreasing curvature kernel (eq. (3.3))")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.08)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=10.5)
    ax1.grid(alpha=0.22)

    # Exact quadrature of q^2 \hat{A}_2(c, u) for n=2 (q=4*pi, eps=+1)
    xq = np.linspace(0.0, 1.0, 2001)
    q2 = 4.0 * math.pi
    c_grid = np.linspace(0.0, 1.0, 100)
    for u_val, col, ls in [(3.0, "#2f855a", ":"), (5.5, "#2b6cb0", "--"), (12.0, "#1a365d", "-"), (30.0, "#c53030", "-.")]:
        px = p_curv(xq, u_val)
        I_term = float(np.trapezoid(px * (1.0 - np.cos(q2 * xq)), xq))
        m_hi = xq >= 0.5
        m_lo = xq <= 0.5
        B_term = (float(np.trapezoid(px[m_hi] * (1.0 - np.cos(0.5 * q2 * xq[m_hi])), xq[m_hi]))
                  + float(np.trapezoid(px[m_lo] * (np.cos(q2 * xq[m_lo]) - np.cos(0.5 * q2 * xq[m_lo])), xq[m_lo])))
        vals = I_term + 2.0 * c_grid * B_term
        ax2.plot(c_grid, vals, color=col, ls=ls, lw=1.9, label=rf"$u={u_val:g}$")
    ax2.axhline(0.0, color="black", lw=1.0)
    ax2.axvline(2.0 / 3.0, color="#4a5568", ls="--", lw=1.2)
    ax2.text(0.685, 0.22, r"$c=2/3$", fontsize=11.0, color="black")
    ax2.set_xlabel(r"Flux cosine $c = \cos\theta$")
    ax2.set_ylabel(r"Periodic mode $q^2\widehat{A}_2$ ($q=4\pi$)")
    ax2.set_title(r"(b) Positivity threshold of (3.2) (Prop. 3.1)")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-0.10, 1.35)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=10.3)
    ax2.grid(alpha=0.22)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig3_fourier_positivity.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_fourier_positivity.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4 (Sec 4): Sharp all-flux constant k(a)/2 & switched deep weight d_theta(u) (Thm 1.5)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
    a_grid = np.linspace(0.03, 0.50, 250)
    coeff = [0.5 if math.cos(2.0 * math.pi * a) <= 0 else 0.5 / math.sin(2.0 * math.pi * a) for a in a_grid]
    ax1.plot(a_grid, coeff, "-", color="#1a365d", lw=2.0, label=r"Sharp bound $\frac{1}{2}k(a)$")
    ax1.axhline(0.5, color="#4a5568", ls=":", lw=1.2, label=r"Line constant $1/2$")
    if rand_flux:
        rf = np.array(rand_flux)
        ax1.scatter(rf[:, 0], rf[:, 1], s=14, color="#c53030", alpha=0.65, label=r"Random tests ($\sum\kappa_j/M$)")
    ax1.axvline(0.25, color="#2f855a", ls="--", lw=1.1)
    ax1.text(0.258, 1.15, r"$a=1/4$", fontsize=11.0, color="black")
    ax1.set_xlabel(r"Reduced magnetic flux $a = \theta/(2\pi) \in (0, 1/2]$")
    ax1.set_ylabel(r"Half-moment ratio $\sum_j \kappa_j / M$")
    ax1.set_title(r"(a) Optimal constant for all fluxes (Theorem 1.5)")
    ax1.set_xlim(0.02, 0.51)
    ax1.set_ylim(0.0, 2.75)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=10.5)
    ax1.grid(alpha=0.22)

    s0 = 5.5
    u_sw = np.linspace(0.1, 10.5, 300)
    a_ex = 0.08
    th_ex = 2.0 * math.pi * a_ex
    c_ex = math.cos(th_ex)
    z_ex = complex(c_ex, math.sin(th_ex))
    w_ex = [W_c(u, c_ex) for u in u_sw]
    F_s0_half = abs((math.sinh(s0 * 0.5) + z_ex * math.sinh(s0 * 0.5)) / math.sinh(s0))
    B0_abs = abs((z_ex - math.exp(-s0)) / (2.0 * math.sinh(s0)))
    d_sw = []
    for u in u_sw:
        if u <= s0:
            d_sw.append(W_c(u, c_ex))
        else:
            v = u - s0
            if abs(s0 - v) < 1e-8:
                Isw = 0.5
            else:
                Isw = (math.exp(0.5 * (s0 - v)) - 1.0) / (s0 - v)
            d_sw.append(W_c(s0, c_ex) + 2.0 * v - 2.0 * v * math.exp(-0.5 * v) * F_s0_half - 8.0 * s0 * v * B0_abs * Isw)
    ax2.plot(u_sw, w_ex, "--", color="#2b6cb0", lw=1.8, label=r"Exact weight $w(u)$ ($a=0.08$)")
    ax2.plot(u_sw, d_sw, "-", color="#1a365d", lw=2.0, label=r"Switched weight $d_\theta(u)$")
    ax2.plot(u_sw, 1.74 * u_sw, ":", color="#c53030", lw=1.7, label=r"Linear floor $\frac{87}{50}u$")
    ax2.plot(u_sw, 2.0 * math.sin(th_ex) * u_sw, "-.", color="#2f855a", lw=1.5, label=r"Sharp line $2u\sin\theta$")
    ax2.axvline(s0, color="#4a5568", ls="--", lw=1.1)
    ax2.text(5.65, 2.0, r"$s_0=11/2$", fontsize=10.8, color="black")
    ax2.set_xlabel(r"Dimensionless momentum $u = Lt$")
    ax2.set_ylabel(r"Spectral weight")
    ax2.set_title(r"(b) Deep-level join construction (eq. (4.3))")
    ax2.set_xlim(0.0, 10.5)
    ax2.set_ylim(0.0, 28.0)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=10.0)
    ax2.grid(alpha=0.22)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig4_allflux_join.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_allflux_join.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 5 (Sec 5.1): Lemma 5.1 log-derivative bounds & semicircle HS integrand (Thm 1.7)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
    d_sc = np.linspace(1e-4, 0.5, 300)
    u_sc = 5.5
    c_sc = 0.72
    th_sc = math.acos(c_sc)
    z_sc = complex(c_sc, math.sin(th_sc))
    rho_u = math.exp(-u_sc)
    zeta = (z_sc - rho_u) / (1.0 - z_sc * rho_u)
    phi = math.atan2(zeta.imag, zeta.real)
    C0, S0 = math.cos(phi), math.sin(phi)
    e0 = 2.0 * u_sc * rho_u * math.sin(th_sc) / (abs(1.0 - z_sc * rho_u) ** 2)
    t_sc = 0.5 - d_sc
    y_sc = 2.0 * u_sc * t_sc
    D0 = np.cosh(y_sc) + C0
    ReRp = np.sinh(y_sc) / D0 + (y_sc * (1.0 + C0 * np.cosh(y_sc)) - e0 * S0 * np.sinh(y_sc)) / (D0 ** 2)
    ImRp = -S0 / D0 + (y_sc * S0 * np.sinh(y_sc) + e0 * (1.0 + C0 * np.cosh(y_sc))) / (D0 ** 2)

    ax1.plot(d_sc, ReRp, "-", color="#1a365d", lw=2.0, label=r"$\operatorname{Re}R'(d)$")
    ax1.plot(d_sc, np.abs(ImRp), "--", color="#c53030", lw=1.8, label=r"$|\operatorname{Im}R'(d)|$")
    ax1.axhline(1.5, color="#1a365d", ls=":", lw=1.3, label=r"Ceiling $1.5$")
    ax1.axhline(0.47, color="#c53030", ls=":", lw=1.3, label=r"Ceiling $0.47$")
    ax1.set_xlabel(r"Semicircle arc offset $d \in [0, 1/2]$")
    ax1.set_ylabel(r"Log-derivative slope magnitude")
    ax1.set_title(r"(a) Lemma 5.1 slope bounds ($u=5.5, c=0.72$)")
    ax1.set_xlim(0.0, 0.5)
    ax1.set_ylim(0.0, 1.72)
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.44), frameon=True, framealpha=0.94, fontsize=10.2, ncol=2)
    ax1.grid(alpha=0.22)

    w_sc = u_sc * t_sc
    Z_sc = w_sc - 0.5j * phi
    T0_sc = np.tanh(Z_sc)
    sech2_Z = 1.0 / (np.cosh(Z_sc) ** 2)
    K_sc = -2.0 * u_sc * sech2_Z * (1.0 - (w_sc + 0.5j * e0) * T0_sc)
    integrand = 2.0 * (0.5 - d_sc) * (np.abs(K_sc) ** 2)
    # Cumulative HS norm from d=0.5 inward toward d=0 (so grows monotonically with w)
    order = np.argsort(w_sc)
    w_ord = w_sc[order]
    int_d = integrand[order]
    # Note dw = u dd, so integral_0^{1/2} integrand dd = integral_0^{u/2} (integrand/u) dw
    cum_hs = np.sqrt(np.cumsum(0.5 * (int_d[:-1] + int_d[1:]) * np.diff(w_ord) / u_sc))
    ax2.plot(w_ord[1:], cum_hs, "-", color="#1a365d", lw=2.0, label=r"Partial $\|K_{\mathrm{sc}}\|_{\mathrm{HS}}$ ($c=0.72$)")
    ax2.axhline(1.75, color="#c53030", ls="--", lw=1.6, label=r"Analytic HS ceiling $1.75$")
    ax2.axhline(1.84, color="#2f855a", ls=":", lw=1.7, label=r"Diagonal floor $2\operatorname{Re}R'(0+)\geq 1.84$")
    ax2.set_xlabel(r"Rescaled offset $w = u(1/2-d)$")
    ax2.set_ylabel("Hilbert\u2013Schmidt / diagonal norm")
    ax2.set_title(r"(b) Semicircle positivity gap (Theorem 1.7)")
    ax2.set_xlim(0.0, 2.75)
    ax2.set_ylim(0.0, 2.15)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=10.1)
    ax2.grid(alpha=0.22)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig5_lindblad_semicircle.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig5_lindblad_semicircle.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 6 (Sec 5.2): Ten-site reversal geometry & S_8(T(u)) drop (Prop. 5.2)
    # ------------------------------------------------------------------
    q_rev, u_rev_grid, s8_curve, s8_q8, s8_q9 = rev_plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
    angles = 2.0 * math.pi * np.arange(10) / 10.0
    ang_c = np.linspace(0, 2.0 * math.pi, 300)
    ax1.plot(np.cos(ang_c), np.sin(ang_c), color="#a0aec0", lw=1.4, zorder=1)
    mode2 = np.cos(4.0 * math.pi * np.arange(10) / 10.0)
    cols_m2 = ["#1a365d" if m >= 0 else "#c53030" for m in mode2]
    ax1.scatter(np.cos(angles), np.sin(angles), s=130, c=cols_m2, edgecolors="black", lw=0.9, zorder=3)
    for idx_j, ang in enumerate(angles):
        ax1.text(1.24 * math.cos(ang), 1.24 * math.sin(ang), rf"$x_{idx_j}$", ha="center", va="center",
                 fontsize=10.8, color="black")
    ax1.scatter([], [], s=80, c="#1a365d", edgecolors="black", label=r"$\cos(4\pi j/10)>0$")
    ax1.scatter([], [], s=80, c="#c53030", edgecolors="black", label=r"$\cos(4\pi j/10)<0$")
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.55, 1.55)
    ax1.set_ylim(-1.45, 1.65)
    ax1.axis("off")
    ax1.set_title(r"(a) Ten-site ring & mode-$\pm 2$ polarity")
    ax1.legend(loc="upper center", frameon=True, framealpha=0.93, fontsize=10.0, ncol=2)

    du = (u_rev_grid - q_rev[8]) * 1e4
    ds8 = (s8_curve - s8_q8) * 1e8
    ax2.plot(du, ds8, "-", color="#1a365d", lw=2.0, label=r"$S_8(T(u)) - S_8(T(q_8))$")
    ax2.axhline(0.0, color="#4a5568", ls=":", lw=1.2)
    ax2.scatter([0.0], [(s8_q9 - s8_q8) * 1e8], s=55, color="#c53030", zorder=5, label=r"$u=q_9$ (strict drop)")
    ax2.scatter([(q_rev[7] - q_rev[8]) * 1e4], [0.0], s=55, color="#2f855a", zorder=5, label=r"$u=q_8$")
    ax2.set_xlabel(r"Shift $(u - q_9) \times 10^{4}$")
    ax2.set_ylabel(r"$[S_8(T(u)) - S_8(T(q_8))] \times 10^{8}$")
    ax2.set_title(r"(b) Ordered-sum reversal (Prop. 5.2, $a=10^{-4}$)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=10.3)
    ax2.grid(alpha=0.22)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig6_tensite_reversal.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig6_tensite_reversal.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 7 (Sec 6.2): Rotating 6Li two-well flux scan (binding frequencies & F_a)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
    ax1.plot(ascan, f_y1, "-", color="#1a365d", lw=2.0, label=r"Ground $|E_1|/h_{\mathrm{P}}$ (Hz)")
    ax1.plot(ascan, f_y2, "--", color="#c53030", lw=1.9, label=r"Second $|E_2|/h_{\mathrm{P}}$ (Hz)")
    ax1.set_xlabel(r"Reduced flux $a$ (rotating $^6\mathrm{Li}$ ring)")
    ax1.set_ylabel(r"Binding frequency $|E_j|/h_{\mathrm{P}}$ (Hz)")
    ax1.set_title(r"(a) Two-well binding frequencies ($\sigma=0.55\,\mu\mathrm{m}$)")
    ax1.set_xlim(0.25, 0.50)
    ax1.set_ylim(2.0, 38.0)
    ax1.legend(loc="center left", frameon=True, framealpha=0.93, fontsize=10.6)
    ax1.grid(alpha=0.22)

    ax2.axhline(1.0, color="#4a5568", ls=":", lw=1.3, label=r"Rigorous ceiling $F_a = 1$")
    ax2.plot(ascan, f_F, "-", color="#1a365d", lw=2.0, label=r"Weighted $F_a$ (Theorem 1.4)")
    ax2.plot(ascan, f_U, "--", color="#c53030", lw=1.7, label=r"Unweighted $2\sum q_j / m_*$")
    ax2.fill_between(ascan, np.array(f_F) - 0.0104, np.array(f_F) + 0.0104, color="#1a365d", alpha=0.14, label=r"Forecast $\pm 1\sigma$ band")
    ax2.set_xlabel(r"Reduced flux $a$ ($m_1=7,\,m_2=11$)")
    ax2.set_ylabel(r"Normalized spectral fraction")
    ax2.set_title(r"(b) Predicted flux scan ($R_0=4\,\mu\mathrm{m}$)")
    ax2.set_xlim(0.25, 0.50)
    ax2.set_ylim(0.64, 1.03)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=10.2)
    ax2.grid(alpha=0.22)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig7_flux_scan.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig7_flux_scan.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 8 (Sec 6.2): Width scan (a=1/2) & deep compact semicircle cos^4 scan (Thm 1.7)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
    ax1.axhline(1.0, color="#4a5568", ls=":", lw=1.3, label=r"Rigorous ceiling $F_{1/2}=1$")
    ax1.plot(sigmas, w_F, "-", color="#1a365d", lw=2.0, label=r"Weighted $F_{1/2}$ (Thm. 1.1 / 1.4)")
    ax1.plot(sigmas, w_unw, "--", color="#c53030", lw=1.7, label=r"Unweighted $2\sum q_j / m_*$")
    ax1.scatter([0.0], [1.0], s=48, facecolors="none", edgecolors="#1a365d", lw=1.5, zorder=5, label=r"Point limit ($\sigma\to 0$)")
    ax1.errorbar([0.55], [w_F[np.argmin(np.abs(sigmas - 0.55))]], yerr=[0.0104], fmt="o",
                 color="#1a365d", ms=5, capsize=3, label=r"Nominal $\sigma=0.55\,\mu\mathrm{m}$ ($\pm 1\sigma$)")
    ax1.set_xlabel(r"Gaussian width $\sigma$ ($\mu\mathrm{m}$, fixed areas)")
    ax1.set_ylabel(r"Normalized spectral fraction")
    ax1.set_title(r"(a) Half-flux width scan ($R_0=4\,\mu\mathrm{m}$, $^6\mathrm{Li}$)")
    ax1.set_xlim(-0.04, 1.15)
    ax1.set_ylim(0.58, 1.03)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=9.8)
    ax1.grid(alpha=0.22)

    ax2.plot(bs, semi_y1, "o-", color="#1a365d", ms=3.2, lw=1.9, label=r"Ground $|E_1|/h_{\mathrm{P}}$ (Hz)")
    ax2.plot(bs, semi_y2, "s--", color="#c53030", ms=3.2, lw=1.7, label=r"Second $|E_2|/h_{\mathrm{P}}$ (Hz)")
    ax2.axhline(30.25 * 1.33013, color="#2f855a", ls=":", lw=1.5, label=r"Join $L\kappa=5.5$ ($40.24\,\mathrm{Hz}$)")
    ax2.set_xlabel(r"Compact $\cos^4$ half-width $b_{\mathrm{w}}$ ($\mu\mathrm{m}$, $a=0.08$)")
    ax2.set_ylabel(r"Binding frequency $|E_j|/h_{\mathrm{P}}$ (Hz)")
    ax2.set_title(r"(b) Deep semicircle wells (Theorem 1.7)")
    ax2.set_xlim(1.08, 1.82)
    ax2.set_ylim(34.0, 114.0)
    ax2.legend(loc="center right", frameon=True, framealpha=0.93, fontsize=10.3)
    ax2.grid(alpha=0.22)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig8_width_semicircle.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig8_width_semicircle.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def main():
    setup_style()
    root = pathlib.Path(__file__).resolve().parent.parent
    fig_dir = root / "tex" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pt_summary, pt_data = verify_point_theorems()
    sp_summary, sp_data = verify_spectroscopy()
    make_figures(fig_dir, pt_data, sp_data)
    out = {"point_theorems": pt_summary, "spectroscopy": sp_summary}
    (root / "code" / "verification_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
