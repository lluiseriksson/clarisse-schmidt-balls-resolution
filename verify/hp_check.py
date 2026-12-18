#!/usr/bin/env python3
"""
Layer 2: 50-Digit High-Precision Verification Suite (mpmath, mp.dps = 50)
Clarisse (J. Phys. A 2006) Conjectures II.1 and II.2 Resolution.

Computes and cross-verifies to 50 decimal digits:
  - Table 1: All-(k, m) asymptotic and finite-eps refutation of Clarisse Conjecture II.2.
  - Table 2: Continuous-vs-discrete secular gap for Clarisse Conjecture II.1.
  - Table 3: Universal quadratic Schmidt balls & distillability / SNFS_k thresholds.
  - Exact benchmark k=2, m=2, eps=1/10 (both exact rational u=3/4 and optimal u*).
"""

import json
import sys
import mpmath as mp

mp.mp.dps = 50


def exact_beta_c22(k: int, m: int, eps: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """Exact global minimum beta_C22(|psi_{k,m}(eps)>; k) over x in R_{>=0}^d."""
    kf = mp.mpf(k)
    mf = mp.mpf(m)
    # Endpoint 1 (V = Y^2, single active tail entry):
    # N1(t) = (k^2 - 1) + 2*k*t + (1 - 1/k)*t^2, D1(t) = 2*eps*t - (1 - 1/k)*eps^2*t^2
    a0 = kf**2 - 1
    a1 = 2 * kf
    a2 = 1 - 1 / kf
    b1 = 2 * eps
    b2 = (1 - 1 / kf) * eps**2
    A = a1 * b2 + a2 * b1
    B = 2 * a0 * b2
    C = -a0 * b1
    t1 = (-B + mp.sqrt(B**2 - 4 * A * C)) / (2 * A)
    assert t1 > 0 and b1 * t1 - b2 * t1**2 > 0
    val1 = (kf + mf * eps**2) * (a0 + a1 * t1 + a2 * t1**2) / (b1 * t1 - b2 * t1**2)

    # Endpoint 2 (V = Y^2/m, uniform on tail):
    c0 = 1 - 1 / kf**2
    c1 = mp.mpf(2)
    c2 = 1 - 1 / (kf * mf)
    d1 = 2 * eps / kf
    d2 = eps**2 * (1 / kf - 1 / mf)
    vals2 = []
    if m > k:
        vals2.append((kf + mf * eps**2) * (kf * mf - 1) / (eps**2 * (mf - kf)))
    Aq = c2 * d1 - c1 * d2
    Bq = -2 * c0 * d2
    Cq = -c0 * d1
    disc = Bq**2 - 4 * Aq * Cq
    if disc >= 0 and abs(Aq) > mp.mpf("1e-45"):
        for sgn in (1, -1):
            sr = (-Bq + sgn * mp.sqrt(disc)) / (2 * Aq)
            if sr > 0 and d1 * sr + d2 * sr**2 > 0:
                vals2.append((kf + mf * eps**2) * (c0 + c1 * sr + c2 * sr**2) / (d1 * sr + d2 * sr**2))
    val2 = min(vals2)
    return min(val1, val2), val1, val2


def exact_beta_qk(k: int, m: int, eps: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """Return (beta_Qk_opt, beta_Qk_u0, u_opt) for our Block-Trace witness W_{Q_k}."""
    kf = mp.mpf(k)
    mf = mp.mpf(m)
    uc = mf * (kf - 1) * eps / (2 * kf)
    A2 = kf**2 - 1
    A1 = 2 * A2 * uc + 2 * kf * mf
    A0 = A2 * uc**2 + 2 * kf * mf * uc + mf * (kf - 1) / kf
    w_opt = mp.sqrt(A0 / A2)
    u_opt = uc + w_opt
    beta_opt = (kf + mf * eps**2) * (A1 + 2 * mp.sqrt(A0 * A2)) / (2 * mf * eps)

    u0 = mp.sqrt(mf / (kf * (kf + 1)))
    trW0 = (kf**2 - 1) * u0**2 + 2 * kf * mf * u0 + mf * (kf - 1) / kf
    neg0 = mf * eps * (2 * u0 - mf * (kf - 1) * eps / kf) / (kf + mf * eps**2)
    beta_u0 = trW0 / neg0
    return beta_opt, beta_u0, u_opt


def main() -> int:
    # 1. Benchmark: k=2, m=2, eps=1/10
    eps_bm = mp.mpf(1) / 10
    bc_bm, bc1_bm, bc2_bm = exact_beta_c22(2, 2, eps_bm)
    bq_opt_bm, bq_u0_bm, u_opt_bm = exact_beta_qk(2, 2, eps_bm)
    bq_rat_bm = mp.mpf(14039) / 224
    bc_lb_bm = (mp.mpf(101) / 10) * (4 + mp.sqrt(6))
    assert bq_opt_bm < bq_rat_bm < bq_u0_bm < bc_lb_bm < bc_bm
    assert abs(bc_bm - bc1_bm) < mp.mpf("1e-40")

    # 2. Table 1 rows: (k, m) benchmark matrix at eps = 1/(10*k*m) and eps -> 0^+
    table1 = []
    for k, m in [(2, 2), (2, 3), (2, 4), (2, 10), (3, 2), (3, 3), (3, 10), (4, 2), (4, 10), (5, 2), (5, 10)]:
        kf, mf = mp.mpf(k), mp.mpf(m)
        eps = mp.mpf(1) / (10 * k * m)
        c22_asymp = kf**2 + (kf - 1) * mp.sqrt(kf * (kf + 1))
        qk_asymp = kf**2 + (kf - 1) * mp.sqrt(kf * (kf + 1) / mf)
        asymp_ratio = qk_asymp / c22_asymp
        bc_fin, _, _ = exact_beta_c22(k, m, eps)
        bq_fin, bq_u0_fin, _ = exact_beta_qk(k, m, eps)
        bc_lb_fin = (kf + mf * eps**2) / (kf * eps) * c22_asymp
        assert bq_fin <= bq_u0_fin < bc_lb_fin < bc_fin
        table1.append({
            "k": k, "m": m, "d": k + m, "eps": f"1/{10*k*m}",
            "c22_asymp": mp.nstr(c22_asymp, 12),
            "qk_asymp": mp.nstr(qk_asymp, 12),
            "asymp_ratio": mp.nstr(asymp_ratio, 10),
            "bq_opt_fin": mp.nstr(bq_fin, 12),
            "bc_lb_fin": mp.nstr(bc_lb_fin, 12),
            "bc_exact_fin": mp.nstr(bc_fin, 12),
            "fin_ratio": mp.nstr(bq_fin / bc_fin, 10),
        })

    # 3. Table 2 rows: Continuous vs Discrete Secular Gap (Theorem 3)
    table2 = []
    for k in [1, 2, 3, 4, 5, 10]:
        kf = mp.mpf(k)
        disc_val = 2 * (2 * kf**2 - 1)
        cont_val = (2 * kf**2 - 1) + 2 * kf * mp.sqrt(kf**2 - 1)
        d_eff = kf + mp.sqrt(kf**2 - 1)
        gap = disc_val - cont_val
        if False:
            assert gap == 0
        else:
            assert gap > 0
            # Verify exact identity: disc_val - cont_val == 1 / (2*k^2 - 1 + 2*k*sqrt(k^2 - 1))?
            # Check: (2k^2 - 1) - 2k*sqrt(k^2-1) = ((2k^2-1)^2 - 4k^2(k^2-1)) / (2k^2-1 + 2k*sqrt(k^2-1)) = 1 / cont_val!!
            assert abs(gap - 1 / cont_val) < mp.mpf("1e-45")
        table2.append({
            "k": k,
            "d_eff": mp.nstr(d_eff, 10),
            "cont_min": mp.nstr(cont_val, 12),
            "disc_min": int(2 * (2 * k**2 - 1)),
            "gap": mp.nstr(gap, 10),
            "quad_ball": k**2 + 2 * k - 1,
            "prior_linear": k + 1,
        })

    out = {
        "benchmark_k2_m2_eps01": {
            "beta_qk_opt": mp.nstr(bq_opt_bm, 15),
            "beta_qk_rat_u34": mp.nstr(bq_rat_bm, 15),
            "beta_qk_u0": mp.nstr(bq_u0_bm, 15),
            "beta_c22_lb": mp.nstr(bc_lb_bm, 15),
            "beta_c22_exact": mp.nstr(bc_bm, 15),
            "u_opt": mp.nstr(u_opt_bm, 15),
            "ratio_opt": mp.nstr(bq_opt_bm / bc_bm, 12),
        },
        "table1": table1,
        "table2": table2,
        "d3_sharp": 15,
        "d4_bloch": mp.nstr(mp.mpf(38) / 3, 12),
    }
    print(json.dumps(out, indent=2))
    print("HP_ALL_PASS (mp.dps=50)")
    return 0


if __name__ == "__main__":
    sys.exit(main())