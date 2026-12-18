"""
Layer 3: Adversarial Pytest Suite (-W error)
Clarisse (J. Phys. A 2006) Conjectures II.1 and II.2 Resolution.
"""

from fractions import Fraction
import pathlib
import subprocess
import sys
import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "verify"))
import verify_zero_float as vzf  # noqa: E402
import hp_check  # noqa: E402


def build_block_trace_choi(r: int, m: int, k: int, coeff_T: float = 1.0) -> np.ndarray:
    """Explicit Choi matrix W = I \tensor I - P^perp \tensor P^perp + coeff_T |Phi_{P^perp}><Phi_{P^perp}| - (1/k)|Phi><Phi|."""
    d = r + m
    I_d = np.eye(d)
    P_perp = np.zeros((d, d))
    for j in range(r, d):
        P_perp[j, j] = 1.0
    phi = np.zeros((d * d, 1))
    phi_p = np.zeros((d * d, 1))
    for i in range(d):
        phi[i * d + i, 0] = 1.0
        if i >= r:
            phi_p[i * d + i, 0] = 1.0
    return np.kron(I_d, I_d) - np.kron(P_perp, P_perp) + coeff_T * (phi_p @ phi_p.T) - (1.0 / k) * (phi @ phi.T)


def test_ast_zero_float_audit():
    audit = vzf.ast_audit(REPO / "verify" / "verify_zero_float.py")
    assert audit == (0, 0, 0)


def test_layer1_all_checks():
    assert vzf.check_c01_block_trace_k_positivity()["status"] == "PASS"
    assert vzf.check_c02_clarisse_c22_refutation()["status"] == "PASS"
    assert vzf.check_c03_secular_discrete_theorem()["status"] == "PASS"
    assert vzf.check_c04_iid_diagonal_and_schur_ball()["status"] == "PASS"
    assert vzf.check_c05_bloch_qutrit_ququart()["status"] == "PASS"


def test_block_trace_k_positivity_positive_and_negative_controls():
    """Positive control: W_{Q_k} >= 0 on random complex rank-<=k matrices.
    Negative control 1: W_{Q_k} IS negative on a rank-(k+1) state (it is a genuine k-SW!).
    Negative control 2: Reducing coeff_T from 1 to 1/k at k=3 BREAKS 3-positivity!
    """
    rng = np.random.default_rng(2026)
    for k, r, m in [(2, 2, 2), (2, 2, 3), (3, 3, 2), (3, 2, 3)]:
        d = r + m
        W = build_block_trace_choi(r, m, k, coeff_T=1.0)
        # Positive control: 300 random complex rank-k states
        for _ in range(300):
            U = rng.normal(0, 1, (d, k)) + 1j * rng.normal(0, 1, (d, k))
            V = rng.normal(0, 1, (d, k)) + 1j * rng.normal(0, 1, (d, k))
            M = U @ V.conj().T
            vec = M.reshape(-1, 1)
            val = float(np.real((vec.conj().T @ W @ vec)[0, 0]))
            assert val >= -1e-10 * float(np.sum(np.abs(M) ** 2))

        # Negative control 1: detected pure state |psi_{k,m}(eps)> with filter A = diag(sqrt(u), sqrt(1))
        eps = 1.0 / (10 * k * m)
        u = np.sqrt(m / (k * (k + 1)))
        A = np.diag([np.sqrt(u)] * r + [1.0] * m)
        Wf = np.kron(A, A) @ W @ np.kron(A, A)
        if r == k:
            psi = np.zeros((d * d, 1))
            for i in range(k):
                psi[i * d + i, 0] = 1.0
            for j in range(k, d):
                psi[j * d + j, 0] = eps
            psi /= np.linalg.norm(psi)
            exp_val = float(np.real((psi.T @ Wf @ psi)[0, 0]))
            assert exp_val < 0.0

    # Negative control 2: coeff_T = 1/3 at k=3, r=3, m=2 violates 3-positivity!
    # Explicit rank-3 matrix: X = diag(1, 1, 0), Y = 0, Z = 0, T = diag(t, 0) -> rank 3!
    # Q = 2 - (1/3)*(2 + t)^2 + (1/3)*t^2 = 2 - 4/3 - (4/3)*t = 2/3 - (4/3)*t < 0 for t = 1!
    W_bad = build_block_trace_choi(3, 2, 3, coeff_T=1.0 / 3.0)
    M_bad = np.diag([1.0, 1.0, 0.0, 1.0, 0.0])  # rank 3!
    assert np.linalg.matrix_rank(M_bad) == 3
    v_bad = M_bad.reshape(-1, 1)
    assert float(np.real((v_bad.T @ W_bad @ v_bad)[0, 0])) == pytest.approx(-2.0 / 3.0, abs=1e-12)


def test_c22_refutation_explicit_matrix_evaluation():
    """Verify exact matrix-level witness evaluation at k=2, m=2, eps=1/10, u=3/4."""
    k, m = 2, 2
    d = k + m
    W = build_block_trace_choi(k, m, k, coeff_T=1.0)
    A = np.diag([np.sqrt(0.75), np.sqrt(0.75), 1.0, 1.0])
    Wf = np.kron(A, A) @ W @ np.kron(A, A)
    psi = np.zeros((d * d, 1))
    psi[0 * d + 0, 0] = 1.0
    psi[1 * d + 1, 0] = 1.0
    psi[2 * d + 2, 0] = 0.1
    psi[3 * d + 3, 0] = 0.1
    psi /= np.linalg.norm(psi)
    trW = float(np.trace(Wf))
    neg = -float(np.real((psi.T @ Wf @ psi)[0, 0]))
    assert trW == pytest.approx(139.0 / 16.0, abs=1e-12)
    assert neg == pytest.approx(14.0 / 101.0, abs=1e-12)
    assert trW / neg == pytest.approx(14039.0 / 224.0, abs=1e-12)
    # Strictly below Clarisse C22 lower bound (101/10)*(4 + sqrt(6)) and exact C22 ~ 69.058456!
    assert trW / neg < (101.0 / 10.0) * (4.0 + np.sqrt(6.0))


def test_secular_negative_control_continuous_violation():
    """Negative control for Theorem 3: non-integer multiplicity m_eff = k + sqrt(k^2 - 1)
    strictly violates 2*k*(2*k^2 - 1), proving integrality of support size is essential!
    """
    for k in [2, 3, 4, 5]:
        m_eff = k + np.sqrt(k**2 - 1)
        t = np.sqrt(k / (m_eff - k))
        cont_val = k * (m_eff * t) ** 2 - m_eff * t**2
        disc_target = 2 * k * (2 * k**2 - 1)
        assert cont_val < disc_target
        assert disc_target - cont_val == pytest.approx(k / ((2 * k**2 - 1) + 2 * k * np.sqrt(k**2 - 1)), abs=1e-12)


def test_schur_and_bloch_explicit_state_decompositions():
    """Explicit matrix-level verification that our Schur-complement + i.i.d. diagonal
    decomposition reconstructs I_{d^2} + (k^2 + 2k - 1)|psi><psi| using ONLY Schmidt-rank-<=k
    pure states (plus nonnegative separable diagonal terms)!
    """
    # Test on d=4, k=2, b = (4/5, 2/5, 2/5, 1/5), beta = 7 = k^2 + 2k - 1 (6 from Schur + 1 from i.i.d. diag)
    k = 2
    b = np.array([0.8, 0.4, 0.4, 0.2])
    d = len(b)
    psi = np.zeros((d * d, 1))
    for i in range(d):
        psi[i * d + i, 0] = b[i]
    target = np.eye(d * d) + 7.0 * (psi @ psi.T)

    # Part 1: i.i.d. diagonal rank-2 sum (1/k) sum_{i1,i2} b_{i1}^2 b_{i2}^2 |phi><phi|
    rho_diag = np.zeros((d * d, d * d))
    for i1 in range(d):
        for i2 in range(d):
            prob = (b[i1] ** 2) * (b[i2] ** 2)
            phi = np.zeros((d * d, 1))
            phi[i1 * d + i1, 0] += 1.0 / b[i1]
            phi[i2 * d + i2, 0] += 1.0 / b[i2]
            # Check Schmidt rank <= 2!
            assert np.linalg.matrix_rank(phi.reshape(d, d)) <= k
            rho_diag += (prob / k) * (phi @ phi.T)

    # Part 2: Schur-complement rank-2 decomposition averaged over all 2^{2*2} = 16 Rademacher signs
    # and diagonal phase twirl!
    S1 = 1.0 / b[0] + 1.0 / b[1]
    beta_s = 6.0
    rho_schur = np.zeros((d * d, d * d), dtype=complex)
    # Exact diagonal-phase twirl using 4th roots of unity on each coordinate? Even simpler:
    # For each sign pattern s in {+1,-1}^4, average over the exact finite phase twirl?
    # Better: directly construct the diagonal-phase twirl of |Phi(s)><Phi(s)| using 16-element phase group!
    # Wait: for M_{ij} |ij>, to kill all |ij><kl| except |ii><jj| and |ij><ij|, averaging over
    # U = diag(e^{i theta_a}) with theta_a in {0, 2pi/3, 4pi/3} (Wait: 3^{d} = 81 phases kills e^{i(t_i-t_j-t_k+t_l)}
    # whenever {i,l} != {j,k}, except e.g. i=j, k=l which is |ii><kk|! Let's check 5-th roots or direct exact twirl!)
    # Check: e^{i(t_i - t_j - t_k + t_l)} averaged over independent uniform {0, 2pi/3, 4pi/3} (Z_3):
    #   Sum over Z_3 vanishes unless each coordinate's exponent is 0 mod 3!
    #   Since max |exponent| <= 2, 0 mod 3 <=> 0 identically!
    #   Zero identically <=> multiset {i, l} == multiset {j, k} <=> (i=j and k=l) OR (i=k and j=l)!!
    #   That is EXACTLY the |ii><kk| and |ij><ij| subspace! (3^4 = 81 local unitaries!)
    omega = np.exp(2j * np.pi / 3.0)
    phases = []
    for p0 in range(3):
        for p1 in range(3):
            for p2 in range(3):
                for p3 in range(3):
                    phases.append(np.array([omega**p0, omega**p1, omega**p2, omega**p3]))

    import itertools
    for bits in itertools.product([-1.0, 1.0], repeat=4):
        A_blk = np.diag([np.sqrt(beta_s) * b[0], np.sqrt(beta_s) * b[1]])
        w = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                w[i, j] = (1.0 / b[i]) / S1 * (np.sqrt(beta_s) * b[2 + j])
        B_blk = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                B_blk[i, j] = bits[i * 2 + j] * np.sqrt(A_blk[i, i] * w[i, j])
        D_blk = B_blk.T @ np.linalg.inv(A_blk) @ B_blk
        Phi = np.block([[A_blk, B_blk], [B_blk.T, D_blk]])
        assert np.linalg.matrix_rank(Phi, tol=1e-10) <= k
        for ph in phases:
            # Local unitary U \tensor U^* acts on Phi as diag(ph) @ Phi @ diag(ph.conj())
            Phi_rot = (ph[:, None]) * Phi * (ph.conj()[None, :])
            vec = Phi_rot.reshape(-1, 1)
            rho_schur += (vec @ vec.conj().T) / (16.0 * len(phases))

    # Residual must be a NONNEGATIVE DIAGONAL (hence separable!) matrix!
    residual = np.real(target - rho_diag - rho_schur)
    off_res = residual - np.diag(np.diag(residual))
    assert np.max(np.abs(off_res)) < 1e-11
    assert np.min(np.diag(residual)) >= -1e-11
    # Check imaginary part is zero
    assert np.max(np.abs(np.imag(target - rho_diag - rho_schur))) < 1e-11


def test_isotropic_sharpness_negative_control():
    """Negative control: isotropic state I_{d^2} + beta P_+^d exits SN_k immediately above d(kd-1)/(d-k)."""
    for k, d in [(2, 3), (2, 4), (3, 6)]:
        beta_star = d * (k * d - 1) / (d - k)
        # Witness W = I - (1/k)|Phi><Phi| detects beta = beta_star + 1e-3
        trW = d**2 - d / k
        exp_P = 1.0 - d / k
        assert trW + beta_star * exp_P == pytest.approx(0.0, abs=1e-12)
        assert trW + (beta_star + 1e-3) * exp_P < 0.0


def test_hp_check_runs_clean():
    res = subprocess.run(
        [sys.executable, str(REPO / "verify" / "hp_check.py")],
        capture_output=True, text=True, check=True,
    )
    assert "HP_ALL_PASS" in res.stdout
def test_bloch_qutrit_and_ququart_explicit_matrix_decompositions():
    """Explicit matrix-level verification that our Bloch-frame + FW2 decomposition
    reconstructs I_9 + 15 |psi><psi| (d=3) and I_16 + (38/3) |psi><psi| (d=4)
    using ONLY Schmidt-rank-<=2 pure states + nonnegative separable diagonal terms!
    """
    for d, beta_frame, gamma_fw2, b in [
        (3, 12.0, 3.0, np.array([2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0])),
        (4, 32.0 / 3.0, 2.0, np.array([0.8, 0.4, 0.4, 0.2])),
    ]:
        beta_tot = beta_frame + gamma_fw2
        psi = np.zeros((d * d, 1))
        for i in range(d):
            psi[i * d + i, 0] = b[i]
        target = np.eye(d * d) + beta_tot * (psi @ psi.T)

        # Part 1: Explicit FW2 decomposition of I_d + gamma_fw2 b b^T!
        # Since M_tilde = I_d + 2*gamma*diag(b^2) - gamma*b*b^T is PSD,
        # M = I_d + gamma*b*b^T is SDD: find Perron scaling x > 0 so M_ii x_i >= sum_{j!=i} M_ij x_j,
        # namely x = (I_d + 2*gamma*diag(b^2))^{-1} b!
        # CHECK: (M_tilde @ x)_i = b_i - gamma*b_i * sum_j (b_j^2 / (1 + 2*gamma*b_j^2)) >= 0!!
        x = b / (1.0 + 2.0 * gamma_fw2 * (b ** 2))
        rho_fw2 = np.zeros((d * d, d * d))
        diag_used = np.zeros(d)
        for i in range(d):
            for j in range(i + 1, d):
                # Pair rank-2 vector sqrt(gamma b_i b_j) * (sqrt(x_j/x_i) |ii> + sqrt(x_i/x_j) |jj>)
                w_ij = gamma_fw2 * b[i] * b[j]
                phi = np.zeros((d * d, 1))
                phi[i * d + i, 0] = np.sqrt(w_ij * x[j] / x[i])
                phi[j * d + j, 0] = np.sqrt(w_ij * x[i] / x[j])
                assert np.linalg.matrix_rank(phi.reshape(d, d)) <= 2
                rho_fw2 += phi @ phi.T
                diag_used[i] += w_ij * x[j] / x[i]
                diag_used[j] += w_ij * x[i] / x[j]
        assert np.all(diag_used <= 1.0 + gamma_fw2 * (b ** 2) + 1e-12)

        # Part 2: Explicit Bloch-frame rank-2 state Phi_{ij} = sqrt(beta_frame b_i b_j) <q_i, q_j>!
        # Solve sum (L b_i^2)/(1 + L b_i^2) = 1:
        lo, hi = 0.0, 1e6
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if np.sum(mid * (b ** 2) / (1.0 + mid * (b ** 2))) <= 1.0:
                lo = mid
            else:
                hi = mid
        L = lo
        u = np.sqrt(L * (b ** 2) / (1.0 + L * (b ** 2)))
        P = np.eye(d) - np.outer(u, u)  # rank d-1 <= 3!
        # Orthonormal basis for range(P) (size d-1 <= 3):
        evals, evecs = np.linalg.eigh(P)
        B_orth = evecs[:, 1:]  # columns span u^\perp, shape (d, d-1)
        # Unit Bloch vectors v_i in R^3:
        V3 = np.zeros((d, 3))
        for i in range(d):
            v_raw = B_orth[i, :] / np.sqrt(1.0 - u[i] ** 2)
            V3[i, : d - 1] = v_raw
            assert abs(np.linalg.norm(V3[i]) - 1.0) < 1e-11
        # Map each Bloch vector v_i in S^2 to qubit pure state q_i in C^2:
        Q = np.zeros((d, 2), dtype=complex)
        for i in range(d):
            vx, vy, vz = V3[i]
            rho_q = 0.5 * np.array([[1.0 + vz, vx - 1j * vy], [vx + 1j * vy, 1.0 - vz]], dtype=complex)
            ev, evec = np.linalg.eigh(rho_q)
            Q[i] = evec[:, -1]
        # Construct rank-2 matrix Phi_{ij} = sqrt(beta_frame * b_i * b_j) * <q_i, q_j>
        Phi = (np.sqrt(beta_frame) * np.sqrt(np.outer(b, b))) * (Q @ Q.conj().T)
        assert np.linalg.matrix_rank(Phi, tol=1e-10) <= 2

        # Exact Z_3^d local diagonal-phase twirl of |Phi><Phi|:
        omega = np.exp(2j * np.pi / 3.0)
        import itertools
        rho_bloch = np.zeros((d * d, d * d), dtype=complex)
        n_ph = 3 ** d
        for tup in itertools.product(range(3), repeat=d):
            ph = np.array([omega ** p for p in tup])
            Phi_rot = (ph[:, None]) * Phi * (ph.conj()[None, :])
            vec = Phi_rot.reshape(-1, 1)
            rho_bloch += (vec @ vec.conj().T) / n_ph

        residual = np.real(target - rho_fw2 - rho_bloch)
        off_res = residual - np.diag(np.diag(residual))
        assert np.max(np.abs(off_res)) < 1e-10
        assert np.min(np.diag(residual)) >= -1e-10
        assert np.max(np.abs(np.imag(target - rho_fw2 - rho_bloch))) < 1e-10