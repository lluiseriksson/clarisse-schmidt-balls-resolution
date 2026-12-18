# Disproof of Clarisse's Pure-State Schmidt-Witness Conjecture and Quadratic Schmidt Balls Around the Identity

Companion verification repository for **Lluis Eriksson**, *Disproof of Clarisse's Pure-State Schmidt-Witness Conjecture and Quadratic Schmidt Balls Around the Identity* (December 2026).

## Summary of Results

1. **Theorem 3.1 (Universal Block-Trace $k$-Positive Map):** For all $k, r, m \ge 1$ ($d = r + m$) and any rank-$r$ orthogonal projection $P$, $\Lambda_{Q_k}(\rho) = \mathrm{Tr}(\rho)P + \mathrm{Tr}(P\rho)P^\perp + P^\perp \rho P^\perp - \frac{1}{k}\rho$ is $k$-positive, yielding a family of non-isotropic $k$-Schmidt witnesses $W_{Q_k}$ and all local filtrations $(A\otimes B)W_{Q_k}(A\otimes B)^\dagger$.
2. **Theorem 4.2 (All-Dimension Refutation of Clarisse Conjecture II.2):** Completely refutes Clarisse's Conjecture II.2 (*J. Phys. A* 39, 4239, 2006) for every $k \ge 2$ and every $d \ge k + 2$ ($m = d - k \ge 2$), with exact finite-$\epsilon$ certificates (minimal rational certificate at $k=2, d=4, \epsilon=1/10, u=3/4$: $\beta_{Q_2} = 14039/224 < \frac{101}{10}(4+\sqrt{6}) < \beta_{\mathrm{C22}}$) and asymptotic violation ratio approaching $1/2$.
3. **Theorem 5.1 (Sharp Resolution of Conjecture II.1 on the Filtered Isotropic Cone & Discrete-Continuous Gap):** Proves $\beta_{\mathrm{C22}}(\ket{\psi}; k) \ge 2(2k^2 - 1)$ for all $k, d \ge 1$ and all pure states, with equality (for $k \ge 2$) iff $\ket{\psi} \sim \ket{\Phi_{2k}^+}$, and derives the exact discrete-minus-continuous secular gap $\Delta_k = [2k^2 - 1 + 2k\sqrt{k^2 - 1}]^{-1}$.
4. **Theorem 6.2 (Universal Quadratic Schmidt Ball & Sharp $d \in \{3, 4\}$ Thresholds):** Establishes the first dimension-independent quadratic Schmidt ball $I_{d_A d_B} + (k^2 + 2k - 1)\rho \in \mathrm{SN}_k$ for all $d_A, d_B, k \ge 1$ (breaking the linear $k + 1$ barrier, yielding $\lambda_{\min}(\rho^{T_B}) < -1/7$ 1-distillability, and quadratically upgrading *Quantum* 10, 2260, 2026, Theorem 5), plus the exact sharp two-qutrit ball $I_9 + 15\rho \in \mathrm{SN}_2$ and two-ququart ball $I_{16} + \frac{38}{3}\rho \in \mathrm{SN}_2$.

## Five-Layer Verification Suite

```bash
# Layer 1: AST-audited zero-float exact rational/symbolic verifier
python verify/verify_zero_float.py

# Layer 2: 50-digit multiprecision verification (Tables 1 and 2)
python verify/hp_check.py

# Layer 3: Unit and adversarial matrix-reconstruction tests
pytest -q -W error tests/test_suite.py

# Layer 4: Pure-Init Lean 4.36.0 formalization (16 theorems, axioms subset of {propext, Quot.sound})
cd lean && lake build --wfail && lake env lean AuditAxioms.lean && lake env leanchecker --fresh ClarisseSchmidtBalls

# Layer 5: Publication figures and automated TeX-to-code parity
python scripts/make_figures.py
python scripts/check_tex_parity.py
```

## License

MIT License (see `LICENSE`).
