# Explicit Block-Trace Witnesses Against Clarisse's Conjecture II.2 and Quadratic Schmidt Balls Around the Identity

Companion verification repository for **Lluis Eriksson**, *Explicit Block-Trace Witnesses Against Clarisse's Conjecture II.2 and Quadratic Schmidt Balls Around the Identity* (December 2026).

## Summary of Results

1. **Theorem 3.1 (Block-Trace $k$-Positive Map):** For all $k, r, m \ge 1$ ($d = r + m$) and any rank-$r$ orthogonal projection $P$, $\Lambda_{Q_k}(\rho) = \mathrm{Tr}(\rho)P + \mathrm{Tr}(P\rho)P^\perp + P^\perp \rho P^\perp - \frac{1}{k}\rho$ is $k$-positive, yielding a family of non-isotropic $k$-Schmidt witnesses $W_{Q_k}$ and all local filtrations $(A\otimes B)W_{Q_k}(A\otimes B)^\dagger$.
2. **Theorem 4.2 (Constructive Separating Witnesses Against Clarisse Conjecture II.2):** For every $k \ge 2$ and every $d \ge k + 2$ ($m = d - k \ge 2$), explicit filtered block-trace witnesses strictly beat every diagonally filtered isotropic witness on full-support states $|\psi_{k,m}(\epsilon)\rangle$ at $\epsilon = 1/(10km)$, with asymptotic ratio tending to $1/2$ as $m, k \to \infty$ (complementing Nistal's unreviewed 12 Dec 2026 obstruction preprint, aiXiv:2612.04103). Benchmark rational certificate at $(k, d, \epsilon, u) = (2, 4, 1/10, 3/4)$: $\beta_{Q_2} = 14039/224 < \frac{101}{10}(4+\sqrt{6}) < \beta_{\mathrm{C22}}$.
3. **Theorem 5.1 (Sharp Secular Bound on the Diagonally Filtered Isotropic Cone & Discrete-Continuous Gap):** Proves $\beta_{\mathrm{C22}}(|\psi\rangle; k) \ge 2(2k^2 - 1)$ for all $k, d \ge 1$ and all pure states, with equality iff $|\psi\rangle \sim |\Phi_{2k}^+\rangle$, and derives the exact discrete-minus-continuous gap $\Delta_k = [2k^2 - 1 + 2k\sqrt{k^2 - 1}]^{-1}$ for $\beta_{\mathrm{cont}}(m) = m(km-1)/(m-k)$ ($m > k$).
4. **Theorem 6.2 (Dimension-Independent Quadratic Schmidt Ball & Bloch Projection-Frame Bounds):** Establishes the first dimension-independent quadratic Schmidt ball $I_{d_A d_B} + (k^2 + 2k - 1)\rho \in \mathrm{SN}_k$ for all $d_A, d_B, k \ge 1$ (breaking the linear $2k$ and $k + 1$ barriers for all $k \ge 2$ and quadratically upgrading *Quantum* 10, 2260, 2026, Theorem 5 across all $k \ge 1$), plus a concise Bloch-sphere projection-frame proof of the sharp two-qutrit ball $I_9 + 15\rho \in \mathrm{SN}_2$ and constructive two-ququart ball $I_{16} + \frac{38}{3}\rho \in \mathrm{SN}_2$ (noting that at $k = 2$, Nistal's unreviewed 3 Dec 2026 manuscript obtains the sharp universal radius $14$).

## Verification Suite (Partial Lean 4 Formalization + Python Checks)

```bash
# Exact rational/symbolic verifier (AST-audited zero-float)
python verify/verify_zero_float.py

# 50-digit working-precision checks (Tables 1 and 2)
python verify/hp_check.py

# Regression and full-matrix reconstruction pytest suite
pytest -q -W error tests/test_suite.py

# Partial Lean 4.36.0 formalization of 16 cleared Int/QNonneg algebraic lemmas (axioms subset of {propext, Quot.sound})
cd lean && lake build --wfail && lake env lean AuditAxioms.lean && lake env leanchecker --fresh ClarisseSchmidtBalls

# Publication figures and automated TeX-to-code parity audit
python scripts/make_figures.py
python scripts/check_tex_parity.py
```

## License

MIT License (see `LICENSE`).
