#!/usr/bin/env python3
"""
Layer 5: Automated TeX-to-Code Parity, Typography, and Branding Audit.

Checks:
1. Parses actual numerical cells from Table 1 (tab:c22-grid) and Table 2 (tab:balls)
   in paper/main.tex and verifies digit-for-digit agreement with 50-digit mpmath
   and exact rational formulas.
2. Verifies exact rational benchmark numbers in prose and Appendix A.
3. Audits paper/main.tex and paper/main.pdf (via pdftotext if present) for:
   - Canonical author spelling 'Lluis Eriksson' (zero accented variants)
   - Zero em/en/double dashes in public prose (outside code/verbatim CLI flags)
   - Zero LaTeX warnings, Overfull/Underfull hbox/vbox in paper/main.log.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
import mpmath as mp

mp.mp.dps = 50


def exact_c22_numeric(k: int, m: int, eps: mp.mpf) -> mp.mpf:
    """Exact global minimum of beta_C22(|psi_{k,m}(eps)>; k) over Endpoint 1 and Endpoint 2."""
    kk = mp.mpf(k)
    mm = mp.mpf(m)
    scale = kk + mm * eps**2
    A = (kk**2 - 1) / kk
    B = 2 * kk

    # Endpoint 1: V = Y^2, minimize (A t^2 + B t + (k-1)) / (2*eps*t - (k-1)*eps^2) over t > (k-1)*eps/2
    c1 = -(kk - 1) * eps
    # Set z = 2t + c1 > 0 => t = (z - c1)/2
    # Numerator in z: A/4 * z^2 + (B/2 - A*c1/2) z + (A*c1^2/4 - B*c1/2 + (k-1))
    a1 = A / 4
    d1 = A * c1**2 / 4 - B * c1 / 2 + (kk - 1)
    b1 = B / 2 - A * c1 / 2
    z1 = mp.sqrt(d1 / a1)
    val1 = scale / eps * (b1 + 2 * mp.sqrt(a1 * d1))

    # Endpoint 2: V = Y^2/m, minimize (A t^2 + B t + (k - 1/m)) / (2*eps*t + eps^2*(1 - k/m))
    c2 = eps * (1 - kk / mm)
    a2 = A / 4
    d2 = A * c2**2 / 4 - B * c2 / 2 + (kk - 1 / mm)
    b2 = B / 2 - A * c2 / 2
    t2_opt = (mp.sqrt(d2 / a2) - c2) / 2
    if t2_opt > 0:
        val2 = scale / eps * (b2 + 2 * mp.sqrt(a2 * d2))
    else:
        # Boundary t = 0 (only feasible if c2 > 0)
        val2 = scale * (kk - 1 / mm) / (eps * c2) if c2 > 0 else mp.inf

    return min(val1, val2)


def exact_qk_opt(k: int, m: int, eps: mp.mpf) -> mp.mpf:
    """Exact minimum of beta_{Q_k}(k, m; eps, u) over u > m*(k-1)*eps/(2k)."""
    kk = mp.mpf(k)
    mm = mp.mpf(m)
    scale = kk + mm * eps**2
    # Numerator: A u^2 + B u + C; Denominator: m*eps*(2k u - r)
    A = kk * (kk**2 - 1)
    B = 2 * kk**2 * mm
    C = mm * (kk - 1)
    r = mm * (kk - 1) * eps
    # Let z = 2k u - r > 0 => u = (z + r)/(2k)
    az = A / (4 * kk**2)
    bz = (A * r) / (2 * kk**2) + B / (2 * kk)
    cz = (A * r**2) / (4 * kk**2) + (B * r) / (2 * kk) + C
    return scale / (mm * eps) * (bz + 2 * mp.sqrt(az * cz))


def extract_table_rows(tex: str, label: str) -> list[list[str]]:
    idx = tex.find(f"\\label{{{label}}}")
    assert idx != -1, f"Missing table label {label}"
    end_idx = tex.find("\\end{tabular}", idx)
    assert end_idx != -1, f"Missing end tabular after {label}"
    block = tex[idx:end_idx]
    mid = block.find("\\midrule")
    bot = block.find("\\bottomrule")
    assert mid != -1 and bot != -1, f"Missing rules in table {label}"
    body = block[mid + len("\\midrule"):bot]
    rows: list[list[str]] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if line.endswith("\\\\"):
            line = line[:-2].strip()
        cells = [c.strip() for c in line.split("&")]
        rows.append(cells)
    return rows


def check_table1(tex: str) -> int:
    rows = extract_table_rows(tex, "tab:c22-grid")
    assert len(rows) == 11, f"Expected 11 rows in tab:c22-grid, got {len(rows)}"
    for row in rows:
        assert len(row) == 11, f"Expected 11 cols, got {len(row)}: {row}"
        k = int(row[0])
        m = int(row[1])
        d = int(row[2])
        assert d == k + m
        eps_str = row[3].strip("$")
        eps_frac = Fraction(eps_str)
        assert eps_frac == Fraction(1, 10 * k * m)
        eps = mp.mpf(eps_frac.numerator) / mp.mpf(eps_frac.denominator)

        kk = mp.mpf(k)
        mm = mp.mpf(m)
        c22_asymp = kk**2 + (kk - 1) * mp.sqrt(kk * (kk + 1))
        qk_asymp = kk**2 + (kk - 1) * mp.sqrt(kk * (kk + 1) / mm)
        asymp_ratio = qk_asymp / c22_asymp
        bq_opt = exact_qk_opt(k, m, eps)
        bc_lb = (kk + mm * eps**2) / (kk * eps) * c22_asymp
        bc_exact = exact_c22_numeric(k, m, eps)
        fin_ratio = bq_opt / bc_exact

        expected = [c22_asymp, qk_asymp, asymp_ratio, bq_opt, bc_lb, bc_exact, fin_ratio]
        for col_i, val in enumerate(expected, start=4):
            tex_str = row[col_i]
            fmt_str = mp.nstr(val, 20)
            # Round to 6 decimal places via mpmath exact formatting
            # Check |parsed - val| <= 5.01e-7
            parsed = mp.mpf(tex_str)
            err = abs(parsed - val)
            assert err < mp.mpf("5.01e-7"), (
                f"Table 1 mismatch at (k={k},m={m}) col {col_i}: tex={tex_str}, exact={fmt_str}, err={err}"
            )
    return len(rows)


def check_table2(tex: str) -> int:
    rows = extract_table_rows(tex, "tab:balls")
    assert len(rows) == 6, f"Expected 6 rows in tab:balls, got {len(rows)}"
    for row in rows:
        assert len(row) == 8, f"Expected 8 cols, got {len(row)}: {row}"
        k = int(row[0])
        kk = mp.mpf(k)
        cont_inf = 2 * kk**2 - 1 + 2 * kk * mp.sqrt(kk**2 - 1)
        disc_min = 2 * (2 * k**2 - 1)
        gap = mp.mpf(1) / cont_inf
        quad_ball = k**2 + 2 * k - 1
        prior_2k = 2 * k
        prior_k1 = k + 1

        if k == 1:
            assert "1^+" in row[1], f"Expected limiting infimum marker 1^+ at k=1, got {row[1]}"
        else:
            m_eff = kk + mp.sqrt(kk**2 - 1)
            assert abs(mp.mpf(row[1]) - m_eff) < mp.mpf("5.01e-7")
        assert abs(mp.mpf(row[2]) - cont_inf) < mp.mpf("5.01e-7")
        assert int(row[3]) == disc_min
        assert abs(mp.mpf(row[4]) - gap) < mp.mpf("5.01e-7")
        assert int(row[5]) == quad_ball
        assert int(row[6]) == prior_2k
        assert int(row[7]) == prior_k1
    return len(rows)


def check_prose_and_branding(tex: str, pdf_path: Path, log_path: Path) -> None:
    # 1. Canonical author spelling
    assert "\\author{Lluis Eriksson}" in tex, "Canonical author missing!"
    assert "Llu\u00eds" not in tex, "Accented author found in main.tex!"
    assert "Llu\\'i" not in tex, "LaTeX-accented author found in main.tex!"

    # 2. Zero Unicode em/en dashes anywhere in main.tex
    assert "\u2013" not in tex, "Unicode en-dash found in main.tex!"
    assert "\u2014" not in tex, "Unicode em-dash found in main.tex!"
    assert "---" not in tex, "Triple dash found in main.tex!"

    # 3. Zero double-dashes outside verbatim / \texttt{...} CLI flags (--wfail, --fresh)
    in_verbatim = False
    for lineno, line in enumerate(tex.splitlines(), start=1):
        if "\\begin{verbatim}" in line:
            in_verbatim = True
            continue
        if "\\end{verbatim}" in line:
            in_verbatim = False
            continue
        if in_verbatim or line.lstrip().startswith("%"):
            continue
        cleaned = re.sub(r"\\texttt\{[^}]*\}", "", line)
        assert "--" not in cleaned, f"Double dash in prose at line {lineno}: {line}"

    # 4. Exact rational benchmark strings and arithmetic consistency in Appendix A
    for token in [
        "\\frac{139}{16}", "\\frac{14}{101}", "\\frac{14039}{224}",
        "61009", "75264", "\\frac{38}{3}",
        "51}{55}", "33}{35}", "86642}{105821}", "862084}{999271}",
    ]:
        assert token in tex, f"Expected exact certificate token missing from main.tex: {token}"
    assert Fraction(139, 16) / Fraction(14, 101) == Fraction(14039, 224)
    assert "7}{505}" not in tex, "Stale factor-of-10 typo 7/505 found in main.tex!"

    # 5. Check main.log if present
    if log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="replace")
        bad_patterns = [
            r"LaTeX Warning:",
            r"Package .* Warning:",
            r"Overfull \\[hv]box",
            r"Underfull \\[hv]box",
            r"Undefined control sequence",
            r"multiply defined",
        ]
        for pat in bad_patterns:
            m = re.search(pat, log_txt)
            assert m is None, f"LaTeX log issue matched /{pat}/: {m.group(0)}"

    # 6. Check main.pdf text via pdftotext if available
    if pdf_path.exists() and shutil.which("pdftotext"):
        proc = subprocess.run(
            ["pdftotext", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            pdf_txt = proc.stdout
            assert "Lluis Eriksson" in pdf_txt, "Author missing from PDF text!"
            assert "Llu\u00eds" not in pdf_txt, "Accented author found in PDF text!"
            assert "\u2013" not in pdf_txt, "En-dash found in PDF text!"
            assert "\u2014" not in pdf_txt, "Em-dash found in PDF text!"


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    tex_path = repo_root / "paper" / "main.tex"
    pdf_path = repo_root / "paper" / "main.pdf"
    log_path = repo_root / "paper" / "main.log"
    tex = tex_path.read_text(encoding="utf-8")

    n1 = check_table1(tex)
    n2 = check_table2(tex)
    check_prose_and_branding(tex, pdf_path, log_path)
    print(f"TEX_PARITY_ALL_PASS (Table1={n1} rows, Table2={n2} rows, branding/dash/log clean)")


if __name__ == "__main__":
    main()
