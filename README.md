# Complete Ground-State Exhaustion, Thermal Screening, and Pinning Transitions in Non-Abelian Kitaev Quantum Doubles on the Plane

**Preprint DOI:** [10.5281/zenodo.25649497](https://doi.org/10.5281/zenodo.25649497)

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem, Jerusalem, Israel; work done while in research partnership with Axia, BRAG Research Partnership)

## Overview

This repository contains the LaTeX source, compiled PDF, six publication-grade vector figures, live-verified bibliography metadata, and self-contained verification script for *Complete Ground-State Exhaustion, Thermal Screening, and Pinning Transitions in Non-Abelian Kitaev Quantum Doubles on the Plane*.

We establish complete algebraic ground-state exhaustion, positive-temperature uniqueness, and sharp perturbation and pinning phase diagrams for Kitaev quantum double models $D(G)$ on the infinite square lattice for arbitrary finite groups $G$, including non-Abelian groups:

1. **Complete non-Abelian ground-state exhaustion (Theorem 1):** Using a cofinal boundary-stabilizer algebra $\mathcal{C}_n$ and an exact one-layer annular isometry, local energy minimization $\omega(X^*[H,X]) \ge 0$ alone classifies every algebraic ground state into finite-defect trace-class densities across the $\sum_{[t]}|\widehat{Z}_t|$ irreducible anyon sectors without localization or cone-selection hypotheses.
2. **Positive-temperature uniqueness and exponential area screening (Theorem 2):** At every finite inverse temperature $\beta \ge 0$, there is a unique $(\tau, \beta)$-KMS state with explicit exponential area screening bounds.
3. **Sharp separated-disk stability and $D(S_3)$ dyon crossing (Theorems 3--4):** Optimal vacuum gap $2(m - 2\epsilon)$ on separated disks ($\epsilon < m/2$), plus an exact $D(S_3)$ cycle-dyon crossing between $(1,1)$ and $(0,2)$ channels with $6$-qubit Quantinuum H2 Ramsey forecasts.
4. **Overlapping form-bound, spectral-flow exhaustion, and periodic blocked hopping (Theorems 5--6):** Exhaustion under local form bounds and arbitrary weak quasi-local perturbations via Nachtergaele--Sims--Young spectral flow, together with periodic two-layer blocked hopping eliminating every charged ground state while keeping the vacuum uniquely gapped through exact gap closure at $\epsilon = m/4$.
5. **Pinning transitions, zero-row-cost continua, two-pin binding, and third-addition bounds (Theorems 7--10, Corollary 1, Proposition 1):** Exact single- and multi-row pinning thresholds showing non-Abelian $(1,2)$ mixed vacuum lowering strictly below the two-star threshold, a zero-row-cost transition separating a gapless unique vacuum from a continuum of pairwise inequivalent pure ground states (gapped whenever $\sup\{D_l : D_l < A\} < A$), exact two-pin second-star binding $v_c(R) = 2/R + \mathcal{I}/R^2 + o(R^{-2})$ ($\mathcal{I} = 1.162201$), and the universal hard-core third-addition bound $E_s - E_{s-1} \ge E_3 - E_2 \ge \lambda_3$ with the $q=2$ odd-sector parity transition at $v_* = 5.570081$.

## Repository Contents

- `tex/main.tex` — Complete self-contained LaTeX manuscript (10 Theorems, 1 Corollary, 1 Proposition, linked Table of Notation).
- [`tex/main.pdf`](tex/main.pdf) — Compiled manuscript.
- `tex/figures/*.pdf` — Six vector PDF figures regenerated from `code/verify_and_plot.py`.
- `code/verify_and_plot.py` — Independent `python-flint` ARB, exact $1{,}296$-state $D(S_3)$ disk, Verlinde Gibbs, $64$/$128$-dimensional Trotter circuit, two-sided quadratic $\delta_R(v)$, and sparse-chamber verification and figure-generation script.
- `data/verification_summary.json` — Machine-readable summary of all certified checks.
- `data/verified_refs.json` — Live-verified arXiv metadata and verbatim Quantinuum H2 extracts.

## Reproducibility

```bash
python code/verify_and_plot.py
cd tex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

## Math Brain Program

This work was carried out within the Math Brain program ([math-brain-public](https://github.com/yspennstate/math-brain-public)) and the Brain framework ([brain-framework-public](https://github.com/yspennstate/brain-framework-public)).
