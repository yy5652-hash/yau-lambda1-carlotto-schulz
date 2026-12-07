# λ₁ = 2q − 1 for Carlotto–Schulz hypersurfaces, all q ≥ 2 (computer-assisted, conditional)

**Yi Yu**, New York University

Zenodo: [doi:10.5281/zenodo.24910822](https://doi.org/10.5281/zenodo.24910822). 📄 **PDF:** [main.pdf](main.pdf) (9 pages). Source: [PAPER.tex](PAPER.tex).

**Result.** For every q ≥ 2, the Carlotto–Schulz embedded minimal hypersurface M_q ≅ S^(q−1)×S^(q−1)×S¹ ⊂ S^(2q) satisfies Yau's first-eigenvalue conjecture λ₁(M_q) = 2q − 1, under (H1) Perdomo's criterion (arXiv:2508.09104, Thm 5.1) and (H2) identification of M_q with the locally unique normalized profile in the verified shooting interval.

**Method.** Interval Newton and rigorous Taylor integration certify z′(T) > 0 for 2 ≤ q ≤ 301; the rescaling ε = 1/q gives a system regular at ε = 0 and one uniform certificate for all q ≥ 302 (z′(T) ≥ 3.26√q; an independent checker gives ≥ 3.452335√q).

## Files
- `check_q.py`, `results/` — certification for 2 ≤ q ≤ 301 and logs.
- `anc/check_tail.py`, `anc/check_tail_indep.py` — the q ≥ 302 certificate (two independent checkers) and logs.
- `uniq_scan.py` — shooting-function uniqueness scan.

## AI use
Anthropic Claude Code (Claude Opus) and OpenAI Codex (GPT-6.2) were used for derivations, programs, checking and drafting. The author is responsible for the content.

## License
CC BY 4.0 for the paper and README; MIT for the programs (see `LICENSE`).
