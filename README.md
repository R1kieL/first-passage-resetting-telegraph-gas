# The rightmost particle in a first-passage resetting telegraph gas

At the first hit on a single right-hand wall, all particles return to the origin and redraw their directions. Where is the leader if the gas is observed at a random stationary time?

[Working manuscript](output/pdf/stationary_leader.pdf) · [LaTeX source](paper/stationary_leader.tex) · [Verification and figure code](verify.py)

## Results

The particles have constant speed $v$, independent Poisson velocity reversals of rate $\gamma$, and equally likely initial signs. The negative half-line is open. In units of a persistence length $\ell=v/\gamma$, the wall distance is $a=b/\ell$. A stationary gas exists for $N\geq3$. Equations (1)–(3) give its leader CDF for every position, including the negative half-line, by integrals with specified Bessel kernels.

- At fixed $a$, the leader becomes uniform between the origin and the wall. With $q=e^{-a}/2$, the total variation error has order $(1-q)^N/N$.
- Let $L=\log(N/2)$ and $a/L\to c>0$. At a fraction $0<y<1$ of the wall distance the limiting CDF is $h(cy)/h(c)$, with $h(z)=z$ up to $z=1$ and $h(z)=(1+z^2)/2$ above one.
- The wall-side half then has probability $1/2$ for $c\leq1$ and $3/5$ for $c=2$. Taking the Brownian limit before the large-population limit gives $3/4$.
- The paper also gives the delay distribution near the fastest possible wall hit and the asymptotic probability $2^{1-N}$ that all particles occupy the nonpositive half-line at fixed $a$.

For eight particles at $a=2$, the finite-size CDF gives probability 0.5143643 for the wall-side half. Direct integration of occupation along 100,000 independently simulated cycles gives 0.5143163 with standard error 0.0006589. Finite systems can put the leader left of the reset point.

## Reproduction

Use Python 3.12 and Tectonic. These commands run from the project root in PowerShell.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify.py --figure
tectonic --outdir output/pdf paper/stationary_leader.tex
~~~

On POSIX use the interpreter in the virtual environment's bin directory. Numerical checks can also run without the figure option. The code compares first-passage transforms, finite-population and Brownian CDFs, critical timing, and two independent regenerative trajectory experiments. The time spent on each straight trajectory segment is integrated exactly. Large populations in the figure use numerical quadrature of the finite-size CDF.

For an existing Python environment with the dependencies installed, the callable function is named **stationary_cdf** and takes the population, dimensionless wall distance and dimensionless position in that order. The public figure source is [the vector PDF included by the manuscript](paper/figures/stationary_leader.pdf).

This working manuscript and its code were developed with OpenAI Codex. Prior work on the Brownian resetting gas, one-particle telegraph boundaries, fastest arrivals and purely ballistic walks is credited in the paper. The scope here is the stationary rightmost position under endogenous, instantaneous collective resetting.

## Citation and automated verification

[![Reproduce paper](https://github.com/R1kieL/first-passage-resetting-telegraph-gas/actions/workflows/reproduce.yml/badge.svg?branch=main)](https://github.com/R1kieL/first-passage-resetting-telegraph-gas/actions/workflows/reproduce.yml?query=branch%3Amain)

**Manuscript.** *The rightmost particle in a first-passage resetting telegraph gas* (2026). AI-assisted working manuscript, v0.1. The manuscript has no author byline. [Versioned PDF](https://github.com/R1kieL/first-passage-resetting-telegraph-gas/blob/v0.1/output/pdf/stationary_leader.pdf) · [Manuscript BibTeX](CITATION.bib)

**Code.** GitHub’s **Cite this repository** exports the citation for the v0.1 verification code, credited to R1kieL. [Machine-readable citation](CITATION.cff)

On pushes to `main` and on pull requests, Actions runs the numerical checks, regenerates the vector figure, and compiles the paper from source. It compares the extracted text and every page rendered at 96 dpi with the committed PDF. A successful run provides the rebuilt manuscript, its SHA-256 checksum and the build environment for 30 days. The versioned PDF above remains available independently of these runs.

## License

The manuscript, its LaTeX source, the original figures, and the documentation are licensed under CC BY 4.0, with attribution to R1kieL. The Python verification and figure-generation code is licensed under the MIT License. [Full license terms](LICENSE)
