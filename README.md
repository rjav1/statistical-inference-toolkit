# statistical-inference-toolkit

A small, dependency-free TypeScript library of numerical statistics
routines, implemented from first principles: descriptive statistics, a
nonparametric rank-correlation test, a nonparametric k-sample test, and
the special-function machinery (log-gamma, incomplete gamma, normal and
chi-squared CDFs) needed to turn test statistics into p-values.

Everything here is written from scratch against the underlying math —
no `jstat`, no `simple-statistics`, no bindings to R or SciPy. The goal
is a compact reference implementation that's easy to read, audit, and
port into any project that needs a few classical statistical routines
without pulling in a large stats package.

## Why implement this from scratch

Distributions like the normal CDF and the chi-squared CDF don't have
closed-form expressions — production statistics libraries approximate
them with rational polynomial fits or continued fractions. Implementing
these directly (rather than calling into a black-box package) is a good
way to understand *why* a p-value comes out the way it does: the
Lanczos series behind `lnGamma`, the series/continued-fraction split
behind the incomplete gamma function, and the rank-transform machinery
behind nonparametric tests are all worked examples of numerical methods
that show up throughout applied statistics and quantitative research.

## Implemented functions

| Function | Technique | Purpose |
|---|---|---|
| `mean` | direct summation | Arithmetic mean of a sample |
| `std` | two-pass, Bessel-corrected (n-1) | Sample standard deviation |
| `median` | sort + midpoint | Median of a sample |
| `spearmanCorrelation` | rank transform (mid-ranks for ties) + Pearson correlation of ranks; significance via t-approximation | Nonparametric monotonic correlation between two variables |
| `kruskalWallis` | pooled rank transform across groups; H statistic; chi-squared approximation for significance | Nonparametric k-sample test (rank-based one-way ANOVA) |
| `normalCDF` | Abramowitz & Stegun 7.1.26 rational approximation | Standard normal CDF, Φ(x) |
| `chiSquaredCDF` | expressed via the regularized lower incomplete gamma function | Chi-squared CDF for a given df |
| `regularizedGammaP` / `regularizedGammaQ` | series expansion (x ≤ a+1) and continued fraction / modified Lentz's method (x > a+1) | Regularized lower/upper incomplete gamma functions P(a,x), Q(a,x) |
| `lnGamma` | Lanczos approximation (g=7, 9-term series), with the reflection formula for x < 0.5 | ln Γ(x), used to compute the incomplete gamma functions without overflow |

## Usage

```ts
import {
  mean,
  std,
  median,
  spearmanCorrelation,
  kruskalWallis,
  normalCDF,
  chiSquaredCDF,
  lnGamma,
} from "statistical-inference-toolkit";

// Descriptive statistics on a synthetic sample
const sample = [2, 4, 4, 4, 5, 5, 7, 9];
mean(sample);   // 5
std(sample);    // ≈ 2.138 (sample standard deviation)
median(sample); // 4.5

// Spearman rank correlation between two numeric arrays
const x = [10, 20, 30, 40, 50];
const y = [20, 10, 40, 30, 50];
const { rho, pValue, n } = spearmanCorrelation(x, y);
// rho ≈ 0.8

// Kruskal-Wallis H-test across three independent samples
const groupA = [1, 2, 3];
const groupB = [4, 5, 6];
const groupC = [7, 8, 9];
const { H, pValue: kwP, df } = kruskalWallis([groupA, groupB, groupC]);
// H = 7.2, df = 2

// Distribution primitives
normalCDF(1.96);       // ≈ 0.975
chiSquaredCDF(3.841, 1); // ≈ 0.95
lnGamma(5);             // ≈ ln(24) ≈ 3.178
```

## Running the tests

Every function is validated against known reference values (standard
normal quantiles, chi-squared critical values, `Γ(5) = 4! = 24`, and
hand-computed Spearman/Kruskal-Wallis results on small textbook
datasets).

```bash
npm install
npm test
```

## Project layout

```
src/index.ts        — the library (single file, fully self-contained)
test/stats.test.ts  — vitest test suite with known-value assertions
```

## License

MIT
