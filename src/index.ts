/**
 * statistical-inference-toolkit
 *
 * A small, dependency-free library of numerical statistics routines
 * implemented from first principles: descriptive statistics, a
 * nonparametric rank correlation test, a nonparametric k-sample test,
 * and the special-function machinery (log-gamma, incomplete gamma,
 * normal / chi-squared CDFs) needed to turn test statistics into
 * p-values.
 *
 * No runtime dependencies. Every function is self-contained and can be
 * copied out individually if needed.
 */

// ---------------------------------------------------------------------------
// Descriptive statistics
// ---------------------------------------------------------------------------

/** Arithmetic mean of a sample. Returns 0 for an empty array. */
export function mean(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((sum, v) => sum + v, 0) / values.length;
}

/**
 * Sample standard deviation (Bessel-corrected, divides by n-1).
 * Returns 0 for samples with fewer than 2 observations.
 */
export function std(values: number[]): number {
  if (values.length < 2) return 0;
  const m = mean(values);
  const variance =
    values.reduce((sum, v) => sum + (v - m) ** 2, 0) / (values.length - 1);
  return Math.sqrt(variance);
}

/** Median of a sample (average of the two middle values for even-length arrays). */
export function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1] + sorted[mid]) / 2
    : sorted[mid];
}

// ---------------------------------------------------------------------------
// Rank transform (shared by Spearman and Kruskal-Wallis)
// ---------------------------------------------------------------------------

/**
 * Convert values to ranks (1-indexed), assigning tied values the average
 * of the ranks they span (the standard "mid-rank" tie-handling method).
 */
function rankValues(values: number[]): number[] {
  const indexed = values.map((v, i) => ({ v, i }));
  indexed.sort((a, b) => a.v - b.v);
  const ranks = new Array<number>(values.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j < indexed.length && indexed[j].v === indexed[i].v) j++;
    const avgRank = (i + j - 1) / 2 + 1;
    for (let k = i; k < j; k++) ranks[indexed[k].i] = avgRank;
    i = j;
  }
  return ranks;
}

// ---------------------------------------------------------------------------
// Correlation and hypothesis tests
// ---------------------------------------------------------------------------

export interface SpearmanResult {
  /** Spearman's rank correlation coefficient, in [-1, 1]. */
  rho: number;
  /** Two-tailed p-value (t-distribution approximation). */
  pValue: number;
  /** Number of paired observations used. */
  n: number;
}

/**
 * Spearman rank correlation coefficient.
 *
 * Computes Pearson correlation on the rank-transformed data (mid-ranks
 * for ties), then approximates significance via the classic large-sample
 * t-approximation:
 *
 *   t = rho * sqrt((n - 2) / (1 - rho^2)),  df = n - 2
 *   p = 2 * (1 - Phi(|t|))
 *
 * where Phi is the standard normal CDF. This is an approximation (exact
 * Spearman significance requires permutation or exact tables for small
 * n), but it is standard practice and accurate for moderate-to-large n.
 */
export function spearmanCorrelation(x: number[], y: number[]): SpearmanResult {
  const n = Math.min(x.length, y.length);
  if (n < 3) return { rho: 0, pValue: 1, n };

  const rx = rankValues(x.slice(0, n));
  const ry = rankValues(y.slice(0, n));

  const mx = mean(rx);
  const my = mean(ry);

  let numerator = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = rx[i] - mx;
    const dy = ry[i] - my;
    numerator += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }

  const denominator = Math.sqrt(dx2 * dy2);
  const rho = denominator === 0 ? 0 : numerator / denominator;

  // t-distribution approximation for the two-tailed p-value.
  const t = rho * Math.sqrt((n - 2) / (1 - rho * rho + 1e-15));
  const pValue = 2 * (1 - normalCDF(Math.abs(t)));

  return { rho, pValue, n };
}

export interface KruskalWallisResult {
  /** The Kruskal-Wallis H statistic. */
  H: number;
  /** p-value from the chi-squared approximation to H's null distribution. */
  pValue: number;
  /** Degrees of freedom (number of groups - 1). */
  df: number;
}

/**
 * Kruskal-Wallis H-test: a nonparametric one-way ANOVA that tests whether
 * samples from k independent groups originate from the same distribution.
 *
 * All observations across groups are pooled and rank-transformed (with
 * mid-ranks for ties), then:
 *
 *   H = (12 / (N(N+1))) * sum_i(R_i^2 / n_i) - 3(N+1)
 *
 * where R_i is the rank-sum of group i, n_i its size, and N the total
 * number of observations. Under the null hypothesis H is approximately
 * chi-squared distributed with (k - 1) degrees of freedom.
 */
export function kruskalWallis(groups: number[][]): KruskalWallisResult {
  const filtered = groups.filter((g) => g.length > 0);
  const k = filtered.length;
  if (k < 2) return { H: 0, pValue: 1, df: 0 };

  const pooled: { value: number; group: number }[] = [];
  for (let gi = 0; gi < k; gi++) {
    for (const v of filtered[gi]) {
      pooled.push({ value: v, group: gi });
    }
  }
  const N = pooled.length;
  if (N < 3) return { H: 0, pValue: 1, df: k - 1 };

  pooled.sort((a, b) => a.value - b.value);

  // Mid-rank assignment on the pooled, sorted observations.
  const ranks = new Array<number>(N);
  let i = 0;
  while (i < N) {
    let j = i;
    while (j < N && pooled[j].value === pooled[i].value) j++;
    const avgRank = (i + j - 1) / 2 + 1;
    for (let m = i; m < j; m++) ranks[m] = avgRank;
    i = j;
  }

  const groupRankSums = new Array<number>(k).fill(0);
  const groupSizes = new Array<number>(k).fill(0);
  for (let idx = 0; idx < N; idx++) {
    groupRankSums[pooled[idx].group] += ranks[idx];
    groupSizes[pooled[idx].group]++;
  }

  let H = 0;
  for (let gi = 0; gi < k; gi++) {
    const ni = groupSizes[gi];
    if (ni === 0) continue;
    H += (groupRankSums[gi] * groupRankSums[gi]) / ni;
  }
  H = (12 / (N * (N + 1))) * H - 3 * (N + 1);

  const df = k - 1;
  const pValue = 1 - chiSquaredCDF(H, df);

  return { H, pValue, df };
}

// ---------------------------------------------------------------------------
// Distribution functions (no external dependencies)
// ---------------------------------------------------------------------------

/**
 * Standard normal CDF, Phi(x).
 *
 * Computed as Phi(x) = 0.5 * (1 + erf(x / sqrt(2))), using the
 * Abramowitz & Stegun 7.1.26 rational approximation for erf
 * (max absolute error ~1.5e-7):
 *
 *   erf(z) ~= 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-z^2),
 *   t = 1 / (1 + p*z),  z = |x| / sqrt(2)
 */
export function normalCDF(x: number): number {
  if (x < -8) return 0;
  if (x > 8) return 1;

  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const p = 0.3275911;

  const sign = x < 0 ? -1 : 1;
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1.0 / (1.0 + p * z);
  const erf =
    1.0 - ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t * Math.exp(-z * z);

  return 0.5 * (1.0 + sign * erf);
}

/**
 * Chi-squared CDF for x >= 0 with k degrees of freedom, expressed via the
 * regularized lower incomplete gamma function:
 *
 *   F(x; k) = P(k/2, x/2)
 */
export function chiSquaredCDF(x: number, k: number): number {
  if (x <= 0 || k <= 0) return 0;
  return regularizedGammaP(k / 2, x / 2);
}

/**
 * Regularized lower incomplete gamma function, P(a, x) = gamma(a, x) / Gamma(a).
 *
 * Uses a direct series expansion when x <= a + 1 (converges quickly in
 * that regime), and falls back to computing the complementary function
 * Q(a, x) = 1 - P(a, x) via a continued fraction when x is large relative
 * to a (where the series would converge too slowly).
 */
export function regularizedGammaP(a: number, x: number): number {
  if (x < 0) return 0;
  if (x === 0) return 0;

  if (x > a + 1) {
    return 1 - regularizedGammaQ(a, x);
  }

  const lnGammaA = lnGamma(a);

  let sum = 1 / a;
  let term = 1 / a;
  for (let n = 1; n < 200; n++) {
    term *= x / (a + n);
    sum += term;
    if (Math.abs(term) < Math.abs(sum) * 1e-12) break;
  }

  return sum * Math.exp(-x + a * Math.log(x) - lnGammaA);
}

/**
 * Regularized upper incomplete gamma function, Q(a, x) = 1 - P(a, x),
 * computed via a continued fraction expansion using the modified Lentz
 * algorithm. This converges quickly precisely in the regime (x > a + 1)
 * where the series form of P(a, x) converges too slowly.
 */
export function regularizedGammaQ(a: number, x: number): number {
  const lnGammaA = lnGamma(a);
  const tiny = 1e-30;

  // Modified Lentz's method: C_0 must start at (an approximation of) the
  // reciprocal of the smallest representable value, so that the first
  // "an / C" term is negligible rather than exploding.
  let C = 1 / tiny;
  let D = 1 / (x + 1 - a);
  let f = D;

  for (let n = 1; n < 200; n++) {
    const an = n * (a - n);
    const bn = x + 2 * n + 1 - a;
    D = bn + an * D;
    if (Math.abs(D) < tiny) D = tiny;
    C = bn + an / C;
    if (Math.abs(C) < tiny) C = tiny;
    D = 1 / D;
    const delta = C * D;
    f *= delta;
    if (Math.abs(delta - 1) < 1e-12) break;
  }

  return Math.exp(-x + a * Math.log(x) - lnGammaA) * f;
}

/**
 * Natural log of the gamma function, ln Gamma(x), via the Lanczos
 * approximation (g = 7, 9-term coefficient series). Uses the reflection
 * formula for x < 0.5 to maintain accuracy near/below zero.
 */
export function lnGamma(x: number): number {
  const g = 7;
  const coefficients = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];

  if (x < 0.5) {
    // Reflection formula: Gamma(x) * Gamma(1-x) = pi / sin(pi*x)
    return Math.log(Math.PI / Math.sin(Math.PI * x)) - lnGamma(1 - x);
  }

  x -= 1;
  let a = coefficients[0];
  const t = x + g + 0.5;
  for (let i = 1; i < g + 2; i++) {
    a += coefficients[i] / (x + i);
  }
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}
