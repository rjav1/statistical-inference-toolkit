import { describe, it, expect } from "vitest";
import {
  mean,
  std,
  median,
  spearmanCorrelation,
  kruskalWallis,
  normalCDF,
  chiSquaredCDF,
  lnGamma,
  regularizedGammaP,
  regularizedGammaQ,
} from "../src/index";

describe("descriptive statistics", () => {
  it("computes the mean", () => {
    expect(mean([1, 2, 3, 4, 5])).toBeCloseTo(3, 10);
    expect(mean([])).toBe(0);
  });

  it("computes the sample standard deviation", () => {
    // Classic worked example: {2, 4, 4, 4, 5, 5, 7, 9}, mean = 5.
    // Sum of squared deviations = 9+1+1+1+0+0+4+16 = 32.
    // Sample variance (n-1 = 7) = 32/7 ≈ 4.5714 -> sample sd ≈ 2.13809.
    const values = [2, 4, 4, 4, 5, 5, 7, 9];
    expect(std(values)).toBeCloseTo(2.13809, 4);
    expect(std([5])).toBe(0);
  });

  it("computes the median", () => {
    expect(median([5, 3, 1, 4, 2])).toBe(3);
    expect(median([1, 2, 3, 4])).toBe(2.5);
    expect(median([])).toBe(0);
  });
});

describe("normalCDF", () => {
  it("matches known standard normal CDF values", () => {
    expect(normalCDF(0)).toBeCloseTo(0.5, 4);
    expect(normalCDF(1.96)).toBeCloseTo(0.975, 3);
    expect(normalCDF(-1.96)).toBeCloseTo(0.025, 3);
    expect(normalCDF(1.6449)).toBeCloseTo(0.95, 3);
  });

  it("saturates far in the tails", () => {
    expect(normalCDF(-10)).toBe(0);
    expect(normalCDF(10)).toBe(1);
  });
});

describe("lnGamma", () => {
  it("matches ln((n-1)!) for integer arguments", () => {
    // Gamma(5) = 4! = 24
    expect(lnGamma(5)).toBeCloseTo(Math.log(24), 6);
    // Gamma(1) = Gamma(2) = 1
    expect(lnGamma(1)).toBeCloseTo(0, 6);
    expect(lnGamma(2)).toBeCloseTo(0, 6);
    // Gamma(6) = 5! = 120
    expect(lnGamma(6)).toBeCloseTo(Math.log(120), 6);
  });

  it("matches Gamma(0.5) = sqrt(pi) via the reflection formula", () => {
    expect(lnGamma(0.5)).toBeCloseTo(Math.log(Math.sqrt(Math.PI)), 6);
  });
});

describe("regularized incomplete gamma", () => {
  it("P and Q sum to 1", () => {
    const a = 3.5;
    const x = 4.2;
    expect(regularizedGammaP(a, x) + regularizedGammaQ(a, x)).toBeCloseTo(1, 8);
  });

  it("P(a, 0) = 0 and P(a, x) -> 1 for large x", () => {
    expect(regularizedGammaP(2, 0)).toBe(0);
    expect(regularizedGammaP(2, 50)).toBeCloseTo(1, 6);
  });
});

describe("chiSquaredCDF", () => {
  it("matches the standard df=1 critical value (0.95 at x=3.841)", () => {
    expect(chiSquaredCDF(3.841, 1)).toBeCloseTo(0.95, 2);
  });

  it("matches the standard df=2 critical value (0.95 at x=5.991)", () => {
    expect(chiSquaredCDF(5.991, 2)).toBeCloseTo(0.95, 2);
  });

  it("is 0 for non-positive x or df", () => {
    expect(chiSquaredCDF(0, 1)).toBe(0);
    expect(chiSquaredCDF(1, 0)).toBe(0);
  });
});

describe("spearmanCorrelation", () => {
  it("returns rho = 1 for a perfectly increasing relationship", () => {
    const x = [1, 2, 3, 4, 5];
    const y = [10, 20, 30, 40, 50];
    expect(spearmanCorrelation(x, y).rho).toBeCloseTo(1, 8);
  });

  it("returns rho = -1 for a perfectly decreasing relationship", () => {
    const x = [1, 2, 3, 4, 5];
    const y = [50, 40, 30, 20, 10];
    expect(spearmanCorrelation(x, y).rho).toBeCloseTo(-1, 8);
  });

  it("matches a hand-computed rho via the tied-rank difference formula", () => {
    // No ties present, so rho = 1 - 6*sum(d^2) / (n*(n^2-1)) applies exactly.
    // ranks(x) = [1,2,3,4,5], ranks(y) = [2,1,4,3,5]
    // d = [-1,1,-1,1,0] -> sum(d^2) = 4
    // rho = 1 - 6*4/(5*24) = 1 - 24/120 = 0.8
    const x = [10, 20, 30, 40, 50];
    const y = [20, 10, 40, 30, 50];
    const result = spearmanCorrelation(x, y);
    expect(result.rho).toBeCloseTo(0.8, 8);
    expect(result.n).toBe(5);
  });
});

describe("kruskalWallis", () => {
  it("matches a hand-computed H for three cleanly separated groups", () => {
    // Groups with no overlap and no ties -> ranks are exactly 1..9 in order.
    // Group A ranks: 1,2,3 (sum=6); Group B ranks: 4,5,6 (sum=15);
    // Group C ranks: 7,8,9 (sum=24). N=9, n_i=3 each.
    // H = (12/(9*10)) * (6^2/3 + 15^2/3 + 24^2/3) - 3*10
    //   = (12/90) * (12 + 75 + 192) - 30 = 37.2 - 30 = 7.2
    const groups = [
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9],
    ];
    const result = kruskalWallis(groups);
    expect(result.H).toBeCloseTo(7.2, 6);
    expect(result.df).toBe(2);
    // Strong separation -> should be a small p-value.
    expect(result.pValue).toBeLessThan(0.05);
  });

  it("returns H ≈ 0 when group distributions are identical", () => {
    const groups = [
      [1, 2, 3, 4],
      [1, 2, 3, 4],
      [1, 2, 3, 4],
    ];
    const result = kruskalWallis(groups);
    expect(result.H).toBeCloseTo(0, 6);
    expect(result.pValue).toBeCloseTo(1, 6);
  });
});
