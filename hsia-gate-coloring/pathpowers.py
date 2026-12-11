"""Table 1 (Chapter 2): spectral bounds on the path power P_n^k, a regular stream of
flights in which each flight overlaps the k flights before it and the k after it.
Usage: python pathpowers.py"""
import numpy as np
from scipy.optimize import brentq


def path_power(n, k):
    """Adjacency matrix of P_n^k: vertices i and j are adjacent when 0 < |i - j| <= k."""
    i = np.arange(n)
    d = np.abs(i[:, None] - i[None, :])
    return ((d > 0) & (d <= k)).astype(float)


def lmax(n, k):
    return np.linalg.eigvalsh(path_power(n, k))[-1]


def wilf_2k_from(k):
    """Smallest n for which the Wilf bound floor(1 + lambda_max) of P_n^k equals 2k."""
    n = k + 1
    while np.floor(1 + lmax(n, k) + 1e-9) < 2 * k:
        n += 1
    return n


# c = -min sin(x)/x, attained at the smallest positive root of tan x = x (Proposition 2.22)
xs = brentq(lambda x: np.tan(x) - x, np.pi + 0.1, 1.5 * np.pi - 1e-6)
c = -np.sin(xs) / xs
print(f"x* = {xs:.4f}, c = {c:.5f}, 1 + 1/c = {1 + 1 / c:.3f}")

N = 2000
print(f"\nTable 1: P_{N}^k")
print("  k  chi   lmax     lmin   1+lmax/|lmin|  Hoffman  Wilf  Wilf=2k from (k(k+1)+1)  limit bound")
for k in [1, 2, 3, 5, 10, 20]:
    ev = np.linalg.eigvalsh(path_power(N, k))
    lx, ln = ev[-1], ev[0]
    ratio = 1 + lx / abs(ln)
    hoffman = int(np.ceil(ratio - 1e-9))
    wilf = int(np.floor(1 + lx + 1e-9))
    limit = 1 + 2 * k / (1 + c * (2 * k + 1))
    print(f"{k:3d} {k + 1:4d} {lx:7.3f} {ln:8.3f} {ratio:12.3f} {hoffman:8d} {wilf:5d}"
          f"   n = {wilf_2k_from(k):3d} ({k * (k + 1) + 1:3d}) {limit:18.3f}")
