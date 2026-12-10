"""Labeled fractions from read scores, calibrated per run and read length.

The share of reads a model calls labeled is not the labeled fraction:
unlabeled reads are called labeled at a false-positive rate that differs
between runs (library, flow cell, cells) and rises for short reads, and
labeled reads are missed more often when short. Ratios of called
fractions are therefore compressed, most for genes with short reads.

This module fits each run's score distribution instead.

Reference (one per model; build_reference): for each of 16 read-length
bins, on a common logit-score scale z, the density of unlabeled reads
f0_b(z), the density of labeled reads f1_b(z) and the 95th percentile of
f0_b. Built from the runs the model was trained on (reads it did not
train on): unlabeled runs, and labeled runs each with an unlabeled run
of the same batch.

Run fit (fit_run): the logit scores x of a run's reads follow
x = alpha + beta z, and a read of length bin b has density
((1 - omega_b) f0_b(z) + omega_b f1_b(z)) / beta, with omega_b the run's
labeled share in that bin. alpha, beta and omega by maximum likelihood
(omega by EM inside a Nelder-Mead search over alpha and log beta).

Per read (log_likelihood_ratio): llr = ln(f1 / f0), the densities at
the read's score on the run's fitted scale and in its length bin.

Feature estimate (feature_fractions, fractions_from_llr): the labeled
fraction pi of a feature (transcript, gene) maximizes
sum_i ln((1 - pi) f0_i + pi f1_i) over its reads, which depends on the
reads only through their llr; its variance is 1 / Fisher information.
Effective counts (n_eff, pi n_eff: a binomial with the same variance;
near 0 or 1, the same 95% bound) carry it into the count-based decay
test.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

N_BINS = 16
GRID = np.linspace(-15, 15, 601)
BANDWIDTH = 0.15
QUANTILES = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
FALSE_POSITIVE_RATE = 0.05
MIN_BIN_READS = 50
FORMAT_VERSION = 1

_DZ = GRID[1] - GRID[0]
_GRID_EDGES = np.r_[GRID - _DZ / 2, GRID[-1] + _DZ / 2]
_KERNEL = np.exp(-0.5 * (np.arange(-8, 9) * _DZ / BANDWIDTH) ** 2)
_KERNEL /= _KERNEL.sum()


def logit(score):
    """ln(s / (1 - s)), scores clipped to [1e-6, 1 - 1e-6]."""
    s = np.clip(np.asarray(score, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(s / (1 - s))


def _density(z):
    """Kernel-smoothed density of z on GRID, integrating to 1."""
    h = np.histogram(z, bins=_GRID_EDGES)[0].astype(float)
    h = np.convolve(h, _KERNEL, mode='same')
    h += max(h.sum(), 1) * 1e-6
    return h / (h.sum() * _DZ)


def _quantiles(x, b, n_bins):
    q = np.full((n_bins, len(QUANTILES)), np.nan)
    for i in range(n_bins):
        xi = x[b == i]
        if len(xi) >= MIN_BIN_READS:
            q[i] = np.quantile(xi, QUANTILES)
    return q


def _affine(q_run, q_ref):
    """alpha, beta with q_run = alpha + beta q_ref (least squares)."""
    ok = np.isfinite(q_run.ravel()) & np.isfinite(q_ref.ravel())
    if ok.sum() < 2:
        raise ValueError('too few reads to place a run on the reference '
                         f'scale (need {MIN_BIN_READS} in a length bin)')
    a = np.c_[np.ones(ok.sum()), q_ref.ravel()[ok]]
    return np.linalg.lstsq(a, q_run.ravel()[ok], rcond=None)[0]


class Reference:
    """Score densities of unlabeled (f0) and labeled (f1) reads by read
    length bin, on GRID; edges: the bins' signal-length edges (first 0,
    last inf); q95: the 95th percentile of each f0."""

    def __init__(self, edges, f0, f1, q95):
        self.edges = np.asarray(edges, dtype=float)
        self.f0 = np.asarray(f0, dtype=float)
        self.f1 = np.asarray(f1, dtype=float)
        self.q95 = np.asarray(q95, dtype=float)
        n = len(self.edges) - 1
        if self.f0.shape != (n, len(GRID)) or self.f1.shape != self.f0.shape \
                or self.q95.shape != (n,):
            raise ValueError('reference arrays do not match its length bins')

    @property
    def n_bins(self):
        return len(self.edges) - 1

    def bins(self, lengths):
        """Length bin of each read (signal samples)."""
        return np.digitize(np.asarray(lengths, dtype=float),
                           self.edges[1:-1])

    def to_arrays(self):
        """The reference as plain arrays (stored in a model checkpoint by
        rnakinet-build-reference)."""
        return {'version': FORMAT_VERSION, 'edges': self.edges,
                'grid': GRID, 'f0': self.f0, 'f1': self.f1, 'q95': self.q95}

    @classmethod
    def from_arrays(cls, data):
        if int(data['version']) != FORMAT_VERSION:
            raise ValueError(f'reference format {int(data["version"])}; '
                             f'this rnakinet reads {FORMAT_VERSION}')
        if not np.allclose(np.asarray(data['grid'], dtype=float), GRID):
            raise ValueError('reference on an unexpected score grid')
        return cls(*(np.asarray(data[k], dtype=float)
                     for k in ('edges', 'f0', 'f1', 'q95')))


def build_reference(unlabeled, labeled, n_bins=N_BINS, passes=2):
    """Reference from the runs a model was trained on.

    unlabeled: {run: (scores, lengths)} of unlabeled runs.
    labeled: {run: (scores, lengths, control)}, control naming the
    unlabeled run of the same batch.
    Scores are model scores in [0, 1] (not logits), lengths in signal
    samples; use reads the model did not train on, assigned to genes.

    Unlabeled runs are put on one scale by the affine map that matches
    their per-bin score quantiles to the pooled ones (repeated `passes`
    times). A labeled run, on its control's scale, is a mixture of that
    control's density (molecules made before labeling) and the labeled
    density; the unlabeled share u is the median density ratio over the
    control's lowest 20% of scores, and f1 is the remainder."""
    if not unlabeled or not labeled:
        raise ValueError('need unlabeled and labeled runs')
    for run, (_, _, control) in labeled.items():
        if control not in unlabeled:
            raise ValueError(f'labeled run {run}: its control {control!r} '
                             'is not among the unlabeled runs')
    lengths = np.concatenate([np.asarray(v[1], dtype=float)
                              for v in unlabeled.values()])
    edges = np.quantile(lengths, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = 0, np.inf

    def prep(scores, lens):
        return logit(scores), np.digitize(np.asarray(lens, dtype=float),
                                          edges[1:-1])

    ctl = {run: prep(*v) for run, v in unlabeled.items()}
    bins = np.concatenate([v[1] for v in ctl.values()])
    counts = np.bincount(bins, minlength=n_bins)
    if (counts < MIN_BIN_READS).any():
        raise ValueError('too few unlabeled reads per length bin (need '
                         f'{MIN_BIN_READS}; have {counts.min()})')
    q_ref = _quantiles(np.concatenate([v[0] for v in ctl.values()]),
                       bins, n_bins)
    for _ in range(passes):
        coef = {run: _affine(_quantiles(*v, n_bins), q_ref)
                for run, v in ctl.items()}
        z = np.concatenate([(v[0] - coef[run][0]) / coef[run][1]
                            for run, v in ctl.items()])
        q_ref = _quantiles(z, bins, n_bins)
    f0 = np.array([_density(z[bins == i]) for i in range(n_bins)])
    q95 = np.array([np.quantile(z[bins == i], 0.95)
                    for i in range(n_bins)])

    f1 = np.zeros((n_bins, len(GRID)))
    weight = np.zeros(n_bins)
    for run, (scores, lens, control) in labeled.items():
        a, b = coef[control]
        x, lb = prep(scores, lens)
        zl = (x - a) / b
        zc = (ctl[control][0] - a) / b
        cb = ctl[control][1]
        for i in range(n_bins):
            if (lb == i).sum() < MIN_BIN_READS \
                    or (cb == i).sum() < MIN_BIN_READS:
                continue
            hl, hc = _density(zl[lb == i]), _density(zc[cb == i])
            low = np.cumsum(hc) * _DZ < 0.2
            u = float(np.clip(np.median(hl[low] / hc[low]), 0, 0.99))
            g = np.clip(hl - u * hc, 0, None)
            if g.sum() <= 0:
                continue
            w = (lb == i).sum() * (1 - u)
            f1[i] += w * g / (g.sum() * _DZ)
            weight[i] += w
    if (weight <= 0).any():
        raise ValueError('no labeled reads in length bin(s) '
                         f'{np.flatnonzero(weight <= 0).tolist()}')
    f1 /= weight[:, None]
    f1 += 1e-6 / (len(GRID) * _DZ)
    f1 /= f1.sum(1, keepdims=True) * _DZ
    return Reference(edges, f0, f1, q95)


@dataclass
class RunFit:
    """A run on the reference scale: logit score = alpha + beta z;
    omega: labeled share per length bin; reads: reads fitted."""
    alpha: float
    beta: float
    omega: np.ndarray
    reads: int

    def thresholds(self, reference):
        """Logit-score threshold per length bin at which unlabeled reads
        of this run are called labeled 5% of the time."""
        return self.alpha + self.beta * reference.q95


def _components(reference, alpha, beta):
    z = (GRID - alpha) / beta
    f0 = np.array([np.interp(z, GRID, f) for f in reference.f0])
    f1 = np.array([np.interp(z, GRID, f) for f in reference.f1])
    return f0 / beta, f1 / beta


def fit_run(reference, scores, lengths, em_iterations=40):
    """RunFit of one run's reads (scores in [0, 1], lengths in signal
    samples): maximum likelihood of alpha, beta and the labeled share
    per length bin. Use the reads that will be estimated (e.g. those
    assigned to genes)."""
    x = logit(scores)
    b = reference.bins(lengths)
    counts = np.array([np.histogram(x[b == i], bins=_GRID_EDGES)[0]
                       for i in range(reference.n_bins)], dtype=float)
    n = np.maximum(counts.sum(1), 1)

    def neg_loglik(p):
        f0, f1 = _components(reference, p[0], np.exp(p[1]))
        omega = np.full(reference.n_bins, 0.2)
        for _ in range(em_iterations):
            m = (1 - omega)[:, None] * f0 + omega[:, None] * f1
            omega = (counts * omega[:, None] * f1 / m).sum(1) / n
        m = (1 - omega)[:, None] * f0 + omega[:, None] * f1
        return -(counts * np.log(m * _DZ + 1e-300)).sum(), omega

    best = None
    for start in ((0.0, 0.0), (0.5, -0.2), (-0.5, 0.2)):
        r = minimize(lambda p: neg_loglik(p)[0], start,
                     method='Nelder-Mead',
                     options={'xatol': 1e-3, 'fatol': 1e-2,
                              'maxiter': 600})
        if best is None or r.fun < best.fun:
            best = r
    alpha, log_beta = best.x
    return RunFit(float(alpha), float(np.exp(log_beta)),
                  neg_loglik(best.x)[1], len(x))


def log_likelihood_ratio(reference, fit, scores, lengths):
    """ln(f1 / f0) of each read: the evidence that it is labeled, on the
    run's fitted scale and in its length bin. It is all a read
    contributes to a feature's labeled-fraction likelihood."""
    f0, f1 = read_densities(reference, fit, scores, lengths)
    return np.log(f1) - np.log(f0)


def read_densities(reference, fit, scores, lengths):
    """f0 and f1 of each read at its score on the run's fitted scale."""
    z = (logit(scores) - fit.alpha) / fit.beta
    b = reference.bins(lengths)
    f0, f1 = np.empty(len(z)), np.empty(len(z))
    for i in range(reference.n_bins):
        k = b == i
        f0[k] = np.interp(z[k], GRID, reference.f0[i])
        f1[k] = np.interp(z[k], GRID, reference.f1[i])
    return f0, f1


def _information(pi, f0, f1, codes, n):
    m = np.maximum((1 - pi[codes]) * f0 + pi[codes] * f1, 1e-300)
    return np.bincount(codes, ((f1 - f0) / m) ** 2, n)


def feature_fractions(f0, f1, codes, n=None, iterations=50):
    """Per feature (reads grouped by integer codes 0..n-1): the maximum
    likelihood labeled fraction, its variance (1 / Fisher information)
    and effective binomial counts (reads_effective, reads_labeled_
    effective = fraction x reads_effective). The likelihood is concave
    in the fraction, so the root of its derivative on [0, 1] is found by
    bisection; a maximum at the boundary (the likelihood still rising at
    0 or 1, e.g. every read more likely labeled) is exactly 0 or 1, so
    its decay rate is empty rather than set by the bisection's last
    step. Effective reads are the information times pi (1 - pi). Near
    0 or 1 (within 0.5 / reads, or at it) that binomial match fails: its
    variance vanishes there while the estimate's, with a model that
    does not separate the reads perfectly, does not. There the effective
    reads are matched to the likelihood instead (_edge_reads), so such
    a sample keeps a weight that grows with its depth."""
    codes = np.asarray(codes)
    n = int(codes.max()) + 1 if n is None else n
    f0, f1 = np.asarray(f0, dtype=float), np.asarray(f1, dtype=float)
    lo, hi = np.zeros(n), np.ones(n)
    for _ in range(iterations):
        pi = (lo + hi) / 2
        m = np.maximum((1 - pi[codes]) * f0 + pi[codes] * f1, 1e-300)
        up = np.bincount(codes, (f1 - f0) / m, n) > 0
        lo = np.where(up, pi, lo)
        hi = np.where(up, hi, pi)
    # an end that never moved is the maximum: 1 - 2^-50 would give a
    # decay rate of ~35 / tl and 2^-50 a half-life of ~10^15 tl
    pi = np.where(hi == 1, 1.0, np.where(lo == 0, 0.0, (lo + hi) / 2))
    reads = np.bincount(codes, minlength=n).astype(float)
    with np.errstate(divide='ignore'):
        var = 1 / _information(pi, f0, f1, codes, n)
        edge = 0.5 / np.maximum(reads, 1)
    n_eff = _information(pi, f0, f1, codes, n) * pi * (1 - pi)
    for side, near in ((0, pi < edge), (1, pi > 1 - edge)):
        feats = np.flatnonzero(near & (reads > 0))
        if len(feats):
            n_eff[feats] = _edge_reads(f0, f1, codes, pi, feats, side)
    n_eff = np.where(reads > 0, n_eff, 0.0)
    return pi, var, n_eff, pi * n_eff


EDGE_DROP = 1.92                     # log-likelihood: one-sided 95% bound
EDGE_GRID = np.logspace(-6, 0, 200)[:-1]


def _edge_reads(f0, f1, codes, pi, feats, side):
    """Effective reads of the features `feats`, whose fraction pi is at
    or near 0 (side 0) or 1 (side 1): n_eff such that a binomial with
    none (all) of n_eff labeled loses EDGE_DROP log-likelihood at the
    same distance q from that end as the feature's likelihood loses from
    its maximum: n_eff = EDGE_DROP / -ln(1 - q). A model that is certain
    of every read gives n_eff = reads. If the likelihood loses less than
    EDGE_DROP over the whole range (little evidence), it is matched at
    q = 0.5 instead."""
    n = len(pi)
    m = np.isin(codes, feats)
    a, b, c = f0[m], f1[m], codes[m]
    if side == 1:
        a, b = b, a
    p0 = pi[c] if side == 0 else 1 - pi[c]
    top = np.bincount(c, np.log(np.maximum((1 - p0) * a + p0 * b, 1e-300)),
                      n)[feats]
    drop = np.empty((len(EDGE_GRID), len(feats)))
    for j, q in enumerate(EDGE_GRID):
        lik = np.bincount(c, np.log(np.maximum((1 - q) * a + q * b,
                                                1e-300)), n)[feats]
        drop[j] = top - lik
    crossed = drop >= EDGE_DROP
    j = np.argmax(crossed, 0)
    cols = np.arange(len(feats))
    j0 = np.maximum(j - 1, 0)
    d0, d1 = drop[j0, cols], drop[j, cols]
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.clip(np.where(d1 > d0, (EDGE_DROP - d0) / (d1 - d0), 1.0),
                    0, 1)
    lq = np.log(EDGE_GRID)
    q = np.exp(lq[j0] + w * (lq[j] - lq[j0]))
    half = np.searchsorted(EDGE_GRID, 0.5)
    return np.where(crossed.any(0), EDGE_DROP / -np.log1p(-q),
                    np.maximum(drop[half], 0) / np.log(2))


def fractions_from_llr(llr, codes, n=None):
    """feature_fractions from each read's log-likelihood ratio: the
    likelihood depends only on f1 / f0, so f0 and f1 are taken as
    1 / (1 + R) and R / (1 + R), R = exp(llr) (no overflow)."""
    from scipy.special import expit

    llr = np.asarray(llr, dtype=float)
    return feature_fractions(expit(-llr), expit(llr), codes, n)
