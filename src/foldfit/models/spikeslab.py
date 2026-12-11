"""MechMix-SS: a spike-and-slab decomposition of mutational effects into fold and beyond-fold parts.

Motivation. The first MechMix gave every beyond-fold position the same penalty `delta`, so it was
strictly less expressive than a per-mutation additive model and lost to it on held-out likelihood.
That comparison was the wrong one: the point is not to out-predict an additive fit but to ask how
much of what the additive fit learns is already implied by the folding ensemble. Giving each
position its own effect makes the additive model a *member of this family* rather than an outside
competitor, and turns the question into model selection.

Generative model, one assay, positions p = 0..L-1:

    z_p   ~ Bernoulli(pi)                       z_p = 1: position p acts beyond the fold
    beta_p ~ Normal(0, tau^2)                   its own effect size (the slab)
    phi_i = alpha * S_i + sum_{p in M_i} z_p beta_p
    y_i   ~ Normal(h(phi_i), sigma^2),   h(phi) = b0 + b1 * sigmoid(phi + c),  b1 > 0

S_i is the folding-ensemble score of variant i (WT = 0), y is rank-based inverse-normal
transformed within the assay. The sigmoid readout h absorbs the assay's saturation: a variant
cannot be less active than dead, and every assay has a ceiling.

The scale of phi is fixed by writing the sigmoid as sigmoid(phi + c) with no slope parameter,
which makes alpha and beta identifiable (a free slope k would be redundant with scaling alpha
and beta together).

Nested special cases, all fit by the same code:
    ensemble_only  pi = 0           phi = alpha S            1 effective parameter
    site_only      alpha = 0        phi = sum z beta         position effects alone
    additive       pi = 1           phi = alpha S + sum beta every position free
    full           pi free          the spike-and-slab in between

The two questions this is built to answer:
  1. Does alpha stay positive, with a confidence interval excluding 0, when per-position effects
     are present? That asks whether the folding ensemble carries information that position
     identity alone cannot, since S differs between the substitutions at one position and between
     a double mutant and its singles.
  2. How close to the saturated additive fit does the model get as a function of the effective
     number of free positions, pi * L? Approaching it with few free positions means the fold is
     doing real work.

Inference: variational EM with mean-field q(z) = prod_p Bernoulli(q_p) and MAP estimates of beta.
    E-step  coordinate ascent on q_p (exact when every variant is a single mutant)
    M-step  (b0, b1, c, alpha) by L-BFGS; each beta_p by a 1-D search over its own variants;
            sigma^2, pi and tau^2 in closed form
Each variant has at most 2 substitutions, so every expectation is an exact sum over <= 4
configurations. The ELBO is asserted non-decreasing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

LOG2PI = np.log(2 * np.pi)
EPS = 1e-9
MODES = ("full", "ensemble_only", "site_only", "additive")


def h_fun(phi, b0, b1, c):
    return b0 + b1 * expit(phi + c)


def _unpack(theta):
    """theta = (b0, log b1, c, alpha) -> (b0, b1, c, alpha); b1 > 0 keeps the readout increasing."""
    b0, lb1, c, alpha = theta
    return b0, np.exp(lb1), c, alpha


@dataclass
class Data:
    y: np.ndarray      # (n,) inverse-normal transformed fitness
    S: np.ndarray      # (n,) folding-ensemble score, WT = 0
    pos: np.ndarray    # (n, 2) mutated positions; second entry -1 for single mutants
    L: int

    def __post_init__(self):
        self.pos = np.asarray(self.pos, dtype=int)
        self.single = self.pos[:, 1] < 0
        self.by_pos = [(np.where(self.pos[:, 0] == p)[0],
                        np.where(self.pos[:, 1] == p)[0]) for p in range(self.L)]
        self.observed = np.array([len(a) + len(b) > 0 for a, b in self.by_pos])

    def subset(self, idx):
        return Data(self.y[idx], self.S[idx], self.pos[idx], self.L)


@dataclass
class Fit:
    theta: np.ndarray
    beta: np.ndarray
    sigma2: float
    pi: float
    tau2: float
    q: np.ndarray
    mode: str = "full"
    elbo_trace: list = field(default_factory=list)

    @property
    def params(self):
        b0, b1, c, alpha = _unpack(self.theta)
        return dict(b0=b0, b1=b1, c=c, alpha=alpha, sigma=np.sqrt(self.sigma2),
                    pi=self.pi, tau=np.sqrt(self.tau2),
                    eff_positions=float(self.q.sum()))


def _phi(d: Data, theta, beta, za, zb, mode):
    b0, b1, c, alpha = _unpack(theta)
    S = np.zeros_like(d.S) if mode == "site_only" else alpha * d.S
    ba = beta[d.pos[:, 0]] * za
    bb = np.where(d.single, 0.0, beta[np.maximum(d.pos[:, 1], 0)] * zb)
    return S + ba + bb


def _config_loglik(d: Data, theta, beta, sigma2, mode):
    """ll[i, za, zb] = log N(y_i | h(phi_i(za, zb)), sigma^2)."""
    b0, b1, c, _ = _unpack(theta)
    ll = np.empty((len(d.y), 2, 2))
    for za in (0, 1):
        for zb in (0, 1):
            mu = h_fun(_phi(d, theta, beta, za, zb, mode), b0, b1, c)
            ll[:, za, zb] = -0.5 * (LOG2PI + np.log(sigma2) + (d.y - mu) ** 2 / sigma2)
    return ll


def _config_weights(d: Data, q):
    qa = q[d.pos[:, 0]]
    qb = np.where(d.single, 0.0, q[np.maximum(d.pos[:, 1], 0)])
    w = np.empty((len(d.y), 2, 2))
    w[:, 0, 0] = (1 - qa) * (1 - qb)
    w[:, 0, 1] = (1 - qa) * qb
    w[:, 1, 0] = qa * (1 - qb)
    w[:, 1, 1] = qa * qb
    return w


def elbo(d: Data, f: Fit, ll=None) -> float:
    ll = _config_loglik(d, f.theta, f.beta, f.sigma2, f.mode) if ll is None else ll
    w = _config_weights(d, f.q)
    q = f.q[d.observed]
    pi = np.clip(f.pi, EPS, 1 - EPS)
    if f.mode in ("ensemble_only", "additive"):
        prior_z = 0.0
        ent = 0.0
    else:
        prior_z = float((q * np.log(pi) + (1 - q) * np.log(1 - pi)).sum())
        ent = -float((q * np.log(np.clip(q, EPS, 1))
                      + (1 - q) * np.log(np.clip(1 - q, EPS, 1))).sum())
    # Gaussian slab, charged in proportion to the probability that the slab is active.
    b = f.beta[d.observed]
    qb = f.q[d.observed]
    prior_b = float(-0.5 * (qb * (b ** 2 / f.tau2 + np.log(2 * np.pi * f.tau2))).sum())
    return float((w * ll).sum()) + prior_z + prior_b + ent


def e_step(d: Data, f: Fit, ll, sweeps=5, rng=None):
    if f.mode == "ensemble_only":
        f.q[:] = 0.0
        return
    if f.mode == "additive":
        f.q[d.observed] = 1.0
        return
    lp = logit(np.clip(f.pi, EPS, 1 - EPS))
    order = np.where(d.observed)[0]
    for _ in range(sweeps):
        if rng is not None:
            order = rng.permutation(order)
        for p in order:
            ia, ib = d.by_pos[p]
            sa, da = ia[d.single[ia]], ia[~d.single[ia]]
            delta = (ll[sa, 1, 0] - ll[sa, 0, 0]).sum()
            qb = f.q[d.pos[da, 1]]
            delta += ((1 - qb) * (ll[da, 1, 0] - ll[da, 0, 0])
                      + qb * (ll[da, 1, 1] - ll[da, 0, 1])).sum()
            qa = f.q[d.pos[ib, 0]]
            delta += ((1 - qa) * (ll[ib, 0, 1] - ll[ib, 0, 0])
                      + qa * (ll[ib, 1, 1] - ll[ib, 1, 0])).sum()
            # the slab prior is charged at rate q_p, so it enters the log-odds too
            delta += -0.5 * (f.beta[p] ** 2 / f.tau2 + np.log(2 * np.pi * f.tau2))
            f.q[p] = expit(np.clip(lp + delta, -500, 500))


def readout_bounds(d: Data):
    """Box constraints keeping h a saturating readout on the scale of y."""
    lo, hi = float(np.min(d.y)), float(np.max(d.y))
    rng = max(hi - lo, 1e-3)
    return [
        (lo - 0.5 * rng, hi + 0.5 * rng),            # b0
        (np.log(0.1 * rng), np.log(3.0 * rng)),      # log b1
        (-10.0, 10.0),                               # c
        (-10.0, 10.0),                               # alpha
    ]


def _weighted_sse(d: Data, theta, beta, w, mode) -> float:
    b0, b1, c, _ = _unpack(theta)
    tot = 0.0
    for za in (0, 1):
        for zb in (0, 1):
            mu = h_fun(_phi(d, theta, beta, za, zb, mode), b0, b1, c)
            tot += float((w[:, za, zb] * (d.y - mu) ** 2).sum())
    return tot


def _penalised_obj(d: Data, theta, beta, w, mode, sigma2, q, tau2) -> float:
    """Weighted SSE / 2 sigma^2 plus the Gaussian slab penalty, charged at rate q_p."""
    return (_weighted_sse(d, theta, beta, w, mode) / (2 * sigma2)
            + float((q * beta ** 2).sum()) / (2 * tau2))


def _beta_grad_hess(d: Data, theta, beta, w, mode, sigma2, q, tau2):
    """Gradient and Gauss-Newton curvature of the penalised objective w.r.t. every beta_p.

    d phi / d beta_p is 1 for a configuration in which position p is switched on and 0 otherwise,
    so only the configurations with that slot active contribute. Dropping the residual-times-
    second-derivative term gives the Gauss-Newton curvature, which stays positive.
    """
    b0, b1, c, _ = _unpack(theta)
    g = np.zeros(d.L)
    H = np.zeros(d.L)
    notsingle = ~d.single
    for za in (0, 1):
        for zb in (0, 1):
            if not (za or zb):
                continue
            phi = _phi(d, theta, beta, za, zb, mode)
            sg = expit(phi + c)
            resid = (b0 + b1 * sg) - d.y
            dmu = b1 * sg * (1.0 - sg)
            ww = w[:, za, zb]
            if za:
                np.add.at(g, d.pos[:, 0], ww * resid * dmu / sigma2)
                np.add.at(H, d.pos[:, 0], ww * dmu ** 2 / sigma2)
            if zb:
                pb = d.pos[notsingle, 1]
                np.add.at(g, pb, ww[notsingle] * resid[notsingle] * dmu[notsingle] / sigma2)
                np.add.at(H, pb, ww[notsingle] * dmu[notsingle] ** 2 / sigma2)
    g += q * beta / tau2
    H += q / tau2
    return g, H


def m_step(d: Data, f: Fit, beta_sweeps=3):
    w = _config_weights(d, f.q)

    # --- readout and alpha -------------------------------------------------
    def obj(theta):
        if f.mode == "site_only":
            theta = np.array([theta[0], theta[1], theta[2], 0.0])
        return _weighted_sse(d, theta, f.beta, w, f.mode)

    bnds = readout_bounds(d)
    t0 = f.theta[:3] if f.mode == "site_only" else f.theta
    res = minimize(obj, t0, method="L-BFGS-B",
                   bounds=bnds[:3] if f.mode == "site_only" else bnds)
    cand = (np.concatenate([res.x, [0.0]]) if f.mode == "site_only" else res.x)
    if _weighted_sse(d, cand, f.beta, w, f.mode) <= _weighted_sse(d, f.theta, f.beta, w, f.mode):
        f.theta = cand

    # --- per-position effects: vectorised damped Newton --------------------
    # One scalar optimisation per position was far too slow (L Brent searches per M-step, per
    # restart, per fold). Each variant touches at most two positions, so the gradient and the
    # Gauss-Newton curvature for every beta_p can be accumulated in a handful of O(n) passes.
    if f.mode != "ensemble_only":
        for _ in range(beta_sweeps):
            g, H = _beta_grad_hess(d, f.theta, f.beta, w, f.mode, f.sigma2, f.q, f.tau2)
            step = g / np.maximum(H, 1e-8)
            base = _penalised_obj(d, f.theta, f.beta, w, f.mode, f.sigma2, f.q, f.tau2)
            t = 1.0
            for _ in range(8):  # backtrack until the penalised objective actually improves
                cand = np.clip(f.beta - t * step, -20, 20)
                if _penalised_obj(d, f.theta, cand, w, f.mode, f.sigma2, f.q, f.tau2) <= base:
                    f.beta = cand
                    break
                t *= 0.5

    # --- closed-form updates ----------------------------------------------
    f.sigma2 = max(_weighted_sse(d, f.theta, f.beta, w, f.mode) / len(d.y), 1e-6)
    if f.mode not in ("ensemble_only", "additive"):
        f.pi = float(np.clip(f.q[d.observed].mean(), 1e-6, 1 - 1e-6))
    qsum = f.q[d.observed].sum()
    if qsum > EPS:
        f.tau2 = float(max((f.q[d.observed] * f.beta[d.observed] ** 2).sum() / qsum, 1e-4))


def init_theta(d: Data, alpha0=1.0):
    lo, hi = np.quantile(d.y, [0.02, 0.98])
    theta = np.array([lo, np.log(max(hi - lo, 1e-3)), 0.0, alpha0])
    bnds = readout_bounds(d)
    return np.array([np.clip(v, b[0], b[1]) for v, b in zip(theta, bnds)])


def fit(d: Data, mode="full", n_restarts=6, max_iter=120, tol=1e-6, seed=562):
    """Variational EM; returns the restart with the highest ELBO."""
    assert mode in MODES, mode
    rng = np.random.default_rng(seed)
    best = None
    restarts = 1 if mode == "ensemble_only" else n_restarts
    for r in range(restarts):
        theta = init_theta(d, alpha0=[1.0, 0.5, 2.0][r % 3])
        if mode == "ensemble_only":
            q0 = np.zeros(d.L)
        elif mode == "additive":
            q0 = d.observed.astype(float)
        else:
            q0 = rng.uniform(0.05, 0.95, d.L) * d.observed
        f = Fit(theta=theta, beta=rng.normal(0, 0.1, d.L), sigma2=float(np.var(d.y)),
                pi=0.0 if mode == "ensemble_only" else (1.0 if mode == "additive" else 0.3),
                tau2=1.0, q=q0, mode=mode)
        prev = -np.inf
        for _ in range(max_iter):
            m_step(d, f)
            ll = _config_loglik(d, f.theta, f.beta, f.sigma2, f.mode)
            e_step(d, f, ll, rng=rng)
            cur = elbo(d, f)
            f.elbo_trace.append(cur)
            assert cur >= prev - 1e-5 * max(1.0, abs(prev)), f"ELBO decreased: {prev} -> {cur}"
            if cur - prev < tol * max(1.0, abs(cur)):
                break
            prev = cur
        if best is None or f.elbo_trace[-1] > best.elbo_trace[-1]:
            best = f
    return best


def variance_decomposition(d: Data, f: Fit) -> dict:
    """How much of the latent fitness phi comes from the fold versus from position effects.

    phi_i = alpha S_i + sum_{p in M_i} z_p beta_p. Taking the two terms as they are realised
    across the assay's variants, the fold's share is

        var(alpha S) / [ var(alpha S) + var(site term) ]

    which is the quantity the hypothesis is about: the fraction of explained latent variation
    that acts through the folding ensemble. Reported alongside the covariance, which is not
    assumed to be zero.
    """
    b0, b1, c, alpha = _unpack(f.theta)
    fold = alpha * d.S
    qa = f.q[d.pos[:, 0]] * f.beta[d.pos[:, 0]]
    qb = np.where(d.single, 0.0,
                  f.q[np.maximum(d.pos[:, 1], 0)] * f.beta[np.maximum(d.pos[:, 1], 0)])
    site = qa + qb
    v_fold, v_site = float(np.var(fold)), float(np.var(site))
    cov = float(np.cov(fold, site)[0, 1]) if len(fold) > 1 else 0.0
    tot = v_fold + v_site + 2 * cov
    return {
        "var_fold": v_fold,
        "var_site": v_site,
        "cov_fold_site": cov,
        "fold_share": v_fold / (v_fold + v_site) if (v_fold + v_site) > 0 else np.nan,
        "var_phi": tot,
    }


def predict_integrated(d: Data, f: Fit, unseen: np.ndarray, n_nodes: int = 40):
    """Posterior predictive at positions never seen in training, integrating their effect.

    `predict` with beta_p = 0 plugs in the prior MEAN of an unseen position's effect. The model's
    predictive density integrates over the prior instead: with z_p = 1, beta_p ~ N(0, tau^2) is
    unknown, so for a configuration with k active unseen positions

        p(y | z) = integral N(y; h(phi_known + u), sigma^2) N(u; 0, k tau^2) du,

    where phi_known holds alpha S and the fitted beta of active SEEN positions. Computed by
    Gauss-Hermite quadrature (u = sqrt(2 k tau^2) x_j). Positions seen in training use their
    fitted beta exactly as in `predict`; with no unseen positions the two functions agree.
    `unseen` is a boolean mask over positions; their q should already be set to pi.
    """
    from scipy.special import logsumexp
    x, wq = np.polynomial.hermite.hermgauss(n_nodes)
    logwq = np.log(wq) - 0.5 * np.log(np.pi)
    b0, b1, c, _ = _unpack(f.theta)
    beta = np.where(unseen, 0.0, f.beta)
    ua = unseen[d.pos[:, 0]].astype(float)
    ub = np.where(d.single, 0.0, unseen[np.maximum(d.pos[:, 1], 0)].astype(float))
    w = _config_weights(d, f.q)
    ll = np.empty((len(d.y), 2, 2))
    for za in (0, 1):
        for zb in (0, 1):
            phi = _phi(d, f.theta, beta, za, zb, f.mode)
            k = za * ua + zb * ub if f.mode != "ensemble_only" else np.zeros(len(d.y))
            sd = np.sqrt(2.0 * k * f.tau2)[:, None]
            mu = h_fun(phi[:, None] + sd * x[None, :], b0, b1, c)
            lq = -0.5 * (LOG2PI + np.log(f.sigma2) + (d.y[:, None] - mu) ** 2 / f.sigma2)
            ll[:, za, zb] = logsumexp(lq + logwq[None, :], axis=1)
    logw = np.log(np.clip(w.reshape(len(d.y), 4), EPS, None))
    return logsumexp(logw + ll.reshape(len(d.y), 4), axis=1)


def predict(d: Data, f: Fit):
    """Posterior-predictive mean and per-variant log predictive density."""
    from scipy.special import logsumexp
    ll = _config_loglik(d, f.theta, f.beta, f.sigma2, f.mode)
    w = _config_weights(d, f.q)
    b0, b1, c, _ = _unpack(f.theta)
    mean = sum(w[:, za, zb] * h_fun(_phi(d, f.theta, f.beta, za, zb, f.mode), b0, b1, c)
               for za in (0, 1) for zb in (0, 1))
    logw = np.log(np.clip(w.reshape(len(d.y), 4), EPS, None))
    lpd = logsumexp(logw + ll.reshape(len(d.y), 4), axis=1)
    return mean, lpd
