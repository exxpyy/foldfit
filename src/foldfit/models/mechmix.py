"""MechMix: a latent mechanism model for single and double mutants (Approaches 4 + 5 combined).

Generative model for one assay with positions p = 0..L-1 (derivation in docs/derivations.md):
    z_p ~ Bernoulli(pi)                         z_p = 1: position p matters beyond the folding ensemble
    phi_i = S_i + delta * sum_{p in M_i} z_p     latent fitness; S_i = ensemble score (WT = 0), delta <= 0
    y_i ~ Normal(h(phi_i), sigma^2),  h(phi) = b0 + b1 * sigmoid(k * phi + c),  b1, k > 0

Inference: variational EM with a mean-field posterior q(z) = prod_p Bernoulli(q_p).
    E-step: coordinate ascent on q_p (exact posterior when every variant is a single mutant).
    M-step: pi = mean q_p; (b0, b1, k, c, delta) by L-BFGS on the expected complete-data
            log-likelihood; sigma^2 in closed form.
Every variant has 1 or 2 substitutions, so each expectation is an exact sum over <= 4 configurations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

LOG2PI = np.log(2 * np.pi)
EPS = 1e-9


def h_fun(phi, b0, b1, k, c):
    return b0 + b1 * expit(k * phi + c)


def _unpack(theta):
    b0, lb1, lk, c, u = theta
    return b0, np.exp(lb1), np.exp(lk), c, -np.logaddexp(0.0, u)  # delta = -softplus(u) <= 0


@dataclass
class Data:
    y: np.ndarray          # (n,)
    S: np.ndarray          # (n,) ensemble score, WT = 0
    pos: np.ndarray        # (n, 2) positions, second = -1 for singles
    L: int

    def __post_init__(self):
        self.single = self.pos[:, 1] < 0
        self.by_pos = [(np.where(self.pos[:, 0] == p)[0], np.where(self.pos[:, 1] == p)[0]) for p in range(self.L)]
        self.observed = np.array([len(a) + len(b) > 0 for a, b in self.by_pos])

    def subset(self, idx):
        return Data(self.y[idx], self.S[idx], self.pos[idx], self.L)


@dataclass
class Fit:
    theta: np.ndarray
    sigma2: float
    pi: float
    q: np.ndarray
    elbo_trace: list = field(default_factory=list)
    mode: str = "mixture"   # "mixture", "ensemble_only", "site_only"

    @property
    def params(self):
        b0, b1, k, c, d = _unpack(self.theta)
        return dict(b0=b0, b1=b1, k=k, c=c, delta=d, sigma=np.sqrt(self.sigma2), pi=self.pi)


def _config_loglik(d: Data, theta, sigma2, mode):
    """l[i, za, zb] = log N(y_i | h(S_i + delta (za + zb)), sigma^2); zb ignored (=0 slot) for singles."""
    b0, b1, k, c, delta = _unpack(theta)
    S = np.zeros_like(d.S) if mode == "site_only" else d.S
    ll = np.empty((len(d.y), 2, 2))
    for za in (0, 1):
        for zb in (0, 1):
            mu = h_fun(S + delta * (za + zb), b0, b1, k, c)
            ll[:, za, zb] = -0.5 * (LOG2PI + np.log(sigma2) + (d.y - mu) ** 2 / sigma2)
    return ll


def _config_weights(d: Data, q):
    """w[i, za, zb] = q(z_a = za) q(z_b = zb); singles put all weight on zb = 0."""
    qa = q[d.pos[:, 0]]
    qb = np.where(d.single, 0.0, q[np.maximum(d.pos[:, 1], 0)])
    w = np.empty((len(d.y), 2, 2))
    w[:, 0, 0] = (1 - qa) * (1 - qb)
    w[:, 0, 1] = (1 - qa) * qb
    w[:, 1, 0] = qa * (1 - qb)
    w[:, 1, 1] = qa * qb
    return w


def elbo(d: Data, f: Fit, ll=None):
    ll = _config_loglik(d, f.theta, f.sigma2, f.mode) if ll is None else ll
    w = _config_weights(d, f.q)
    q = f.q[d.observed]
    pi = np.clip(f.pi, EPS, 1 - EPS)
    prior = (q * np.log(pi) + (1 - q) * np.log(1 - pi)).sum() if f.mode != "ensemble_only" else 0.0
    ent = -(q * np.log(np.clip(q, EPS, 1)) + (1 - q) * np.log(np.clip(1 - q, EPS, 1))).sum()
    return float((w * ll).sum() + prior + ent)


def e_step(d: Data, f: Fit, ll, sweeps=5, rng=None):
    if f.mode == "ensemble_only":
        return
    lp = logit(np.clip(f.pi, EPS, 1 - EPS))
    order = np.where(d.observed)[0]
    for _ in range(sweeps):
        if rng is not None:
            order = rng.permutation(order)
        for p in order:
            ia, ib = d.by_pos[p]
            # variants where p is slot a: partner is slot b (or none for singles)
            sa, da = ia[d.single[ia]], ia[~d.single[ia]]
            delta = (ll[sa, 1, 0] - ll[sa, 0, 0]).sum()
            qb = f.q[d.pos[da, 1]]
            delta += ((1 - qb) * (ll[da, 1, 0] - ll[da, 0, 0]) + qb * (ll[da, 1, 1] - ll[da, 0, 1])).sum()
            qa = f.q[d.pos[ib, 0]]
            delta += ((1 - qa) * (ll[ib, 0, 1] - ll[ib, 0, 0]) + qa * (ll[ib, 1, 1] - ll[ib, 1, 0])).sum()
            f.q[p] = expit(np.clip(lp + delta, -500, 500))


def m_step(d: Data, f: Fit):
    w = _config_weights(d, f.q)
    nsite = np.array([[0, 1], [1, 2]])
    S = np.zeros_like(d.S) if f.mode == "site_only" else d.S

    def obj(theta, s2):
        b0, b1, k, c, delta = _unpack(theta)
        tot = 0.0
        for za in (0, 1):
            for zb in (0, 1):
                mu = h_fun(S + delta * nsite[za, zb], b0, b1, k, c)
                tot += (w[:, za, zb] * (d.y - mu) ** 2).sum()
        return tot / (2 * s2)

    res = minimize(obj, f.theta, args=(f.sigma2,), method="L-BFGS-B")
    if res.fun <= obj(f.theta, f.sigma2):
        f.theta = res.x
    # closed-form sigma^2
    b0, b1, k, c, delta = _unpack(f.theta)
    sse = sum((w[:, za, zb] * (d.y - h_fun(S + delta * nsite[za, zb], b0, b1, k, c)) ** 2).sum()
              for za in (0, 1) for zb in (0, 1))
    f.sigma2 = max(sse / len(d.y), 1e-6)
    if f.mode != "ensemble_only":
        f.pi = float(np.clip(f.q[d.observed].mean(), 1e-6, 1 - 1e-6))


def init_theta(d: Data, delta0=-1.0):
    lo, hi = np.quantile(d.y, [0.02, 0.98])
    return np.array([lo, np.log(max(hi - lo, 1e-3)), 0.0, 1.0, np.log(np.expm1(-delta0))])


def fit(d: Data, mode="mixture", n_restarts=10, max_iter=200, tol=1e-6, seed=562, init=None):
    """Variational EM; returns the restart with the highest ELBO. ELBO monotonicity is asserted."""
    rng = np.random.default_rng(seed)
    best = None
    for r in range(n_restarts if mode != "ensemble_only" else 1):
        theta = init_theta(d, delta0=-[0.5, 1.0, 2.0, 4.0][r % 4]) if init is None else init.theta.copy()
        q0 = np.zeros(d.L) if mode == "ensemble_only" else rng.uniform(0.05, 0.95, d.L)
        f = Fit(theta=theta, sigma2=float(np.var(d.y)), pi=0.0 if mode == "ensemble_only" else 0.3, q=q0, mode=mode)
        if mode == "ensemble_only":
            f.q[:] = 0.0
        prev = -np.inf
        for it in range(max_iter):
            m_step(d, f)
            ll = _config_loglik(d, f.theta, f.sigma2, mode)
            e_step(d, f, ll, rng=rng)
            cur = elbo(d, f, ll)
            f.elbo_trace.append(cur)
            assert cur >= prev - 1e-6 * max(1.0, abs(prev)), f"ELBO decreased: {prev} -> {cur}"
            if cur - prev < tol * max(1.0, abs(cur)):
                break
            prev = cur
        if best is None or f.elbo_trace[-1] > best.elbo_trace[-1]:
            best = f
    return best


def predict(d: Data, f: Fit):
    """Posterior-predictive mean and per-variant log predictive density, using q from the fit."""
    ll = _config_loglik(d, f.theta, f.sigma2, f.mode)
    w = _config_weights(d, f.q)
    b0, b1, k, c, delta = _unpack(f.theta)
    S = np.zeros_like(d.S) if f.mode == "site_only" else d.S
    nsite = np.array([[0, 1], [1, 2]])
    mean = sum(w[:, za, zb] * h_fun(S + delta * nsite[za, zb], b0, b1, k, c) for za in (0, 1) for zb in (0, 1))
    m = ll.max(axis=(1, 2), keepdims=True)
    lpd = (m[:, 0, 0] + np.log((w * np.exp(ll - m)).sum(axis=(1, 2)) + 1e-300))
    return mean, lpd


def unseen_positions_to_prior(f: Fit, train: Data):
    """Positions with no training variant keep q = pi (their prior)."""
    g = Fit(theta=f.theta.copy(), sigma2=f.sigma2, pi=f.pi, q=f.q.copy(), mode=f.mode)
    if f.mode != "ensemble_only":
        g.q[~train.observed] = f.pi
    return g


# ---------- additive global-epistasis baseline: phi_i = sum_{m in M_i} beta_m, same sigmoid readout ----------

@dataclass
class GEFit:
    beta: np.ndarray
    hpar: np.ndarray   # b0, log b1, c  (k fixed to 1: the scale of beta is free)
    sigma2: float


def _ge_phi(mut_idx, beta):
    a, b = mut_idx[:, 0], mut_idx[:, 1]
    return beta[a] + np.where(b >= 0, beta[np.maximum(b, 0)], 0.0)


def fit_ge(y, mut_idx, n_mut_types, tau=3.0, outer=20):
    """MAP fit with prior beta ~ N(0, tau^2); sigma^2 alternated in closed form."""
    beta = np.zeros(n_mut_types)
    lo, hi = np.quantile(y, [0.02, 0.98])
    hpar = np.array([lo, np.log(max(hi - lo, 1e-3)), 1.0])
    s2 = float(np.var(y))
    for _ in range(outer):
        def obj(x):
            be, (b0, lb1, c) = x[:n_mut_types], x[n_mut_types:]
            phi = _ge_phi(mut_idx, be)
            sg = expit(phi + c)
            r = y - (b0 + np.exp(lb1) * sg)
            f = (r ** 2).sum() / (2 * s2) + (be ** 2).sum() / (2 * tau ** 2)
            dmu_dphi = np.exp(lb1) * sg * (1 - sg)
            gphi = -r * dmu_dphi / s2
            gbeta = np.bincount(mut_idx[:, 0], gphi, n_mut_types)
            mb = mut_idx[:, 1] >= 0
            gbeta += np.bincount(mut_idx[mb, 1], gphi[mb], n_mut_types)
            gbeta += be / tau ** 2
            g0 = (-r).sum() / s2
            g1 = (-r * np.exp(lb1) * sg).sum() / s2
            gc = gphi.sum()
            return f, np.concatenate([gbeta, [g0, g1, gc]])
        res = minimize(obj, np.concatenate([beta, hpar]), jac=True, method="L-BFGS-B")
        beta, hpar = res.x[:n_mut_types], res.x[n_mut_types:]
        r = y - (hpar[0] + np.exp(hpar[1]) * expit(_ge_phi(mut_idx, beta) + hpar[2]))
        new_s2 = max(float((r ** 2).mean()), 1e-6)
        if abs(new_s2 - s2) < 1e-6 * s2:
            s2 = new_s2
            break
        s2 = new_s2
    return GEFit(beta, hpar, s2)


def predict_ge(g: GEFit, mut_idx, y=None):
    mu = g.hpar[0] + np.exp(g.hpar[1]) * expit(_ge_phi(mut_idx, g.beta) + g.hpar[2])
    lpd = None if y is None else -0.5 * (LOG2PI + np.log(g.sigma2) + (y - mu) ** 2 / g.sigma2)
    return mu, lpd
