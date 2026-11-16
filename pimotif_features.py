"""The PiMoTIF trajectory features, in 2D.  Version 2, 5 Nov 2026.

Fourteen model features: eleven from the lab's MATLAB `RandForest_Features`
(translated to two dimensions, gaps handled), two corrected versions added
beside the MATLAB ones, and sRg, the lab's current mobility measure.

    alpha  alpha_corrected  avg_msd_ratio  asymmetry  fractal_dimension
    maximal_excursion  mean_maximal_excursion  straightness  mean_jump_length
    gaussianity  kurtosis  trappedness  vacf_cos_n1  sRg

Dropped in v2 (were in v1): angular_gaussianity (std of raw histogram COUNTS,
rank correlation 0.98 with track length), efficiency (falls as 1/N by
construction), vacf_n1 (a speed autocorrelation; the same information as
mean_jump_length). v1 is in _archive/2026-10-29_features_v1.

What changed from v1, and why
-----------------------------
trappedness   v1 took D = mean(msd / t^alpha) with the fitted alpha. Unless
              alpha = 1 that is not a diffusion coefficient, and for immobile
              tracks (alpha ~ 0) it is the noise floor in um^2. 32% of values
              came out negative and immobile scored lowest. The MATLAB's own
              header says what was meant: "using only the first two time
              lags, estimate the short-time diffusion coefficient", and "r0 is
              replaced by the estimated half of the maximum distance". v2 does
              exactly that. The slope between lags 1 and 2 removes the 4 sigma^2
              floor by itself. Saxton's 2D constants are used
              (log psi = 0.2048 - 2.5117 D t / r0^2); the MATLAB's 0.731/9.577
              came with its 3D update. The result is clipped to [0, 1]: Saxton's
              fit is a tail approximation and exceeds 1 when D t / r0^2 is small.
              Read it as "how unlikely is it that a FREE molecule with this
              short-time D stays this compact". A molecule that does not move
              (D ~ 0) is not unlikely to stay compact, so immobile tracks score
              near 0. That is Saxton's definition, not a fault: trappedness is
              for telling corralled from free, not immobile from mobile.
alpha_corrected
              v1 subtracted the track's own 4 sigma^2, and when sigma could not
              be estimated (fewer than 10 consecutive step pairs: 27% of the
              library) silently subtracted nothing, so one column held two
              definitions. v2 falls back to the median sigma of the track's
              field (`field=` in features_of_tracks), and records which was used
              in `sigma_source`.
mean_maximal_excursion
              The MATLAB divides the summed squared steps by 2 N (t_N - t_0), the
              TOTAL time. Vega et al.'s estimator divides by the FRAME time, so
              the normaliser grows as sqrt(t_N) and a diffusing molecule's value
              does not grow with track length. v1 copied the MATLAB, and its rank
              correlation with length was 0.72 for normal diffusion. v2 uses the
              frame time: max distance from start / (rms one-frame step *
              sqrt(frames spanned)).
gaps          v1 mixed rules: net displacement across gaps over a sum of only
              gap-free steps. v2 uses one rule per kind of feature:
                PATH features (straightness, fractal_dimension) use the path
                through every detection, so numerator and denominator cover the
                same stretch of time;
                STEP features (mean_jump_length, maximal_excursion's step,
                vacf_cos_n1, sRg's mean step, mean_maximal_excursion's step)
                use one-frame steps only, because a jump across a dark gap is not
                a step;
                LAG features (alpha, MSD ratio, Gaussianity, trappedness's D)
                use the frame-indexed grid, skipping pairs that straddle a gap.
sRg           new: sqrt(pi/2) * Rg / mean one-frame step. Same formula as
              notebook 01's srg_table, so 1.000 is a molecule that cannot move,
              and the lab's cutoff applies unchanged.

Translations from 3D (unchanged from v1)
-----------------------------------------
asymmetry     2D form, -log(1 - (l1 - l2)^2 / [2(l1 + l2)^2]) (Saxton).
gaussianity   <r^4> / (2 <r^2>^2) - 1. For Gaussian displacements in d
              dimensions <r^4>/<r^2>^2 = (d + 2)/d, which is 2 in 2D.

Still length-dependent, on purpose: straightness, maximal_excursion,
gaussianity and sRg (for mobile tracks). For a diffusing molecule this is
physics, not a bug. Rolling windows of a fixed length remove it.

Usage
-----
    from pimotif_features import features_of_tracks, FEATURE_NAMES
    F = features_of_tracks(tracks_df, dt=0.005, field=track_to_field)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "alpha", "alpha_corrected", "avg_msd_ratio", "asymmetry",
    "fractal_dimension", "maximal_excursion", "mean_maximal_excursion",
    "straightness", "mean_jump_length", "gaussianity", "kurtosis",
    "trappedness", "vacf_cos_n1", "sRg",
]
# bookkeeping: describes the recording, not the motion. NEVER a model input.
EXTRA_NAMES = ["n_det", "n_steps", "span", "duty", "sigma_hat_um",
               "sigma_used_um", "sigma_source"]

MAX_LAGS_RATIO = 120     # cap on the MSD-ratio grid; see avg_msd_ratio
SQ = np.sqrt(np.pi / 2)  # puts sRg at exactly 1 for pure localisation noise
SAXTON_A, SAXTON_B = 0.2048, 2.5117   # Saxton 1993, 2D


# --------------------------------------------------------------- helpers
def _grid(frames, pos):
    """Positions on a frame-indexed grid, missing frames left as NaN."""
    f0 = int(frames[0])
    g = np.full((int(frames[-1]) - f0 + 1, 2), np.nan)
    g[frames - f0] = pos
    return g


def _msd(grid, maxlag):
    """Time-averaged MSD at each lag, skipping pairs that straddle a gap."""
    out = np.full(maxlag, np.nan)
    for k in range(1, maxlag + 1):
        if k >= len(grid):
            break
        d = grid[k:] - grid[:-k]
        ok = np.isfinite(d).all(1)
        if ok.sum() >= 5:
            out[k - 1] = (d[ok] ** 2).sum(1).mean()
    return out


def _steps(frames, pos):
    """Displacement vectors between CONSECUTIVE frames only."""
    d = np.diff(pos, axis=0)
    return d[np.diff(frames) == 1]


def _gyration(pos):
    """Gyration tensor eigenvalues (ascending) and eigenvectors."""
    c = pos - pos.mean(0)
    T = (c[:, :, None] * c[:, None, :]).mean(0)
    lam, vec = np.linalg.eigh(T)
    return np.real(lam), np.real(vec)


def _max_pair_distance(pos):
    """Largest distance between any two positions, in blocks to bound memory."""
    d = 0.0
    for i in range(0, pos.shape[0], 256):
        blk = ((pos[i:i + 256, None, :] - pos[None, :, :]) ** 2).sum(-1)
        d = max(d, float(blk.max()))
    return float(np.sqrt(d))


def sigma_from_steps(frames, pos):
    """Localisation error from the lag-1 step autocovariance.

    Consecutive steps share one noisy position with opposite sign, so for
    motion with independent increments <dr_t . dr_t+1> = -2 sigma^2. Reads high
    for anti-persistent motion and 0 for persistent motion. NaN when there are
    fewer than 10 pairs of consecutive steps.
    """
    d = np.diff(pos, axis=0)
    ok = np.diff(frames) == 1
    pair = ok[:-1] & ok[1:]
    if pair.sum() < 10:
        return np.nan
    c = float((d[:-1][pair] * d[1:][pair]).sum(1).mean())
    return float(np.sqrt(max(-c, 0.0) / 2))


# -------------------------------------------------------------- features
def alpha(grid, maxlag=None, floor=0.0):
    """Mean logarithmic derivative of the MSD (Ernst et al.).

    normal ~ 1 | restricted < 1 | corralled < 1 | directed > 1
    `floor` subtracts 4*sigma^2 before the fit; 0 reproduces the MATLAB.
    """
    n = int(np.isfinite(grid).all(1).sum())
    maxlag = maxlag or max(2, int(round(np.sqrt(n))))
    m = _msd(grid, maxlag) - floor
    lag = np.arange(1, maxlag + 1, dtype=float)
    ok = np.isfinite(m) & (m > 0)
    if ok.sum() < 3:
        return np.nan
    dm = np.diff(np.log(m[ok]))
    dt = np.diff(np.log(lag[ok]))
    good = np.isfinite(dm) & np.isfinite(dt) & (dt != 0)
    return float(np.mean(dm[good] / dt[good])) if good.any() else np.nan


def avg_msd_ratio(grid, n_det):
    """Mean of msd(n1)/msd(n2) - n1/n2 over every pair of lags n1 < n2.

    normal ~ 0 | restricted > 0 | corralled > 0 | directed < 0
    The MATLAB uses every lag up to N/3; capped at MAX_LAGS_RATIO lags for
    cost. The statistic is a mean over pairs, so the cap changes which pairs
    contribute, not the quantity being estimated.
    """
    maxlag = min(max(2, n_det // 3), MAX_LAGS_RATIO)
    m = _msd(grid, maxlag)
    lag = np.arange(1, maxlag + 1, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = m[:, None] / m[None, :] - lag[:, None] / lag[None, :]
    iu = np.triu_indices(maxlag, k=1)
    v = R[iu]
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else np.nan


def gaussianity(grid, maxlag=None):
    """<r^4> / (2<r^2>^2) - 1, averaged over lags. 2 is the 2D constant."""
    n = int(np.isfinite(grid).all(1).sum())
    maxlag = maxlag or max(2, int(round(np.sqrt(max(n - 1, 1)))))
    vals = []
    for k in range(1, maxlag + 1):
        if k >= len(grid):
            break
        d = grid[k:] - grid[:-k]
        d = d[np.isfinite(d).all(1)]
        if d.shape[0] < 5:
            continue
        sq = (d ** 2).sum(1)
        r2, r4 = sq.mean(), (sq ** 2).mean()
        if r2 > 0:
            vals.append(r4 / (2 * r2 ** 2) - 1)
    return float(np.mean(vals)) if vals else np.nan


def fractal_dimension(pos, d_max):
    """Katz and George: log(N) / log(N * d_max / L).  PATH feature.

    normal ~ 2 | restricted ~ 3 | corralled ~ 3 | directed ~ 1
    N and L both run through every detection, gap jumps included, so they
    describe the same path.
    """
    jumps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    N, L = jumps.size, float(jumps.sum())
    if N < 2 or L <= 0 or d_max <= 0:
        return np.nan
    denom = np.log(N * d_max / L)
    return float(np.log(N) / denom) if denom != 0 else np.nan


def asymmetry(pos):
    """2D form: -log(1 - (l1-l2)^2 / [2(l1+l2)^2])."""
    lam, _ = _gyration(pos)
    l2, l1 = float(lam[0]), float(lam[-1])       # ascending
    s = l1 + l2
    if s <= 0:
        return np.nan
    q = 1 - (l1 - l2) ** 2 / (2 * s ** 2)
    return float(-np.log(q)) if q > 0 else np.nan


def kurtosis(pos):
    """Positions projected onto the dominant gyration eigenvector."""
    lam, vec = _gyration(pos)
    v = vec[:, int(np.argmax(np.abs(lam)))]
    proj = pos @ v
    sd = proj.std()
    if sd <= 0:
        return np.nan
    return float((((proj - proj.mean()) ** 4) / sd ** 4).mean())


def straightness(pos):
    """|r_end - r_0| / path length through every detection.  PATH feature."""
    den = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
    if den <= 0:
        return np.nan
    return float(np.linalg.norm(pos[-1] - pos[0]) / den)


def trappedness(grid, d_max, span):
    """1 - psi, Saxton's probability that a free walker stays inside r0.

    D from the first two lags (slope, so the 4 sigma^2 floor drops out),
    r0 = half the maximum distance, t = the time the track spans. D is in
    um^2 per frame and t in frames, so D t is in um^2 and the frame time
    cancels. Clipped to [0, 1].
    """
    if d_max <= 0 or span < 3:
        return np.nan
    m = _msd(grid, 2)
    if not np.isfinite(m).all():
        return np.nan
    D = max((m[1] - m[0]) / 4.0, 0.0)            # um^2 per frame, 2D
    r0 = d_max / 2
    t = span - 1                                  # frames
    psi = np.exp(SAXTON_A - SAXTON_B * D * t / r0 ** 2)
    return float(np.clip(1 - psi, 0.0, 1.0))


def maximal_excursion(pos, steps):
    """Longest one-frame step over the net displacement (the MATLAB's)."""
    net = float(np.linalg.norm(pos[-1] - pos[0]))
    if steps.shape[0] < 1 or net <= 0:
        return np.nan
    return float(np.linalg.norm(steps, axis=1).max() / net)


def mean_maximal_excursion(pos, steps, span):
    """Furthest distance from the start / sqrt(<dr^2> * frames spanned).

    Vega et al.'s estimator: sigma^2 from one-frame steps divided by the FRAME
    time, so the normaliser is the distance free diffusion would cover in the
    track's duration. v1 (and the MATLAB) divided by the total time instead.
    """
    if steps.shape[0] < 1 or span < 2:
        return np.nan
    far = float(np.linalg.norm(pos - pos[0], axis=1).max())
    den = np.sqrt(float((steps ** 2).sum(1).mean()) * (span - 1))
    return far / den if den > 0 else np.nan


def vacf_cos_n1(steps):
    """Mean cosine of the turn between consecutive one-frame steps.

    +1 keeps going straight, 0 is diffusion, -1 reverses every step.
    """
    if steps.shape[0] < 3:
        return np.nan
    a, b = steps[:-1], steps[1:]
    na = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    ok = na > 0
    if ok.sum() < 2:
        return np.nan
    return float(((a[ok] * b[ok]).sum(1) / na[ok]).mean())


def srg(pos, steps):
    """sqrt(pi/2) * Rg / mean one-frame step. 1.000 = cannot move."""
    if steps.shape[0] < 2:
        return np.nan
    c = pos - pos.mean(0)
    Rg = np.sqrt((c ** 2).sum(1).mean())
    ms = float(np.linalg.norm(steps, axis=1).mean())
    return float(SQ * Rg / ms) if ms > 0 else np.nan


# ------------------------------------------------------------- the driver
def features_of_track(frames, pos, sigma_fallback=np.nan):
    """Every feature for one trajectory. `frames` must be sorted.

    sigma_fallback is used for alpha_corrected when the track's own sigma
    cannot be estimated (normally the median of its field).
    """
    frames = np.asarray(frames, np.int64)
    pos = np.asarray(pos, float)
    n = pos.shape[0]
    out = {k: np.nan for k in FEATURE_NAMES + EXTRA_NAMES}
    out["n_det"] = n
    out["sigma_source"] = "none"
    if n < 5:
        return out

    grid = _grid(frames, pos)
    steps = _steps(frames, pos)
    span = len(grid)
    out["n_steps"] = int(steps.shape[0])
    out["span"] = int(span)
    out["duty"] = n / span
    sig = sigma_from_steps(frames, pos)
    out["sigma_hat_um"] = sig
    if np.isfinite(sig):
        s_used, out["sigma_source"] = sig, "track"
    elif np.isfinite(sigma_fallback):
        s_used, out["sigma_source"] = float(sigma_fallback), "field"
    else:
        s_used = np.nan
    out["sigma_used_um"] = s_used
    if steps.shape[0] < 2:
        return out

    d_max = _max_pair_distance(pos)
    out["alpha"] = alpha(grid)
    out["alpha_corrected"] = (alpha(grid, floor=4 * s_used ** 2)
                              if np.isfinite(s_used) else np.nan)
    out["avg_msd_ratio"] = avg_msd_ratio(grid, n)
    out["asymmetry"] = asymmetry(pos)
    out["fractal_dimension"] = fractal_dimension(pos, d_max)
    out["maximal_excursion"] = maximal_excursion(pos, steps)
    out["mean_maximal_excursion"] = mean_maximal_excursion(pos, steps, span)
    out["straightness"] = straightness(pos)
    out["mean_jump_length"] = float(np.linalg.norm(steps, axis=1).mean())
    out["gaussianity"] = gaussianity(grid)
    out["kurtosis"] = kurtosis(pos)
    out["trappedness"] = trappedness(grid, d_max, span)
    out["vacf_cos_n1"] = vacf_cos_n1(steps)
    out["sRg"] = srg(pos, steps)
    return out


def features_of_tracks(df, dt=0.005, field=None, x="x_um", y="y_um",
                       by="track_gid", progress=True):
    """One row of features per track in a tidy (track_gid, frame, x, y) table.

    dt     a single frame time, or a mapping track id -> frame time. No v2
           feature depends on it (trappedness and mean_maximal_excursion are
           now computed in frames); it is recorded as `dt_used` for reference.
    field  a mapping track id -> field (movie) id, for the sigma fallback in
           alpha_corrected. None: the median over the whole table is used.
    """
    try:
        from tqdm.auto import tqdm
    except ImportError:            # tqdm is convenience, not a dependency
        def tqdm(it, **kw):
            return it

    df = df.sort_values([by, "frame"])
    groups = [(tid, g.frame.to_numpy(), g[[x, y]].to_numpy(float))
              for tid, g in df.groupby(by, sort=False)]

    # pass 1: each track's own sigma, then a median per field
    sig = pd.Series({tid: sigma_from_steps(f, p) for tid, f, p in groups})
    if field is not None:
        fld = pd.Series({tid: field[tid] for tid, _, _ in groups})
        fmed = sig.groupby(fld).median()
        fallback = fld.map(fmed)
    else:
        fallback = pd.Series(float(sig.median()), index=sig.index)

    per_track = hasattr(dt, "__getitem__") and not isinstance(dt, (int, float))
    rows = []
    it = tqdm(groups, desc="features") if progress else groups
    for tid, f, p in it:
        r = features_of_track(f, p, sigma_fallback=fallback.get(tid, np.nan))
        r["dt_used"] = float(dt[tid]) if per_track else float(dt)
        r[by] = tid
        rows.append(r)
    return pd.DataFrame(rows).set_index(by)
