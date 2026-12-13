"""Personal-baseline normalisation: every daily feature of a trajectory is z-scored against the same trajectory's own
baseline days, so that the models see "how unusual is this day for this person" instead of absolute values."""
import numpy as np
from common import paths_and_constants as C


def normalise(X, valid, B=C.BASE_DAYS, floor_frac=0.3, clip=8.0, weekday=0.0, base=None, stats=None):
    """z-score every trajectory against its own first B valid days: Z[trajectory, day, feature].

    centre = baseline mean (the median biases count features such as naps per day);
    scale  = baseline std, floored at `floor_frac` x the cohort-typical std of that feature so that
             features that are constant in a person's baseline cannot explode;
    weekday in [0, 1]: shrinkage weight of weekday-specific baseline means (0 = one mean for all days).
    base  : optional boolean mask [run, day] of the baseline days (default: the valid days among the first B).
    stats : optional dict. With the keys 'cohort' and 'mu_med' (cohort-typical std and baseline mean per feature) those
            are used instead of being estimated from X - needed for a record that is not part of the cohort (a real
            home scored by a model trained on the synthetic cohort). An empty dict is filled with the two arrays.
    """
    R, T, Fd = X.shape
    if base is None:
        base = valid & (np.arange(T)[None, :] < B)
    Xb = np.where(base[:, :, None], X, np.nan)
    with np.errstate(all='ignore'):
        mu = np.nanmean(Xb, 1)
        sd = np.nanstd(Xb, 1, ddof=1)
    if stats and 'cohort' in stats:
        cohort, mu_med = stats['cohort'], stats['mu_med'][None, :]
    else:
        with np.errstate(all='ignore'):
            mu_med = np.nanmedian(mu, 0, keepdims=True)
            cohort = np.nanmedian(np.where(sd > 0, sd, np.nan), 0)
        cohort = np.where(np.isnan(cohort), 1.0, cohort)
        if stats is not None:
            stats.update(cohort=cohort, mu_med=mu_med[0])
    mu = np.where(np.isnan(mu), mu_med, mu)
    sd = np.where(np.isnan(sd), 0, sd)
    sc = np.maximum(sd, floor_frac * cohort[None, :])
    centre = np.repeat(mu[:, None, :], T, 1)
    if weekday > 0:
        dow = np.arange(T) % 7
        for k in range(7):
            with np.errstate(all='ignore'):
                mk = np.nanmean(Xb[:, dow == k], 1)
            mk = np.where(np.isnan(mk), mu, mk)
            centre[:, dow == k] = (mu + weekday * (mk - mu))[:, None, :]
    Z = (X - centre) / sc[:, None, :]
    Z = np.where(np.isnan(Z), 0, Z)
    Z = np.clip(Z, -clip, clip)
    Z[~valid] = 0
    return Z.astype(np.float32), mu, sc
