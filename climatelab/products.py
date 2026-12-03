from datetime import date
import numpy as np
import xarray as xr

from .grids import area_value, period
from .models import Composite, period_end, same_year


def get_period(grid, start, horizon):
    return period(grid, start, period_end(start, horizon), monthly=horizon != "week")


def stack(grids):
    if not grids:
        raise ValueError("عينة فارغة")
    aligned = xr.align(*grids, join="exact", copy=False)
    return np.stack([g.values for g in aligned]).astype(float)


def distribution(values, weights, climate, blend):
    weights = np.asarray(weights, dtype=float)
    if not len(weights) or blend == 1:
        return climate, np.full(len(climate), 1/len(climate))
    weights = weights/weights.sum()
    if blend == 0:
        return values, weights
    return np.concatenate([values, climate]), np.r_[weights*(1-blend), np.full(len(climate), blend/len(climate))]


def quantiles(values, weights, qs):
    order = np.argsort(values)
    weights = np.cumsum(weights[order])
    return values[order][np.searchsorted(weights, qs).clip(0, len(order)-1)]


def summary(values, weights, climate, threshold=None):
    if not np.isfinite(values).all() or not np.isfinite(climate).all():
        raise ValueError("لا توجد تغطية رصدية كاملة للمنطقة")
    lo, hi = np.quantile(climate, [1/3, 2/3])
    mu = float(weights @ values)
    p10, p50, p90 = quantiles(values, weights, [.1, .5, .9])
    return dict(mean=mu, climate=float(np.mean(climate)), anomaly=mu-float(np.mean(climate)),
                lower=float(p10), median=float(p50), upper=float(p90),
                below=float(weights @ (values < lo)), above=float(weights @ (values > hi)),
                lower_tercile=float(lo), upper_tercile=float(hi),
                threshold=threshold, exceed=None if threshold is None else float(weights @ (values > threshold)))


def product(cfg: Composite):
    members = [m for m in cfg.members if m.weight and cfg.kind not in {"comparison", "climatology"}]
    cached = {}
    def read(start):
        if start not in cached:
            cached[start] = get_period(cfg, start, cfg.horizon)
        return cached[start]
    ref = [read(same_year(cfg.target, y)) for y in cfg.baseline.years()]
    other = [read(same_year(cfg.target, y)) for y in cfg.other.years()] if cfg.kind == "comparison" else []
    analogs = [read(m.start) for m in members]
    reference = stack(ref)
    if cfg.kind == "standardized" and len(ref) < 2:
        raise ValueError("الشذوذ المعياري يحتاج سنتين مرجعيتين على الأقل")
    combined = stack([*analogs, *ref, *other])
    raw, w = distribution(combined[:len(analogs)], [m.weight for m in members], reference, cfg.blend)
    mu = reference.mean(axis=0)
    avg = np.tensordot(w, raw, axes=(0, 0))
    kind, unit = cfg.kind, ref[0].attrs["units"]
    if kind in {"actual", "accumulation"}:
        cells = avg
    elif kind == "climatology":
        cells = mu
    elif kind == "comparison":
        cells = stack(other).mean(axis=0) - mu
    elif kind == "anomaly":
        cells = avg - mu
    elif kind == "standardized":
        sd = reference.std(axis=0, ddof=1)
        cells = np.divide(avg-mu, sd, out=np.full_like(mu, np.nan), where=sd>0)
        unit = "σ"
    elif kind in {"percent", "relative"}:
        numerator = avg if kind == "percent" else avg-mu
        cells = np.divide(100*numerator, mu, out=np.full_like(mu, np.nan), where=mu>0)
        unit = "%"
    elif kind == "percentile":
        cells = 100*((reference<avg).mean(axis=0) + .5*(reference==avg).mean(axis=0))
        unit = "%"
    elif kind == "probability":
        cells = 100*np.tensordot(w, raw > cfg.threshold, axes=(0, 0))
        unit = "%"
    else:
        cells = np.sqrt(np.tensordot(w, (raw-avg)**2, axes=(0, 0)))
    support = np.isfinite(raw).all(axis=0) & np.isfinite(reference).all(axis=0)
    if other:
        support &= np.isfinite(combined[-len(other):]).all(axis=0)
    cells = np.where(support, cells, np.nan)
    if not np.any(np.isfinite(cells)):
        raise ValueError("لا توجد خلايا صالحة لهذا الإحصاء ضمن المنطقة")
    template = ref[0]
    # Fix area support across members and climatology, including ocean-only fields.
    reg = lambda cube: np.array([area_value(template.copy(data=np.where(support, a, np.nan))) for a in cube])
    regional = summary(reg(raw), w, reg(reference), cfg.threshold)
    return template.copy(data=cells).assign_attrs(units=unit), regional


def check_forecast(cfg, issue: date):
    if issue > cfg.target:
        raise ValueError("يجب أن يبدأ الهدف منذ الإصدار")
    historical = [same_year(cfg.target, cfg.baseline.last), *(m.start for m in cfg.members if m.weight)]
    if any(period_end(start, cfg.horizon) >= issue for start in historical):
        raise ValueError("يتضمن التوقع مشاهدات غير متاحة عند الإصدار")
