from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

from .grids import daily_cube
from .indices import load_indices
from .models import Rank, period_end, same_year


def windows(series, dates, cfg):
    daily = series.attrs["daily"]
    n = cfg.daily_window if daily else cfg.monthly_window
    dates = pd.DatetimeIndex(dates)
    origin = series.index[0]
    if daily:
        last = (dates - origin).days.to_numpy() - 1 - cfg.lag
    else:
        last = (dates.year - origin.year)*12 + dates.month-origin.month-1-cfg.month_lag
        last = np.asarray(last)
    loc = last[:, None] - np.arange(n-1, -1, -1)
    raw = series.to_numpy(dtype=float)
    return np.where((loc >= 0) & (loc < len(raw)), raw[np.clip(loc, 0, len(raw)-1)], np.nan)


def coverage(cfg: Rank, series=None):
    """Inspect observations only, without extrapolation or changing the issue date."""
    series = load_indices() if series is None else series
    rows, suggestions = [], {}
    for daily, field, maximum in [(True, "lag", 90), (False, "month_lag", 12)]:
        current = getattr(cfg, field)
        shifts = np.arange(maximum - current + 1)
        complete = np.ones(len(shifts), dtype=bool)
        issue = pd.Timestamp(cfg.issue)
        if daily:
            dates = issue - pd.to_timedelta(shifts, unit="D")
            end = issue - pd.Timedelta(days=current + 1)
            timeline = pd.date_range(end=end, periods=cfg.daily_window, freq="D")
        else:
            start = issue.replace(day=1)
            dates = pd.date_range(end=start, periods=len(shifts), freq="MS")[::-1]
            end = start - pd.offsets.MonthBegin(current + 1)
            timeline = pd.date_range(end=end, periods=cfg.monthly_window, freq="MS")
        for key, weight in cfg.indices.items():
            if not weight:
                continue
            if key not in series:
                raise ValueError(f"مؤشر غير موجود في الأرشيف: {key}")
            s = series[key]
            if s.attrs["daily"] != daily:
                continue
            valid = np.isfinite(windows(s, dates, cfg))
            complete &= valid.all(axis=1)
            missing = timeline[~valid[0]]
            rows.append(dict(key=key, daily=daily, first=str(timeline[0].date()),
                             last=str(end.date()), available=str(s.index[-1].date()),
                             missing=[str(t.date()) for t in missing]))
        if not complete[0]:
            ok = np.flatnonzero(complete)
            suggestions[field] = int(current + ok[0]) if len(ok) else None
    return dict(ready=not suggestions, rows=rows, suggested=suggestions)


def _candidates(cfg):
    starts, targets = [], []
    for year in cfg.archive.years():
        if year in cfg.exclude:
            continue
        center = same_year(cfg.issue, year)
        for delta in range(-cfg.search_days, cfg.search_days+1):
            issue = center + timedelta(days=delta)
            if cfg.horizon == "week":
                target = issue + (cfg.target - cfg.issue)
            else:
                target = same_year(cfg.target, year + cfg.target.year - cfg.issue.year)
            if issue.year != year or target < issue or period_end(target, cfg.horizon) >= cfg.issue:
                continue
            starts.append(issue)
            targets.append(target)
    if len(starts) < 3:
        raise ValueError("الأرشيف أقصر من المطلوب لإيجاد ثلاث حالات تاريخية")
    return starts, targets


def _scale(a, scale_fallback=1.):
    sd = np.nanstd(a, axis=0, ddof=1)
    return np.where(np.isfinite(sd) & (sd > 1e-8), sd, scale_fallback)


def _index_distance(matrix, metric, forecast=None):
    level = matrix.mean(axis=1)
    slope = np.diff(matrix, axis=1).mean(axis=1)
    reference = np.nanmean(matrix[1:])
    scale = _scale(matrix[1:].ravel())
    dlevel = np.abs(level[1:] - level[0]) / scale
    sign = np.sign(matrix-reference)
    persistence = np.cumprod(sign[:, ::-1] == sign[:, -1:], axis=1).mean(axis=1)
    delta = (matrix[1:] - matrix[0]) / scale
    if metric == "rmse":
        distance = dlevel
    elif metric == "mae":
        distance = np.abs(delta).mean(axis=1)
    else:
        distance = np.sqrt(.45 * np.mean(delta**2, axis=1) + .2*dlevel**2 +
                           .2*((slope[1:]-slope[0])/_scale(slope[1:]))**2 +
                           .15*(persistence[1:]-persistence[0])**2)
    if forecast is not None:
        distance = np.hypot(distance, (forecast[1:]-forecast[0])/_scale(forecast[1:])) / np.sqrt(2)
    return distance, level, slope, persistence


def _physical_distance(field, dates, days, lag):
    history = []
    for issue in dates:
        end = issue-timedelta(days=1+lag)
        data = daily_cube(field, end-timedelta(days=days-1), end)
        history.append(data.values)
    states = np.stack(history)
    climate = np.nanmean(states[1:], axis=0)
    states = states - climate
    # Identical time, cell, and latitude support for the target and every candidate.
    valid = np.isfinite(states).all(axis=0)
    weights = np.broadcast_to(np.cos(np.deg2rad(data.lat.values))[None, :, None], valid.shape)
    valid &= weights > 1e-8
    if valid.sum() < 4:
        raise ValueError("تغطية مكانية مشتركة غير كافية للمطابقة الفيزيائية")
    values = states[:, valid]
    w = weights[valid] / weights[valid].sum()
    centered = values - (values @ w)[:, None]
    norm = np.sqrt(centered**2 @ w)
    rho = ((centered[1:]*centered[0]) @ w) / np.where(norm[0]*norm[1:] > 0, norm[0]*norm[1:], np.nan)
    spatial_scale = np.sqrt(np.mean(values[1:]**2 @ w))
    if spatial_scale <= 0:
        raise ValueError("لا تباين مكانيًا في الحقل")
    rmse = np.sqrt((values[1:]-values[0])**2 @ w)/spatial_scale
    return np.sqrt(.5*(1-rho.clip(-1, 1)) + .5*rmse**2), rho


def rank(cfg: Rank, series=None):
    series = load_indices() if series is None else series
    keys = [k for k, w in cfg.indices.items() if w > 0]
    if any(k not in series for k in keys):
        raise ValueError("مؤشر غير موجود في الأرشيف")
    dates, targets = _candidates(cfg)
    all_dates = [cfg.issue, *dates]
    distances, levels, slopes, phases, weights, correlations = {}, {}, {}, {}, {}, {}
    forecasts = {}
    if cfg.forecast_indices:
        from .indices import index_forecasts_asof
        vintage = [index_forecasts_asof(d, t) for d, t in zip(all_dates, [cfg.target, *targets])]
        forecasts = {k: np.array([v.get(k, np.nan) for v in vintage]) for k in cfg.forecast_indices}
    dropped = []
    for key in sorted(keys, key=lambda k: -cfg.indices[k]):
        matrix = windows(series[key], all_dates, cfg)
        if not np.isfinite(matrix[0]).all() or key in forecasts and not np.isfinite(forecasts[key][0]):
            if not np.isfinite(matrix[0]).all():
                report = coverage(cfg, series)
                missing = "، ".join(f"{r['key']} ({r['missing'][0]})"
                                    for r in report["rows"] if r["missing"])
                raise ValueError(f"أول رصد مفقود لكل مؤشر: {missing}. افحص تغطية المؤشرات قبل الحساب.")
            raise ValueError(f"لا يتوفر توقع مؤرشف للمؤشر {key} منشور عند الإصدار")
        d, level, slope, persistence = _index_distance(matrix, cfg.metric, forecasts.get(key))
        if cfg.metric == "adaptive":
            redundant = False
            for previous in levels.values():
                mask = np.isfinite(previous[1:]) & np.isfinite(level[1:])
                if mask.sum() >= 5 and np.std(level[1:][mask]) > 0 and np.std(previous[1:][mask]) > 0:
                    redundant |= abs(np.corrcoef(previous[1:][mask], level[1:][mask])[0, 1]) >= .90
            if redundant:
                dropped.append(key)
                continue
        distances[key], levels[key], slopes[key], phases[key], weights[key] = d, level, slope, persistence, cfg.indices[key]
    for i, field in enumerate(cfg.physical):
        if field.weight > 0:
            key = f"{field.source}/{field.field}/{field.level or 'sfc'}#{i+1}"
            distances[key], correlations[key] = _physical_distance(field, all_dates, cfg.physical_days, cfg.lag)
            weights[key] = field.weight
    D = np.stack(list(distances.values()))
    w = np.array(list(weights.values()))
    if cfg.metric == "mae":
        score = np.average(D, weights=w, axis=0)
    else:
        score = np.sqrt(np.average(D**2, weights=w, axis=0))
    regime = np.full(len(all_dates), -1)
    if cfg.metric == "adaptive" and levels:
        X = np.column_stack(list(levels.values()))
        X = (X - np.nanmean(X[1:], axis=0))/_scale(X[1:])
        V = np.all(np.isfinite(X), axis=1)
        history = X[1:][V[1:]]
        if len(np.unique(history, axis=0)) >= 6:
            centers, _ = kmeans2(history, 3, minit="++", seed=11, iter=20)
            regime[V] = np.argmin(((X[V, None]-centers)**2).sum(axis=2), axis=1)
            # Interaction between leading two distinct indices, plus historical regime.
            mismatch = (regime[1:] != regime[0]).astype(float)
            if X.shape[1] > 1:
                cross = X[:, 0]*X[:, 1]
                mismatch = np.hypot(mismatch, (cross[1:]-cross[0])/_scale(cross[1:]))
            score = np.hypot(score, .3*mismatch)
    rows, used = [], set()
    order = np.argsort(score, kind="stable")
    for i in order:
        if not np.isfinite(score[i]) or dates[i].year in used:
            continue
        similarity = 100/(1+score[i])
        if similarity < cfg.minimum:
            continue
        used.add(dates[i].year)
        row = dict(issue=dates[i].isoformat(), start=targets[i].isoformat(),
                   distance=float(score[i]), similarity=float(similarity),
                   regime=None if regime[i+1] < 0 else int(regime[i+1]),
                   components={k: float(d[i]) for k, d in distances.items()},
                   correlation={k: float(r[i]) for k, r in correlations.items()})
        rows.append(row)
        if len(rows) == cfg.count:
            break
    if not rows:
        raise ValueError("لا توجد نظائر ببيانات مكتملة تحقق حد التشابه")
    d = np.array([r["distance"] for r in rows])
    mix = {"equal": np.ones_like(d), "inverse": 1/(1+d), "kernel": np.exp(-.5*(d*d-d.min()**2))}[cfg.weighting]
    for r, weight in zip(rows, mix/mix.sum()):
        r["weight"] = float(weight)
    return {"rows": rows, "active": weights, "dropped": dropped, "examined": len(dates),
            "complete": int(np.isfinite(score).sum()), "regime": None if regime[0] < 0 else int(regime[0]),
            "reference": {k: {"mean": float(v[0]), "slope": float(slopes[k][0]),
                               "persistence": float(phases[k][0])} for k, v in levels.items()},
            "definition": "S = 100 / (1 + D)", "settings": cfg.model_dump(mode="json")}
