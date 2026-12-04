import calendar
import hashlib
import json
import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .analogs import rank, windows
from .grids import CACHE, area_value
from .indices import load_indices
from .models import Span, Verification, period_end, same_year
from .products import distribution, get_period


def metrics(records):
    obs = np.array([x["observed"] for x in records])
    mean = np.array([x["mean"] for x in records])
    climate = np.array([x["climate"] for x in records])
    p = np.array([x["p"] for x in records])
    event = np.array([x["event"] for x in records])
    error = mean-obs
    rmse = float(np.sqrt(np.mean(error**2)))
    bs = float(np.mean((p-event)**2))
    crps = float(np.mean([x["crps"] for x in records]))
    def skill(value, ref):
        return float(1-value/ref) if ref > 1e-12 else None
    ac = None
    if np.std(mean-climate)>1e-10 and np.std(obs-climate)>1e-10:
        ac = float(np.corrcoef(mean-climate, obs-climate)[0, 1])
    bins = []
    for i in range(10):
        mask = (np.minimum((p*10).astype(int),9) == i)
        if mask.any():
            bins.append(dict(bin=i, count=int(mask.sum()), probability=float(p[mask].mean()),
                             frequency=float(event[mask].mean())))
    return dict(n=len(obs), RMSE=rmse, MAE=float(np.mean(abs(error))), Bias=float(error.mean()),
                AC=ac, BS=bs, BSS=skill(bs, np.mean([x["clim_bs"] for x in records])),
                CRPS=crps, CRPSS=skill(crps,np.mean([x["clim_crps"] for x in records])),
                MSESS=skill(np.mean(error**2), np.mean((climate-obs)**2)), reliability=bins)


def crps(values, weights, observed):
    return float(weights @ abs(values-observed) -
                 .5*weights @ np.abs(values[:, None]-values[None, :]) @ weights)


def variants(cfg):
    base = {"climate": None, "simple": cfg.model_copy(update={"metric":"rmse"}),
            "mae": cfg.model_copy(update={"metric":"mae"}), "trajectory": cfg.model_copy(update={"metric":"trajectory"}),
            "adaptive": cfg.model_copy(update={"metric":"adaptive"})}
    # Subsets are calibrated separately for the requested predictand/region/horizon.
    positive = {k:w for k,w in cfg.indices.items() if w}
    if len(positive) > 1 or any(f.weight for f in cfg.physical):
        for key in positive:
            base[key] = cfg.model_copy(update={"metric":"rmse", "indices":{key:positive[key]}, "physical":[],
                                               "forecast_indices":cfg.forecast_indices & {key}})
        for i, f in enumerate(cfg.physical):
            if f.weight:
                base[f"field-{i+1}"] = cfg.model_copy(update={"indices":{}, "forecast_indices":set(), "physical":[f]})
    return base


def verify(request: Verification):
    cfg = request.experiment
    archive = Span(first=cfg.archive.first, last=min(cfg.archive.last, request.calibration.first-1))
    choices = variants(cfg)
    series = load_indices()
    @lru_cache(maxsize=None)
    def observed(start):
        val = area_value(get_period(request.grid, start, cfg.horizon))
        if not np.isfinite(val):
            raise ValueError(f"رصد غير صالح: {start}")
        return val
    # Fit seasonal weights only on outcomes available before the first calibration issue.
    first_cal_issue = date(request.calibration.first, min(request.months), 1) - (cfg.target-cfg.issue)
    @lru_cache(maxsize=12)
    def trained(month):
        anchor = cfg.target.replace(day=1, month=month)
        anchor = anchor.replace(day=min(cfg.target.day, calendar.monthrange(anchor.year,month)[1]))
        targets = [same_year(anchor, y) for y in archive.years() if y not in cfg.exclude]
        targets = [t for t in targets if period_end(t,cfg.horizon) < first_cal_issue]
        outcomes = np.array([observed(t) for t in targets])
        issues = [t-(cfg.target-cfg.issue) for t in targets]
        learned = {}
        for key, weight in cfg.indices.items():
            if not weight:
                continue
            signal = windows(series[key],issues,cfg).mean(axis=1)
            valid = np.isfinite(signal) & np.isfinite(outcomes)
            r = 0.
            if valid.sum() >= 10 and np.std(signal[valid]) > 0 and np.std(outcomes[valid]) > 0:
                r = float(np.corrcoef(signal[valid],outcomes[valid])[0,1])
            learned[key] = weight * (.1 + .9*r*r)
        return cfg.model_copy(update={"metric":"adaptive", "indices":learned})
    if sum(w>0 for w in cfg.indices.values()) > 1:
        choices["trained"] = cfg
    def evaluate(span, next_issue, methods):
        results = {k:[] for k in methods}
        omitted = []
        for year in span.years():
            for month in sorted(request.months):
                try:
                    anchor = same_year(cfg.target, year)
                    target = date(year, month, min(anchor.day, calendar.monthrange(year, month)[1]))
                    issue = target - (cfg.target-cfg.issue)
                    if period_end(target,cfg.horizon) >= next_issue:
                        raise ValueError("فترة تحقق متداخلة مع مرحلة لاحقة")
                    baseline_starts = [same_year(target, y) for y in request.baseline.years()]
                    if period_end(baseline_starts[-1],cfg.horizon) >= issue or archive.last >= issue.year:
                        raise ValueError("تداخل تاريخ التدريب مع الإصدار")
                    obs = observed(target)
                    baseline = np.array([observed(d) for d in baseline_starts])
                    clim = float(np.mean(baseline))
                    bw = np.full(len(baseline), 1/len(baseline))
                    cut = float(np.quantile(baseline, 2/3))
                    event = int(obs > cut)
                    clim_p = float(bw @ (baseline>cut))
                    common = dict(issue=issue.isoformat(), target=target.isoformat(), observed=obs, climate=clim,
                                  event=event, clim_bs=(clim_p-event)**2, clim_crps=crps(baseline,bw,obs))
                    folded = {}
                    for name, setup in methods.items():
                        values, w = baseline, bw
                        if setup is not None:
                            fit = trained(month) if name == "trained" else setup
                            run = fit.model_copy(update={"issue":issue,"target":target,"archive":archive})
                            analogs = rank(run, series)["rows"]
                            member_values = np.array([observed(date.fromisoformat(m["start"])) for m in analogs])
                            values, w = distribution(member_values, [m["weight"] for m in analogs],baseline,request.blend)
                        folded[name] = dict(**common, mean=float(w@values), p=float(w@(values>cut)),
                                            crps=crps(values,w,obs))
                    for name, item in folded.items():
                        results[name].append(item)
                except ValueError as e:
                    omitted.append(dict(year=year, month=month, reason=str(e)))
        count = len(next(iter(results.values())))
        if count < 3:
            why = omitted[0]["reason"] if omitted else ""
            raise ValueError(f"عدد الحالات المشتركة المكتملة أقل من ثلاث: {why}")
        return results, omitted
    # Remove calibration outcomes that would still be unknown at the first test issue.
    first_test = date(request.testing.first,min(request.months),1) - (cfg.target-cfg.issue)
    calibrated, missed_cal = evaluate(request.calibration,first_test,choices)
    scores = {k:metrics(v) for k,v in calibrated.items()}
    winner = min(scores,key=lambda k:scores[k]["CRPS"])
    held, missed = evaluate(request.testing,cfg.issue,choices)
    held_scores = {k:metrics(v) for k,v in held.items()}
    # The holdout never participates in selection or predictor weights.
    selected = trained(cfg.target.month) if winner == "trained" else choices[winner]
    setup = None if selected is None else selected.model_copy(update={"archive":archive}).model_dump(mode="json")
    output = dict(selected=winner, settings=setup, calibration=scores, test=held_scores,
                  training_archive=archive.model_dump(), excluded_calibration=missed_cal,
                  excluded_test=missed, cases=held[winner], request=request.model_dump(mode="json"))
    serialized = json.dumps(output, ensure_ascii=False, allow_nan=False,sort_keys=True).encode()
    key = hashlib.sha256(serialized).hexdigest()
    folder = CACHE / "verification"
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder,delete=False) as temp:
        temp.write(serialized)
    os.replace(temp.name,folder/(key+".json"))
    return {**output, "id":key}
