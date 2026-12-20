import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from threading import Lock
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from .analogs import coverage, rank
from .diagnostics import diagnose
from .grids import CACHE, capabilities, daily_cube, regional_manifest
from .indices import load_indices, refresh_indices
from .models import Composite, FIELDS, Grid, Model, Rank, REGIONS, Verification, period_end
from .products import check_forecast, product
from .providers import run_probes
from .render import render_png
from .verification import verify

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Climate Planet Research Laboratory", version="2.0.2")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CPLAB_ORIGINS",
                   "https://amardrbala1-afk.github.io").split(","), allow_methods=["GET","POST"],
                   allow_headers=["Content-Type"])
pool = ThreadPoolExecutor(max_workers=int(os.getenv("CPLAB_WORKERS","2")))
jobs = {}
lock = Lock()


def submit(fn, *args):
    with lock:
        now = time.monotonic()
        for key in list(jobs):
            fut, created = jobs[key]
            if fut.done() and now-created > 3600:
                del jobs[key]
        if sum(not f.done() for f, _ in jobs.values()) >= 10:
            raise HTTPException(429,"المختبر مشغول، أعد المحاولة لاحقًا")
        key = uuid4().hex
        jobs[key] = (pool.submit(fn, *args), now)
    return {"id":key}


@app.get("/api/jobs/{key}")
def result(key: str):
    with lock:
        entry = jobs.get(key)
    if not entry:
        raise HTTPException(404,"انتهت صلاحية المهمة")
    future, _ = entry
    if not future.done():
        return {"state":"running" if future.running() else "queued"}
    try:
        outcome = future.result()
    except Exception as exc:
        logging.getLogger("climatelab").warning("Calculation failed: %s",exc)
        return {"state":"failed","error":str(exc)[:1600]}
    if isinstance(outcome, tuple):
        return {"state":"done","result":{**outcome[0],"image":f"/api/maps/{key}.png"}}
    return {"state":"done","result":outcome}


@app.get("/api/maps/{key}.png")
def png(key: str):
    with lock:
        entry = jobs.get(key)
    if not entry or not entry[0].done() or entry[0].exception():
        raise HTTPException(404)
    obj = entry[0].result()
    if not isinstance(obj,tuple):
        raise HTTPException(404)
    return Response(obj[1],media_type="image/png",headers={"Cache-Control":"private, no-store"})


@app.get("/api/health")
def health():
    return {"service": "cp-lab", "status": "ok"}


@app.get("/api/catalog")
def catalog():
    return dict(regions=REGIONS, fields=FIELDS, sources=capabilities(),
                noaa_offline=os.getenv("CPLAB_NOAA_OFFLINE") == "1",
                bundled_grids=list(regional_manifest().values()),
                indices={k:dict(start=str(s.index[0].date()),end=str(s.index[-1].date()),
                                daily=s.attrs["daily"], source=s.attrs["source"],
                                valid=int(s.count()), missing=int(s.isna().sum()),
                                completeness=round(100 * s.count() / len(s), 2),
                                retrieved_at=s.attrs.get("retrieved_at"), warning=s.attrs.get("warning"))
                         for k,s in load_indices().items()})


@app.post("/api/indices/coverage")
def check_coverage(cfg: Rank):
    try:
        return coverage(cfg)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/analogs")
def analogs(cfg: Rank):
    return submit(rank,cfg)


def render(cfg):
    data, stats = product(cfg)
    baseline = f"{cfg.baseline.first}–{cfg.baseline.last}"
    if cfg.kind=="comparison":
        baseline += f" / {cfg.other.first}–{cfg.other.last}"
    tag = f"{cfg.field} {cfg.level} hPa" if cfg.level else cfg.field
    meta = cfg.model_dump(mode="json")
    source = str(data.attrs.get("source",cfg.source))
    label = {"r1":"NOAA PSL · NCEP/NCAR R1","r2":"NOAA PSL · NCEP/DOE R2","wb2":"WeatherBench2 · ERA5",
             "ersst":"NOAA PSL · ERSSTv5"}.get(cfg.source,cfg.source)
    png_bytes = render_png(data.lat, data.lon, data.values,field=tag,unit=data.attrs["units"],kind=cfg.kind,
                source=label,period=f"{cfg.target} — {period_end(cfg.target,cfg.horizon)}",
                baseline=baseline,bounds=cfg.bounds,projection=cfg.projection,width=cfg.width,height=cfg.height,
                years=", ".join(f"{m.start}:{m.weight:g}" for m in cfg.members if m.weight))
    return dict(settings=meta,source=source,unit=data.attrs["units"],minimum=float(np.nanmin(data)),
                maximum=float(np.nanmax(data)),cells=int(np.isfinite(data).sum()),regional=stats), png_bytes


@app.post("/api/maps")
def maps(cfg: Composite):
    return submit(render,cfg)


class Diagnostic(Model):
    grid: Grid
    start: date
    end: date


def diagnostic(cfg):
    if not 0 <= (cfg.end-cfg.start).days <= 120 or cfg.end >= date.today():
        raise ValueError("اختر فترة رصد مكتملة من يوم إلى 121 يومًا")
    data = daily_cube(cfg.grid,cfg.start,cfg.end)
    return diagnose(cfg.grid.field,cfg.grid.level,data)


@app.post("/api/diagnostics")
def diagnostics(cfg: Diagnostic):
    return submit(diagnostic,cfg)


class Forecast(Model):
    issue: date
    product: Composite
    evidence: str | None = Field(default=None,pattern=r"^[a-f0-9]{64}$")


def forecast(payload):
    cfg = payload.product
    check_forecast(cfg, payload.issue)
    grid, stats = product(cfg.model_copy(update={"kind":"actual"}))
    confidence = None
    if payload.evidence:
        path = CACHE / "verification" / (payload.evidence+".json")
        if path.exists():
            report = json.loads(path.read_text())
            request = Verification.model_validate(report["request"])
            aligned = (request.grid == Grid(**{k:getattr(cfg,k) for k in Grid.model_fields})
                       and request.baseline == cfg.baseline and request.experiment.issue == payload.issue
                       and request.experiment.horizon == cfg.horizon and request.experiment.target == cfg.target
                       and cfg.target.month in request.months)
            if aligned:
                if cfg.blend == 1:
                    return dict(issue=payload.issue, settings=cfg.model_dump(mode="json"), unit=grid.attrs["units"],
                                source=grid.attrs.get("source",cfg.source),regional=stats, historical_skill=report["test"]["climate"])
                if report["selected"] == "climate":
                    matches = cfg.blend == 1
                else:
                    rows = rank(Rank.model_validate(report["settings"]))["rows"]
                    total = sum(m.weight for m in cfg.members)
                    members = {m.start.isoformat():m.weight/total for m in cfg.members if m.weight}
                    matches = (cfg.blend == request.blend and set(members) == {r["start"] for r in rows}
                               and all(abs(members[r["start"]]-r["weight"])<1e-6 for r in rows))
                if matches:
                    confidence = report["test"][report["selected"]]
    return dict(issue=payload.issue, settings=cfg.model_dump(mode="json"), unit=grid.attrs["units"],
                source=grid.attrs.get("source",cfg.source),regional=stats, historical_skill=confidence)


@app.post("/api/forecast")
def forecasts(cfg: Forecast):
    return submit(forecast,cfg)


@app.post("/api/verify")
def verification(cfg: Verification):
    return submit(verify,cfg)


@app.post("/api/sources/probe")
def probes():
    return submit(run_probes)


@app.post("/api/indices/refresh")
def refresh():
    return submit(refresh_indices)


@app.get("/")
def index():
    return FileResponse(ROOT/"index.html")


app.mount("/web", StaticFiles(directory=ROOT/"web"), name="web")
