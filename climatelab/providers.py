"""Live provider checks and issue-aware GRIB2 acquisition. No network I/O on import."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import httpx
import numpy as np

CPC = "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.ao.cdas.z1000.19500101_current.csv"
PSL = "https://psl.noaa.gov/thredds/dodsC/Datasets"
CDS = "https://cds.climate.copernicus.eu/api/retrieve/v1/processes"
WB = "https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2022-6h-128x64_equiangular_conservative.zarr"
ARCO = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
MARS = "https://apps.ecmwf.int/mars-catalogue/?class=od&stream="
GRIB_LOCK = Lock()
S2S_LOCK = Lock()
S2S_BUCKET = "planette-ifs-46-day"
S2S_PRESSURE = {"z", "t", "q", "u", "v"}
S2S_SURFACE = {"t2m", "slp", "sst", "pr", "sdwe", "sfwe"}
MAX_MESSAGE = 24 * 1024 * 1024

# Request fields, archive inventory codes and units, and output variable names.
FIELDS = {
    "t2m": ("TMP", "2t", "t2m", "2 m above ground"),
    "mslp": ("PRMSL", "msl", "msl", "mean sea level"),
    "z": ("HGT", "gh", "gh", None),
    "t": ("TMP", "t", "t", None),
    "u": ("UGRD", "u", "u", None),
    "v": ("VGRD", "v", "v", None),
    "rh": ("RH", "r", "r", None),
    "q": ("SPFH", "q", "q", None),
}


@dataclass(frozen=True)
class Run:
    source: str
    cycle: datetime
    lead: int
    field: str
    level: int | None = None
    member: int | None = None

    def __post_init__(self):
        if self.source not in {"gfs", "gefs", "ecmwf"} or self.field not in FIELDS:
            raise ValueError("Unknown source or field")
        if self.cycle.tzinfo != UTC or self.cycle.hour not in (0, 6, 12, 18) or (
            self.cycle.minute or self.cycle.second or self.cycle.microsecond
        ):
            raise ValueError("Use a synoptic analysis time in UTC")
        if not 0 <= self.lead <= 840:
            raise ValueError("Invalid forecast lead")
        if self.source == "gefs" and (self.member is None or not 0 <= self.member <= 30):
            raise ValueError("Select a GEFS member (0 = control, 1–30 = perturbed)")
        if self.source != "gefs" and self.member is not None:
            raise ValueError("A deterministic run has no ensemble member")
        if (FIELDS[self.field][3] is None) != (self.level is not None):
            raise ValueError("Supply a pressure level only for a pressure-level field")
        if self.level is not None and not 1 <= self.level <= 1000:
            raise ValueError("Pressure level outside 1–1000 hPa")

    def urls(self):
        day, hour = self.cycle.strftime("%Y%m%d"), self.cycle.strftime("%H")
        if self.source == "ecmwf":
            stream = "oper"
            stem = f"{day}/{hour}z/ifs/0p25/{stream}/{day}{hour}0000-{self.lead}h-{stream}-fc"
            base = "https://storage.googleapis.com/ecmwf-open-data/" + stem
            return base + ".index", base + ".grib2"
        if self.source == "gfs":
            stem = f"gfs.{day}/{hour}/atmos/gfs.t{hour}z.pgrb2.0p25.f{self.lead:03}"
            base = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/" + stem
        else:
            member = "gec00" if self.member == 0 else f"gep{self.member:02}"
            grid, product = ("pgrb2sp25", "pgrb2s.0p25") if self.level is None else ("pgrb2ap5", "pgrb2a.0p50")
            stem = f"gefs.{day}/{hour}/atmos/{grid}/{member}.t{hour}z.{product}.f{self.lead:03}"
            base = "https://noaa-gefs-pds.s3.amazonaws.com/" + stem
        return base + ".idx", base


def _offsets(run, inventory):
    noaa_name, ec_name, _, surface = FIELDS[run.field]
    if run.source == "ecmwf":
        records = (json.loads(line) for line in inventory.splitlines() if line.strip())
        matches = [row for row in records if row["param"] == ec_name
                   and row["levtype"] == ("sfc" if surface else "pl")
                   and str(row.get("levelist", "")) == (str(run.level) if run.level else "")
                   and row["date"] == run.cycle.strftime("%Y%m%d")
                   and row["time"].zfill(4) == run.cycle.strftime("%H%M")
                   and int(row["step"]) == run.lead and row["type"] == "fc"]
        if len(matches) != 1:
            raise ValueError("Field and level missing or ambiguous in ECMWF inventory")
        row = matches[0]
        return int(row["_offset"]), int(row["_length"])
    rows = [line.split(":") for line in inventory.splitlines() if line.strip()]
    descriptor = surface or f"{run.level} mb"
    matches = [i for i, row in enumerate(rows) if len(row) >= 6 and row[3:5] == [noaa_name, descriptor]
               and row[2] == run.cycle.strftime("d=%Y%m%d%H")]
    if len(matches) != 1:
        raise ValueError("Field and level missing or ambiguous in NOAA inventory")
    i = matches[0]
    if run.source == "gfs" and run.lead == 0 and rows[i][5] != "anl":
        raise ValueError("GFS inventory does not mark this field as analysis")
    start = int(rows[i][1])
    length = (int(rows[i+1][1]) - start) if i+1 < len(rows) else None
    return start, length


def _range(client, url, start, length):
    if not 0 < length <= MAX_MESSAGE or start < 0:
        raise ValueError("Unexpected GRIB message length or offset")
    end = start + length - 1
    with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as response:
        response.raise_for_status()
        match = re.fullmatch(r"bytes (\d+)-(\d+)/\d+", response.headers.get("Content-Range", ""))
        if response.status_code != 206 or not match or tuple(map(int, match.groups())) != (start, end):
            raise ValueError("Upstream did not return the requested byte range")
        data = response.read()
    if len(data) != length:
        raise ValueError("Incomplete GRIB message")
    return data


def fetch_grib(client, run):
    idx, url = run.urls()
    response = client.get(idx)
    response.raise_for_status()
    start, length = _offsets(run, response.text)
    if length is None:
        header = _range(client, url, start, 16)
        length = int.from_bytes(header[8:16], "big")
    data = _range(client, url, start, length)
    if (data[:4] != b"GRIB" or data[7] != 2 or data[-4:] != b"7777"
            or int.from_bytes(data[8:16], "big") != len(data)):
        raise ValueError("Invalid GRIB2 envelope or combined messages")
    return data, url


def _decode(data, run):
    import eccodes as ec

    handle = ec.codes_new_from_message(data)
    try:
        def key(name):
            return ec.codes_get(handle, name)

        valid = run.cycle + timedelta(hours=run.lead)
        if (key("dataDate"), key("dataTime"), key("validityDate"), key("validityTime")) != (
            int(run.cycle.strftime("%Y%m%d")), run.cycle.hour * 100,
            int(valid.strftime("%Y%m%d")), valid.hour * 100,
        ):
            raise ValueError("GRIB issue or valid time disagrees with requested run")
        if run.source == "gefs" and key("perturbationNumber") != run.member:
            raise ValueError("GRIB ensemble member disagrees with inventory")
        if run.level is not None and (key("typeOfLevel"), key("level")) != ("isobaricInhPa", run.level):
            raise ValueError("GRIB pressure level mismatch")
        expected = FIELDS[run.field][1]
        if key("shortName") not in {expected, "prmsl" if run.field == "mslp" else expected}:
            raise ValueError(f"GRIB variable mismatch: {key('shortName')}")
        if key("gridType") != "regular_ll" or any(key(k) for k in (
            "jPointsAreConsecutive", "alternativeRowScanning",
        )):
            raise ValueError("Unexpected grid or coordinate scanning order")
        shape = key("Nj"), key("Ni")
        lats = ec.codes_get_array(handle, "latitudes").reshape(shape)
        lons = ec.codes_get_array(handle, "longitudes").reshape(shape)
        if not (np.allclose(lats, lats[:, :1]) and np.allclose(lons, lons[:1])):
            raise ValueError("GRIB grid is not rectilinear")
        values = ec.codes_get_array(handle, "values").reshape(shape).astype("float32")
        if key("numberOfMissing"):
            values[values == key("missingValue")] = np.nan
        if not np.isfinite(values).any():
            raise ValueError("GRIB field contains no valid cells")
        return lats[:, 0].copy(), lons[0].copy(), values, key("units")
    finally:
        ec.codes_release(handle)


def load_run(client, run):
    data, url = fetch_grib(client, run)
    with GRIB_LOCK:
        lat, lon, values, units = _decode(data, run)
    return lat, lon, values, units, {
        "source": run.source,
        "product": "analysis" if run.source == "gfs" and run.lead == 0 else "forecast",
        "forecast_reference_time": run.cycle.isoformat(),
        "forecast_period_hours": run.lead,
        "source_url": url,
        "grib_sha256": hashlib.sha256(data).hexdigest(),
        "retrieved_at": datetime.now(UTC).isoformat(),
        **({"ensemble_member": run.member} if run.member is not None else {}),
    }


def ingest(run, output):
    import xarray as xr

    with httpx.Client(timeout=45, follow_redirects=True) as client:
        lat, lon, values, units, provenance = load_run(client, run)
    valid = (run.cycle + timedelta(hours=run.lead)).replace(tzinfo=None)
    variable = FIELDS[run.field][2]
    field = xr.DataArray(values, dims=("lat", "lon"), coords={"lat": lat, "lon": lon},
                         name=variable, attrs={"units": units})
    if run.level is not None:
        field = field.expand_dims(level=[run.level])
        field.level.attrs.update(units="hPa", positive="down", standard_name="air_pressure")
    ds = field.expand_dims(time=[np.datetime64(valid)]).to_dataset()
    ds.time.attrs["standard_name"] = "time"
    ds.lat.attrs.update(standard_name="latitude", units="degrees_north")
    ds.lon.attrs.update(standard_name="longitude", units="degrees_east")
    ds.attrs.update(Conventions="CF-1.8", **provenance)
    _save_netcdf(ds, variable, output)
    return provenance


def _save_netcdf(ds, variable, output):
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".nc", delete=False) as file:
        tmp = Path(file.name)
    try:
        ds.to_netcdf(tmp, encoding={variable: {"zlib": True, "complevel": 2}})
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)


def _check_cpc(client, url):
    response = client.get(url)
    response.raise_for_status()
    rows = csv.DictReader(io.StringIO(response.text))
    count = 0
    for row in rows:
        stamp = datetime(int(row["year"]), int(row["month"]), int(row["day"]))
        if not row["ao_index_cdas"].strip():
            continue
        value = float(row["ao_index_cdas"])
        if np.isfinite(value) and abs(value) < 100:
            count += 1
            last = stamp.date().isoformat(), value
    if not count:
        raise ValueError("Empty CPC archive")
    return "sample", f"AO · {count} مشاهدة · {last[0]} = {last[1]:.3f}"


def _check_psl(client, url, to_hpa):
    response = client.get(url)
    response.raise_for_status()
    result = re.search(r"\[0\]\[0\],\s*([-+\d.eE]+)", response.text)
    if not result or not 800 < float(result[1]) * to_hpa < 1100:
        raise ValueError("Invalid NOAA sea-level pressure sample")
    return "sample", f"MSLP · {float(result[1]) * to_hpa:.2f} hPa · 40°N 50°E"


def _check_zarr(client, url, key):
    from numcodecs import get_codec

    meta = client.get(url + "/.zarray")
    meta.raise_for_status()
    config = meta.json()
    raw = client.get(url + "/" + key)
    raw.raise_for_status()
    decoded = get_codec(config["compressor"]).decode(raw.content)
    values = np.frombuffer(decoded, dtype=config["dtype"]).reshape(config["chunks"])
    temp = float(values.flat[0])
    if not 150 < temp < 340:
        raise ValueError("Invalid ERA5 temperature sample")
    return "sample", f"T2M · {temp:.2f} K · {values.size:,} خلية زمنية ومكانية"


def _check_cds(client, url):
    response = client.get(url)
    response.raise_for_status()
    title = response.json()["title"]
    if "ERA5" not in title:
        raise ValueError("Unexpected CDS product catalogue")
    return "metadata", title + " · التنزيل من CDS يتطلب ترخيص المنتج ومفتاح حساب"


def _check_mars(client, url):
    response = client.get(url)
    if response.status_code in (401, 403) or response.url.host == "accounts.ecmwf.int":
        return "auth", "يتطلب فحص البيانات اعتماد ECMWF وصلاحية المنتج"
    response.raise_for_status()
    if "mars" not in response.text.lower():
        raise ValueError("Unexpected ECMWF catalogue response")
    return "metadata", "استجاب فهرس MARS، ولم تُفحص بيانات هذا المنتج"


def _s2s_field(product, variable, *, init, member, lead, level=None, snapshot=None):
    """One exact member, initialization, lead and pressure. Keep hindcasts separately labeled."""
    import icechunk
    import xarray as xr

    if product not in {"forecasts", "reforecasts"} or variable not in S2S_PRESSURE | S2S_SURFACE:
        raise ValueError("Unknown regridded IFS product or variable")
    if (variable in S2S_PRESSURE) != (level is not None):
        raise ValueError("A pressure-level variable requires its exact pressure level (hPa)")
    storage = icechunk.s3_storage(bucket=S2S_BUCKET, prefix=product, region="us-east-2",
                                  anonymous=True, network_stream_timeout_seconds=20)
    config = icechunk.RepositoryConfig(
        max_concurrent_requests=4,
        manifest=icechunk.ManifestConfig(preload=icechunk.ManifestPreloadConfig(
            preload_if=icechunk.ManifestPreloadCondition.false())),
        storage=icechunk.StorageSettings(retries=icechunk.StorageRetriesSettings(
            max_tries=3, initial_backoff_ms=300, max_backoff_ms=1500)),
    )
    repo = icechunk.Repository.open(storage, config=config)
    session = repo.readonly_session(snapshot_id=snapshot) if snapshot else repo.readonly_session("main")
    group = ("pressure" if level is not None else "single") + "/1p5latx1p5lon"
    with xr.open_zarr(session.store, group=group, consolidated=False, chunks=None, decode_timedelta=False) as ds:
        key = dict(number=member, init_time=np.datetime64(init), lead=lead)
        if level is not None:
            key["pressure_level"] = level
        try:
            field = ds[variable].sel(key).load().drop_encoding()
        except KeyError as exc:
            raise ValueError("Requested variable or coordinate missing in the selected IFS snapshot") from exc
    if set(field.dims) != {"lat", "lon"} or not np.isfinite(field.values).any():
        raise ValueError("Missing IFS field at the specified initialization/member/lead")
    # Stacked files may carry the first record's descriptive level and vintage.
    # Only the selected coordinate and the immutable snapshot identify this extraction.
    field.attrs = {"units": field.attrs["units"], "source_variable": variable}
    if level is not None:
        field.pressure_level.attrs.update(units="hPa", positive="down")
    field = field.assign_coords(valid_date=np.datetime64(init) + np.timedelta64(lead, "D"))
    result = field.to_dataset()
    result.attrs.update(source="ECMWF IFS S2S / Planette",
                        product="reforecast" if product == "reforecasts" else "forecast",
                        source_url=f"s3://{S2S_BUCKET}/{product}", icechunk_snapshot=str(session.snapshot_id),
                        source_group=group, license="CC BY 4.0", retrieved_at=datetime.now(UTC).isoformat())
    return result


def _check_s2s(client, url, *, product, init):
    # Each archive chunk spans ten members and 46 days. Decode one at a time.
    with S2S_LOCK:
        ds = _s2s_field(product, "t2m", init=init, member=1, lead=14)
        lo, hi = float(ds.t2m.min()), float(ds.t2m.max())
    if not 150 < lo <= hi < 340:
        raise ValueError("Invalid IFS daily temperature field")
    return "sample", f"{init} · +14 d · member 1 · T2M {lo:.2f}–{hi:.2f} K · {ds.attrs['icechunk_snapshot']}"


def _check_run(client, url, run):
    lat, lon, values, unit, _ = load_run(client, run)
    return "sample", f"{run.cycle:%Y-%m-%d %H} UTC +{run.lead}h · T2M {len(lon)}×{len(lat)} · {np.nanmin(values):.1f}–{np.nanmax(values):.1f} {unit}"


def run_probes():
    """User-triggered point checks. Each result describes exactly the accessed product."""
    cycle = (datetime.now(UTC) - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    sources = [
        ("cpc", "NOAA CPC", CPC, _check_cpc),
        ("r1", "NOAA PSL · NCEP/NCAR R1", PSL + "/ncep.reanalysis.derived/surface/slp.mon.mean.nc.ascii?slp[0][20][20]", partial(_check_psl, to_hpa=1)),
        ("r2", "NOAA PSL · NCEP/DOE R2", PSL + "/ncep.reanalysis2.derived/surface/mslp.mon.mean.nc.ascii?mslp[0][20][20]", partial(_check_psl, to_hpa=.01)),
        ("era5", "ERA5 · ARCO", ARCO + "/2m_temperature", partial(_check_zarr, key="1051896.0.0")),
        ("wb2", "WeatherBench2 · ERA5", WB + "/2m_temperature", partial(_check_zarr, key="0.0.0")),
        ("cds-era5", "Copernicus CDS · ERA5", CDS + "/reanalysis-era5-single-levels", _check_cds),
        ("era5-land", "Copernicus CDS · ERA5-Land", CDS + "/reanalysis-era5-land", _check_cds),
        ("extended", "ECMWF Extended Range", MARS + "eefo", _check_mars),
        ("reforecasts", "ECMWF Extended Reforecasts", MARS + "eefh", _check_mars),
        ("s2s-forecast", "IFS S2S · Planette Forecasts", f"https://{S2S_BUCKET}.s3.amazonaws.com/forecasts/repo",
         partial(_check_s2s, product="forecasts", init="2026-08-01")),
        ("s2s-reforecast", "IFS S2S · Planette Reforecasts", f"https://{S2S_BUCKET}.s3.amazonaws.com/reforecasts/repo",
         partial(_check_s2s, product="reforecasts", init="2006-01-03")),
    ]
    for run, label in [
        (Run("gfs", cycle, 0, "t2m"), "GFS Analysis"),
        (Run("gefs", cycle, 6, "t2m", member=1), "GEFS · p01"),
        (Run("ecmwf", cycle, 6, "t2m"), "ECMWF Open Data · IFS"),
    ]:
        sources.append((run.source, label, run.urls()[1], partial(_check_run, run=run)))

    def check(source):
        identifier, label, url, probe = source
        try:
            with httpx.Client(timeout=20, follow_redirects=True) as client:
                status, detail = probe(client, url)
        except httpx.HTTPStatusError as error:
            status, detail = "error", f"HTTP {error.response.status_code}"
        except Exception as error:
            status, detail = "error", str(error) or type(error).__name__
        return dict(id=identifier, label=label, status=status, detail=detail,
                    url=url, checked_at=datetime.now(UTC).isoformat())

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(check, sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("probe")
    cli = commands.add_parser("ingest")
    cli.add_argument("source", choices=["gfs", "gefs", "ecmwf"])
    cli.add_argument("--cycle", required=True, help="UTC YYYY-MM-DDTHH")
    cli.add_argument("--lead", required=True, type=int, help="hours")
    cli.add_argument("--member", type=int, help="GEFS, 0 to 30")
    cli.add_argument("--field", required=True, choices=FIELDS)
    cli.add_argument("--level", type=int, help="hPa")
    cli.add_argument("--out", required=True, type=Path)
    s2s = commands.add_parser("s2s", help="Extract one initialized forecast from the public Planette IFS archive")
    s2s.add_argument("product", choices=["forecasts", "reforecasts"])
    s2s.add_argument("--init", required=True, type=lambda value: datetime.strptime(value, "%Y-%m-%d").date().isoformat())
    s2s.add_argument("--member", type=int, required=True)
    s2s.add_argument("--lead-days", type=int, required=True)
    s2s.add_argument("--field", choices=sorted(S2S_SURFACE | S2S_PRESSURE), required=True)
    s2s.add_argument("--level", type=int, help="hPa")
    s2s.add_argument("--snapshot", help="Optional immutable Icechunk snapshot ID")
    s2s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "probe":
        result = run_probes()
    elif args.command == "s2s":
        ds = _s2s_field(args.product, args.field, init=args.init, member=args.member,
                        lead=args.lead_days, level=args.level, snapshot=args.snapshot)
        _save_netcdf(ds, args.field, args.out)
        result = ds.attrs
    else:
        run = Run(args.source, datetime.strptime(args.cycle, "%Y-%m-%dT%H").replace(tzinfo=UTC),
                  args.lead, args.field, args.level, args.member)
        result = ingest(run, args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
