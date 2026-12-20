"""Observed predictors. Bootstrapping and reading the archive never require a network call."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from io import StringIO
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from filelock import FileLock

REPO = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "assets" / "indices"
CPC = {
    name: f"https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.{name.lower()}.cdas.{pressure}.19500101_current.csv"
    for name, pressure in (("AO", "z1000"), ("NAO", "z500"), ("PNA", "z500"))
}
VORTEX = "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis.derived/pressure/uwnd.mon.mean.nc"
SOURCES = {
    **CPC,
    "AMO": "https://psl.noaa.gov/data/correlation/amon.us.long.data",
    "NINO34": "https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.data",
    "PDO": "https://psl.noaa.gov/data/timeseries/month/data/pdo.timeseries.sstens.data",
    "SOI": "https://www.cpc.ncep.noaa.gov/data/indices/soi",
    "IOD": "https://www.cpc.ncep.noaa.gov/products/international/ocean_monitoring/IODMI/mnth.ersstv6.clim19912020.dmi_current.txt",
    "teleconnections": "https://ftp.cpc.ncep.noaa.gov/wd52dg/data/indices/tele_index.nh",
    "QBO": "https://www.atmohub.kit.edu/english/807.php",
    "RMM": "https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt",
    "LOD": "https://maia.usno.navy.mil/ser7/finals2000A.all",
    "SOL": "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt",
    "VORTEX": VORTEX,
}
UNITS = {"AMO": "°C", "LOD": "ms", "SOL": "sfu", "VORTEX": "m/s"}
DAILY = set(CPC) | {"SOL", "LOD", "RMM1", "RMM2"}
TELE_COLUMNS = {"EA": 3, "WP": 4, "EPNP": 5, "EAWR": 7, "SCA": 8, "TNH": 9, "POL": 10, "PT": 11}
QBO_LEVELS = (100, 90, 80, 70, 60, 50, 45, 40, 35, 30, 25, 20, 15, 12, 10)
GROUPS = {"teleconnections": tuple(TELE_COLUMNS), "RMM": ("RMM1", "RMM2"),
          "QBO": tuple(f"QBO{level}" for level in QBO_LEVELS)}


def _cache() -> Path:
    return Path(os.getenv("CPLAB_CACHE", ".cache/cplab")) / "indices"


def _regular(name, dates, values, daily, source) -> pd.Series:
    index = pd.DatetimeIndex(dates)
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError(f"{name}: تسلسل زمني مكرر أو غير مرتب")
    if (index != index.normalize()).any() or (not daily and (index.day != 1).any()):
        raise ValueError(f"{name}: طابع زمني غير صالح لتواتر السلسلة")
    series = pd.Series(values, index=index, dtype=float, name=name)
    first, last = series.first_valid_index(), series.last_valid_index()
    if first is None or last is None or np.isinf(series).any():
        raise ValueError(f"{name}: لا توجد سلسلة رقمية صالحة")
    series = series.loc[first:last].asfreq("D" if daily else "MS")
    series.attrs.update(daily=daily, source=source)
    if name in UNITS:
        series.attrs["unit"] = UNITS[name]
    return series


def _decode(name, record):
    if not isinstance(record["daily"], bool) or not isinstance(record["source"], str):
        raise ValueError(f"{name}: وصف الأرشيف غير صالح")
    start = pd.Timestamp(record["start"])
    if start != start.normalize() or (not record["daily"] and start.day != 1):
        raise ValueError(f"{name}: بداية الأرشيف غير متوافقة مع تواتره")
    frequency = "D" if record["daily"] else "MS"
    dates = pd.date_range(start, periods=len(record["values"]), freq=frequency)
    result = _regular(name, dates, record["values"], record["daily"], record["source"])
    for key in ("retrieved_at", "sha256"):
        if key in record:
            result.attrs[key] = record[key]
    return result


@lru_cache(maxsize=1)
def _bundled():
    records = json.loads((REPO / "data" / "indices.json").read_text())
    expected = {"AO", "NAO", "PNA", "NINO34", "SOI", "PDO", "IOD", "RMM1", "RMM2", "EA", "EAWR", "SCA"}
    if not expected.issubset(records):
        raise ValueError("أرشيف المؤشرات الأساسي غير مكتمل")
    base = {name: _decode(name, item) for name, item in records.items()}
    # Keep the original observations intact. Only append contiguous source tails.
    tails = json.loads((ASSETS.parent / "extensions.json").read_text())
    for key, record in tails.items():
        old = base[key]
        tail = _decode(key, record)
        step = pd.offsets.Day() if old.attrs["daily"] else pd.offsets.MonthBegin()
        if old.attrs["daily"] != tail.attrs["daily"] or old.index[-1] + step != tail.index[0]:
            raise ValueError(f"{key}: امتداد الأرشيف غير متصل")
        base[key] = pd.concat([old, tail])
        base[key].attrs = {**tail.attrs, "base_source": old.attrs["source"]}
    return base


@lru_cache(maxsize=24)
def _read_records(path, product, signature):
    document = json.loads(path.read_text())
    if product in GROUPS:
        if set(document) != set(GROUPS[product]):
            raise ValueError("الأرشيف المجمع ناقص")
        return {name: _decode(name, record) for name, record in document.items()}
    return {product: _decode(product, document)}


def _guard_coverage(old, new):
    if old is None:
        return
    if (old.attrs["daily"] != new.attrs["daily"] or new.index[0] > old.index[0]
            or new.index[-1] < old.index[-1]):
        raise ValueError(f"{new.name}: التغطية أقصر من المحفوظة أو تغير التواتر")
    lost = old.notna() & new.reindex(old.index).isna()
    if lost.any():
        raise ValueError(f"{new.name}: فقد المصدر {lost.sum()} قيمة سابقة بدءاً من {lost.idxmax().date()}")


def _baseline():
    records = _bundled().copy()
    for name in SOURCES:
        if name in records or name in GROUPS:
            continue
        path = ASSETS / (name + ".json")
        stat = path.stat()
        records.update(_read_records(path, name, (stat.st_ino, stat.st_mtime_ns, stat.st_size)))
    return records


def load_indices() -> dict[str, pd.Series]:
    """Return independent copies; a missing day or month stays NaN."""
    records = _baseline()
    for name in SOURCES:
        path = _cache() / (name + ".json")
        if not path.is_file():
            continue
        try:
            stat = path.stat()
            cached = _read_records(path, name, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
            for key, candidate in cached.items():
                _guard_coverage(records[key], candidate)
            records.update(cached)
        except (ValueError, OSError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            for key in GROUPS.get(name, (name,)):
                records[key] = records[key].copy()
                records[key].attrs["warning"] = f"استُخدمت النسخة المرفقة: {str(exc)[:150]}"
    amplitude = np.hypot(records["RMM1"], records["RMM2"]).rename("MJO")
    amplitude.attrs = {"daily": True, "source": "Wheeler–Hendon RMM1/RMM2 · " + records["RMM1"].attrs["source"]}
    records["MJO"] = amplitude
    return {name: series.copy() for name, series in records.items()}


def _cpc(name, text):
    frame = pd.read_csv(StringIO(text))
    column = name.lower() + "_index_cdas"
    if list(frame) != ["year", "month", "day", column]:
        raise ValueError("تغيرت أعمدة ملف CPC")
    dates = pd.to_datetime(frame[["year", "month", "day"]], errors="raise")
    values = frame[column].to_numpy(dtype=float)
    if (np.abs(values[np.isfinite(values)]) >= 20).any():
        raise ValueError("رمز مفقود أو قيمة خارج نطاق مؤشر CPC المعياري")
    return dates, values


def _psl_monthly(text):
    lines = text.splitlines()
    first, last = map(int, lines[0].split())
    years = list(range(first, last + 1))
    values = []
    for year, line in zip(years, lines[1:len(years) + 1], strict=True):
        row = line.split()
        if len(row) != 13 or int(row[0]) != year:
            raise ValueError("سجل PSL السنوي غير مكتمل")
        values.extend(map(float, row[1:]))
    sentinel = float(lines[len(years) + 1])
    values = np.asarray(values)
    return pd.date_range(f"{first}-01-01", periods=len(values), freq="MS"), np.where(values == sentinel, np.nan, values)


def _solar(text):
    header = next(line for line in text.splitlines() if line.startswith("#YYY "))
    columns = header.lstrip("#").split()
    frame = pd.read_csv(StringIO(text), sep=r"\s+", comment="#", names=columns)
    values = frame["F10.7obs"].to_numpy(dtype=float)
    if ((values < 0) & (values != -1)).any():
        raise ValueError("قيم شمسية غير صالحة")
    dates = pd.to_datetime(dict(year=frame["YYY"], month=frame["MM"], day=frame["DD"]))
    return dates, np.where(values == -1, np.nan, values)


def _lod(text):
    # IERS Bulletin A fixed columns 58, 80–86. P is a prediction, I an observed solution.
    dates, values = [], []
    for line in text.splitlines():
        if len(line) < 86 or line[57] != "I" or not line[79:86].strip():
            continue
        mjd = float(line[7:15])
        year = int(line[:2]) + (1900 if mjd <= 51543 else 2000)
        date = pd.Timestamp(year=year, month=int(line[2:4]), day=int(line[4:6]))
        if (date - pd.Timestamp("1858-11-17")).days != mjd:
            raise ValueError("تاريخ IERS لا يتطابق مع MJD")
        dates.append(date)
        values.append(float(line[79:86]))
    return dates, values


def _axis(text, name):
    match = re.search(r"^" + re.escape(name) + r"\[(\d+)\]\n([^\n]+)", text, flags=re.M)
    if not match:
        raise ValueError(f"محور NOAA مفقود: {name}")
    values = np.asarray([float(x) for x in match[2].split(",")])
    if len(values) != int(match[1]):
        raise ValueError(f"محور NOAA غير مكتمل: {name}")
    return values


def _wind(text):
    if not np.array_equal(_axis(text, "uwnd.level"), [10]) or not np.array_equal(_axis(text, "uwnd.lat"), [60]):
        raise ValueError("تغير موقع عينة الدوامة القطبية")
    longitudes = _axis(text, "uwnd.lon")
    if not np.array_equal(longitudes, np.arange(0, 360, 2.5)):
        raise ValueError("نطاق خطوط الطول غير مكتمل")
    time = _axis(text, "uwnd.time")
    rows = re.findall(r"^\[(\d+)\]\[0\]\[0\], ([^\n]+)", text, flags=re.M)
    if len(rows) != len(time):
        raise ValueError("نقص في شبكة الرياح الزمنية")
    means = []
    for expected, (position, line) in enumerate(rows):
        values = np.array([float(x) for x in line.split(",")])
        if expected != int(position) or len(values) != len(longitudes):
            raise ValueError("نقص في شبكة الرياح المكانية")
        # One missing longitude invalidates that monthly zonal mean.
        good = np.isfinite(values) & (values >= -125) & (values <= 160)
        means.append(values.mean() if good.all() else np.nan)
    return pd.to_datetime(time, unit="h", origin="1800-01-01"), means


def _soi(text):
    # The original archive uses CPC's first (Tahiti minus Darwin) anomaly panel.
    panel = text.split("STANDARDIZED    DATA")[0]
    dates, values = [], []
    for line in panel.splitlines():
        if re.match(r"^\d{4}", line):
            year = int(line[:4])
            for i in range(12):
                value = float(line[4 + 6*i:10 + 6*i])
                dates.append(pd.Timestamp(year=year, month=i+1, day=1))
                values.append(np.nan if value == -999.9 else value)
    return dates, values


def _iod(text):
    body = text.split("Year   Month     WTIO      SETIO       DMI")[-1]
    if body == text or "1991-2020" not in text:
        raise ValueError("تغير تعريف DMI أو معدل الأساس")
    table = pd.read_csv(StringIO(body), sep=r"\s+", na_values=["********"], dtype=float,
                        names=["year", "month", "west", "east", "dmi"])
    if not np.allclose(table.west - table.east, table.dmi, atol=0.016, equal_nan=True):
        raise ValueError("تعارض بين DMI وفرق شذوذ حرارة المياه")
    return pd.to_datetime(dict(year=table.year, month=table.month, day=1)), table.dmi.to_numpy()


def _group_values(product, response):
    if product == "QBO":
        import xarray as xr

        with tempfile.NamedTemporaryFile(suffix=".nc") as local:
            local.write(response.content)
            local.flush()
            with xr.open_dataset(local.name, engine="netcdf4") as ds:
                if ds.u.dims != ("time", "pressure") or ds.u.units != "m/s" or ds.pressure.units != "hPa":
                    raise ValueError("تغير تعريف منتج QBO")
                return {f"QBO{level}": (ds.time.values, ds.u.sel(pressure=level).values.copy())
                        for level in QBO_LEVELS}
    if product == "RMM":
        if "RMM1, RMM2, phase, amplitude" not in response.text:
            raise ValueError("تغير تعريف RMM")
        table = pd.read_csv(StringIO(response.text), sep=r"\s+", skiprows=2, usecols=range(5),
                            names=["year", "month", "day", "RMM1", "RMM2"])
        dates = pd.to_datetime(table[["year", "month", "day"]])
        return {key: (dates, table[key].mask(table[key].abs() >= 999).to_numpy()) for key in GROUPS[product]}
    if "EP/NP  PNA  EA/WR  SCA   TNH   POL  PT " not in response.text:
        raise ValueError("تغيرت بنية مؤشرات CPC الشهرية")
    rows = [re.findall(r"-?\d+(?:\.\d+)?", line)
            for line in response.text.splitlines() if re.match(r"^\d{4} ", line)]
    table = np.array(rows, dtype=float)
    if table.ndim != 2 or table.shape[1] != 13:
        raise ValueError("جدول مؤشرات CPC غير مكتمل")
    dates = pd.to_datetime(dict(year=table[:, 0].astype(int), month=table[:, 1].astype(int), day=1))
    return {key: (dates, np.where(table[:, col] == -99.9, np.nan, table[:, col])) for key, col in TELE_COLUMNS.items()}


def _retrieve(product, client):
    url = SOURCES[product]
    if product == "VORTEX":
        axes = client.get(url + ".ascii?level,lat,time").raise_for_status().text
        level = list(_axis(axes, "level")).index(10)
        lat = list(_axis(axes, "lat")).index(60)
        count = len(_axis(axes, "time"))
        url += f".ascii?uwnd[0:1:{count-1}][{level}][{lat}][0:1:143]"
    if product == "QBO":
        page = client.get(url).raise_for_status().text
        matches = re.findall(r'https://www\.atmohub\.kit\.edu/data/radiosonde_tropical_eastward_wind_195301-\d{6}\.nc', page)
        if not matches:
            raise ValueError("لم يُعثر على ملف الرصد الشهري في دليل KIT")
        url = max(matches)
    response = client.get(url).raise_for_status()
    if product in GROUPS:
        arrays = _group_values(product, response)
    elif product in CPC:
        arrays = {product: _cpc(product, response.text)}
    else:
        parsers = {"AMO": _psl_monthly, "NINO34": _psl_monthly, "PDO": _psl_monthly,
                   "IOD": _iod, "SOI": _soi, "LOD": _lod, "SOL": _solar, "VORTEX": _wind}
        arrays = {product: parsers[product](response.text)}
    sha = hashlib.sha256(response.content).hexdigest()
    retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
    series = {}
    for name, (dates, values) in arrays.items():
        data = _regular(name, dates, values, name in DAILY, url)
        minimum = 10000 if name in DAILY else 100
        if data.count() < minimum:
            raise ValueError(f"{name}: أعاد المصدر أرشيفًا مبتورًا")
        data.attrs.update(sha256=sha, retrieved_at=retrieved)
        series[name] = data
    return series


def _record(series):
    return dict(series.attrs, start=series.index[0].date().isoformat(),
                values=[round(v, 8) if np.isfinite(v) else None for v in series.to_numpy()])


def _update(name, directory, client):
    target = directory / (name + ".json")
    info = dict(id=name, source=SOURCES[name])
    try:
        # Also serialize overlapping manual refreshes, so an earlier fetch cannot win a race.
        with FileLock(str(target) + ".lock", timeout=150):
            updated = _retrieve(name, client)
            existing = _baseline()
            for key, series in updated.items():
                _guard_coverage(existing.get(key), series)
            if target.exists():
                stat = target.stat()
                try:
                    cached = _read_records(target, name, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
                except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                    cached = {}  # A validated download can repair unreadable cache entries.
                for key, series in updated.items():
                    _guard_coverage(cached.get(key), series)
            document = {key: _record(series) for key, series in updated.items()}
            temporary = None
            try:
                with tempfile.NamedTemporaryFile("w", dir=directory, delete=False, encoding="utf-8") as out:
                    temporary = Path(out.name)
                    json.dump(document if name in GROUPS else document[name], out, allow_nan=False, separators=(",", ":"))
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(temporary, target)
            finally:
                if temporary:
                    temporary.unlink(missing_ok=True)
        start = min(s.index[0] for s in updated.values()).date().isoformat()
        end = max(s.index[-1] for s in updated.values()).date().isoformat()
        count = sum(s.count() for s in updated.values())
        return dict(info, status="updated", start=start, end=end, detail=f"{count} قيمة أرشيفية",
                    checked_at=next(iter(updated.values())).attrs["retrieved_at"])
    except (httpx.HTTPError, OSError, ValueError, TypeError, KeyError, IndexError, StopIteration, RuntimeError) as exc:
        return dict(info, status="error", detail=str(exc),
                    checked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def refresh_indices(products=None) -> list[dict]:
    """Check entire responses and atomically replace each successful series independently."""
    products = list(SOURCES if products is None else dict.fromkeys(products))
    if not products or set(products) - SOURCES.keys():
        raise ValueError("حدد مصادر معروفة للتحديث")
    directory = _cache()
    directory.mkdir(exist_ok=True, parents=True)
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120, connect=15)) as client:
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(lambda name: _update(name, directory, client), products))


@lru_cache(maxsize=2)
def _forecast_table(path, signature):
    table = pd.read_csv(path, dtype={"index": str, "source": str})
    required = {"index", "value", "issued_at", "published_at", "valid_date", "source"}
    if not required.issubset(table):
        raise ValueError("أعمدة أرشيف توقع المؤشرات ناقصة")
    if table[list(required)].isna().any().any() or not np.isfinite(table["value"].astype(float)).all():
        raise ValueError("توقع مؤشر ناقص أو غير رقمي")
    table["index"] = table["index"].str.strip()
    table["source"] = table["source"].str.strip()
    if table["source"].eq("").any() or table["index"].eq("").any():
        raise ValueError("يجب تعريف مصدر توقع كل مؤشر")
    if (table.groupby("index")["source"].nunique() > 1).any():
        raise ValueError("يجب توحيد منتج التوقع لكل مؤشر في الأرشيف")
    for column in ("issued_at", "published_at"):
        if not table[column].str.contains(r"(?:Z|[+-]\d\d:\d\d)$").all():
            raise ValueError("حدد المنطقة الزمنية لكل إصدار ونشر")
        table[column] = pd.to_datetime(table[column], format="ISO8601", utc=True)
    if not table["valid_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("تاريخ صلاحية توقع المؤشر يجب أن يكون بصيغة YYYY-MM-DD")
    table["valid_date"] = pd.to_datetime(table["valid_date"], format="%Y-%m-%d", utc=True)
    if (table["issued_at"] > table["published_at"]).any():
        raise ValueError("تاريخ النشر يسبق تاريخ الإصدار")
    if table.duplicated(["index", "issued_at", "published_at", "valid_date"]).any():
        raise ValueError("يوجد توقع مكرر للمؤشر والإصدار والتاريخ نفسه")
    table["value"] = table["value"].astype(float)
    return table.sort_values(["issued_at", "published_at"]).set_index("valid_date").sort_index(kind="stable")


def index_forecasts_asof(issue_date, valid_date) -> dict[str, float]:
    """Latest released run of one operator-selected product per index for an exact valid day."""
    configured = os.getenv("CPLAB_INDEX_FORECASTS")
    if not configured:
        return {}
    path = Path(configured)
    stat = path.stat()
    table = _forecast_table(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
    issue = pd.to_datetime(issue_date, utc=True)
    valid = pd.to_datetime(valid_date, utc=True).normalize()
    if valid < issue or valid not in table.index:
        return {}
    runs = table.loc[[valid]]
    available = runs[runs["published_at"] <= issue]
    latest = available.drop_duplicates("index", keep="last")
    return dict(zip(latest["index"], latest["value"], strict=True))
