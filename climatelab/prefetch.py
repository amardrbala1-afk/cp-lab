"""Populate the same validated regional archives used by maps and experiments."""
import argparse
import json
import sys
from datetime import date

import numpy as np
import pandas as pd

from .grids import archive
from .models import Grid, REGIONS

FIELDS = {"z500": ("hgt", 500), "t850": ("air", 850), "mslp": ("slp", None),
          "t2m": ("t2m", None), "rain": ("rain", None)}


def inspect(data, year, source):
    times = pd.DatetimeIndex(data.time.values)
    if times.empty or times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError("محور الزمن فارغ أو مكرر أو غير مرتب")
    if year is None:
        actual = times.to_period("M")
        expected = pd.period_range(actual[0], actual[-1], freq="M")
    else:
        actual = times
        expected = pd.date_range(str(year)+"-01-01", str(year+1)+"-01-01",
                                 inclusive="left", freq="6h" if source=="r2" else "D")
        if year == date.today().year:
            expected = expected[expected <= times[-1]]
    if not actual.equals(expected):
        raise ValueError("فجوة أو تكرار في التواريخ المتاحة")
    values = np.isfinite(data.values)
    if not values.any(axis=(1, 2)).all():
        raise ValueError("توجد فترة كاملة بلا قيم صالحة")
    return dict(start=str(times[0].date()), end=str(times[-1].date()), steps=len(times),
                shape=list(data.shape), valid_percent=round(100*float(values.mean()), 3),
                unit=data.attrs["units"], url=data.attrs["source"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["r1", "r2"], default="r1")
    parser.add_argument("--region", choices=sorted(REGIONS), default="levant")
    parser.add_argument("--fields", choices=sorted(FIELDS), nargs="+", default=list(FIELDS))
    parser.add_argument("--years", type=int, nargs="+", help="Daily files for specified years. Default: monthly archive.")
    args = parser.parse_args()
    first = 1948 if args.source == "r1" else 1979
    if args.years and not all(first <= y <= date.today().year for y in args.years):
        parser.error("سنة خارج نطاق المصدر")
    failures = 0
    for label in dict.fromkeys(args.fields):
        field, level = FIELDS[label]
        grid = Grid(source=args.source, field=field, level=level, bounds=REGIONS[args.region])
        for year in dict.fromkeys(args.years or [None]):
            record = dict(field=label, year=year, region=args.region, source=args.source)
            try:
                record.update(inspect(archive(grid, year), year, args.source))
            except Exception as exc:
                failures += 1
                record.update(error=str(exc)[:500])
            print(json.dumps(record, ensure_ascii=False), flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
