from __future__ import annotations

import calendar
from datetime import date, timedelta
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

Year = Annotated[int, Field(ge=1800, le=2200)]
Weight = Annotated[FiniteFloat, Field(ge=0, le=10000)]
Horizon = Literal["week", "month", "season"]
Metric = Literal["rmse", "mae", "trajectory", "adaptive"]
Kind = Literal["actual", "climatology", "anomaly", "standardized", "accumulation", "percent", "relative", "percentile", "probability", "spread", "comparison"]
REGIONS = {
    "levant": (32, 43, 28, 39), "emed": (16, 48, 24, 46),
    "europe": (-25, 55, 25, 73), "atlantic": (-90, 60, 20, 85),
    "north": (-180, 180, 0, 90), "world": (-180, 180, -90, 90),
}
FIELDS = {
    "hgt": "ارتفاع السطح الجهدي", "air": "حرارة الهواء", "t2m": "حرارة المترين",
    "slp": "ضغط سطح البحر", "uwnd": "الرياح الغربية", "vwnd": "الرياح الجنوبية",
    "shum": "الرطوبة النوعية", "rhum": "الرطوبة النسبية", "rain": "الهطول",
    "ivt": "نقل بخار الماء المتكامل", "sst": "حرارة سطح البحر",
    "snow": "المكافئ المائي للثلج", "snow_cover": "مساحة الغطاء الثلجي", "pv": "الدوامية الكامنة",
}
PRESSURE = {"hgt", "air", "uwnd", "vwnd", "shum", "rhum", "pv"}


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Span(Model):
    first: Year
    last: Year

    @model_validator(mode="after")
    def ordered(self):
        if self.first > self.last:
            raise ValueError("يجب أن تسبق البداية النهاية")
        return self

    def years(self):
        return range(self.first, self.last + 1)


class Grid(Model):
    source: str = Field(default="r1", pattern=r"^[a-z0-9-]{1,40}$")
    field: str = "slp"
    level: int | None = None
    bounds: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] = REGIONS["levant"]
    stride: int = Field(default=1, ge=1, le=8)

    @model_validator(mode="after")
    def valid_grid(self):
        west, east, south, north = self.bounds
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError("تحقق من ترتيب إحداثيات المجال")
        if self.field not in FIELDS or (self.field in PRESSURE) != (self.level is not None):
            raise ValueError("الحقل والمستوى الضغطي غير متوافقين")
        return self


class Member(Model):
    start: date
    weight: Weight = 1


class Physical(Grid):
    weight: Weight = 1


class Rank(Model):
    issue: date
    target: date
    horizon: Horizon
    archive: Span
    indices: dict[str, Weight] = Field(default_factory=dict, max_length=70)
    physical: list[Physical] = Field(default_factory=list, max_length=8)
    daily_window: int = Field(default=14, ge=3, le=90)
    monthly_window: int = Field(default=3, ge=2, le=12)
    lag: int = Field(default=0, ge=0, le=90)
    month_lag: int = Field(default=0, ge=0, le=12)
    search_days: int = Field(default=0, ge=0, le=30)
    count: int = Field(default=8, ge=1, le=100)
    minimum: float = Field(default=0, ge=0, le=100)
    metric: Metric = "trajectory"
    weighting: Literal["equal", "inverse", "kernel"] = "kernel"
    exclude: set[Year] = Field(default_factory=set)
    forecast_indices: set[str] = Field(default_factory=set)
    physical_days: int = Field(default=3, ge=1, le=10)

    @model_validator(mode="after")
    def valid_experiment(self):
        if self.target < self.issue or self.archive.last >= self.issue.year:
            raise ValueError("يجب أن يسبق الأرشيف سنة الإصدار وأن تبدأ الفترة الهدف منذ الإصدار")
        if self.horizon != "week" and self.target.day != 1:
            raise ValueError("تبدأ الفترات الشهرية والموسمية في اليوم الأول للشهر")
        if not self.forecast_indices.issubset({k for k, w in self.indices.items() if w > 0}):
            raise ValueError("اختر وزنًا موجبًا لكل مؤشر تنبؤي")
        if not any(self.indices.values()) and not any(x.weight for x in self.physical):
            raise ValueError("اختر مؤشرًا أو حقلًا واحدًا بوزن موجب")
        return self


class Composite(Grid):
    target: date
    horizon: Horizon
    baseline: Span
    members: list[Member] = Field(default_factory=list, max_length=150)
    kind: Kind = "anomaly"
    other: Span | None = None
    threshold: FiniteFloat | None = None
    blend: float = Field(default=0, ge=0, le=1)
    projection: Literal["plate", "lambert", "robinson"] = "plate"
    width: int = Field(default=1350, ge=600, le=3200)
    height: int = Field(default=1080, ge=480, le=2400)

    @model_validator(mode="after")
    def valid_composite(self):
        if self.horizon != "week" and (self.target.day != 1 or any(
                m.start.day != 1 or m.start.month != self.target.month for m in self.members)):
            raise ValueError("يجب أن تتوافق بدايات الأشهر مع شهر الهدف")
        if self.kind not in {"climatology", "comparison"} and self.blend != 1 and not any(m.weight for m in self.members):
            raise ValueError("أدخل نظيرًا واحدًا على الأقل بوزن موجب")
        if len({m.start for m in self.members}) != len(self.members):
            raise ValueError("تاريخ نظير مكرر")
        if self.kind in {"accumulation", "percent", "relative"} and self.field != "rain":
            raise ValueError("نوع الخريطة المحدد خاص بالهطول")
        if self.kind == "comparison" and not self.other or self.kind == "probability" and self.threshold is None:
            raise ValueError("حدد فترة المقارنة أو العتبة")
        return self


class Verification(Model):
    experiment: Rank
    grid: Grid
    baseline: Span
    calibration: Span
    testing: Span
    months: list[Annotated[int, Field(ge=1, le=12)]] = Field(min_length=1, max_length=12)
    blend: float = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def partitions(self):
        if self.baseline.last >= self.calibration.first or self.calibration.last >= self.testing.first:
            raise ValueError("افصل المناخ التدريبي والمعايرة والاختبار زمنيًا")
        if self.experiment.archive.first >= self.calibration.first or len(set(self.months)) != len(self.months):
            raise ValueError("تحقق من سنوات التدريب والأشهر")
        if self.testing.last >= self.experiment.issue.year:
            raise ValueError("يجب أن يسبق الاختبار المستقل إصدار التجربة")
        return self


def same_year(day: date, year: int):
    return day.replace(year=year, day=min(day.day, calendar.monthrange(year, day.month)[1]))


def period_end(day: date, horizon: Horizon):
    if horizon == "week":
        return day + timedelta(days=6)
    months = 1 if horizon == "month" else 3
    offset = day.month - 1 + months
    return date(day.year + offset // 12, offset % 12 + 1, 1) - timedelta(days=1)
