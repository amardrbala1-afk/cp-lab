"""Run from the repository root: python -m tools.reproduce_hindcast"""
import argparse
import json
from climatelab.models import Verification
from climatelab.verification import verify

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--product", choices=["pressure","rain","temperature","week"], default="pressure")
    product = parser.parse_args().product
    request = Verification.model_validate({
        "experiment":{"issue":"2025-01-01","target":"2025-02-01","horizon":"month",
                      "archive":{"first":1950,"last":1978},"indices":{"AO":1,"NAO":1,"PNA":1},"count":6},
        "grid":{"source":"r1","field":"slp","bounds":[32,43,28,39]},
        "baseline":{"first":1950,"last":1978},"calibration":{"first":1981,"last":1998},
        "testing":{"first":2000,"last":2023},"months":list(range(1,13))})
    if product == "week":
        request.experiment.horizon = "week"
        request.months = [2]
    elif product != "pressure":
        request.grid.field = "rain" if product == "rain" else "t2m"
        request.experiment.horizon = "month" if product == "rain" else "season"
        request.months = [1,2,12]
    print(json.dumps(verify(request),ensure_ascii=False,indent=2))
