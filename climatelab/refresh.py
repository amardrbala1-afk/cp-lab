"""Scheduled or one-shot updates. Use the same CPLAB_CACHE as the web server."""
import argparse
import json
import sys
from time import sleep

from .indices import SOURCES, refresh_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", nargs="+", choices=sorted(SOURCES))
    parser.add_argument("--interval-hours", type=int, choices=range(1, 169), metavar="1..168")
    args = parser.parse_args()
    while True:
        results = refresh_indices(args.products)
        print(json.dumps(results, ensure_ascii=False), flush=True)
        if not args.interval_hours:
            return int(any(r["status"] == "error" for r in results))
        sleep(args.interval_hours * 3600)


if __name__ == "__main__":
    sys.exit(main())
