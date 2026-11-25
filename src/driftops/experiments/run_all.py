"""Run every experiment and rebuild results/summary.json.

  python -m driftops.experiments.run_all            # detection, recovery, overhead, summary
  python -m driftops.experiments.run_all --loadtest # also the Locust load test (needs Locust)

The Evidently cross-check needs its own venv; see driftops/experiments/evidently_check.py.
"""

from __future__ import annotations

import argparse
import time

from driftops.experiments import detection, overhead, recovery, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loadtest", action="store_true")
    args = parser.parse_args()
    start = time.time()
    for name, step in [
        ("detection", detection.main),
        ("recovery", recovery.main),
        ("overhead", overhead.main),
    ]:
        print(f"\n== {name}")
        step()
    if args.loadtest:
        from driftops.experiments import loadtest

        print("\n== load test")
        loadtest.main()
    print("\n== summary")
    summary.main()
    print(f"\nall experiments done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
