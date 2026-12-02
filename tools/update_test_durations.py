# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fold the ``tests/test-durations.json`` of CI shards into ``tools/test_durations.json``.

Each shard of a tier writes the measured wall time and test count of every file it ran; a file split into chunks
appears in several shards and is summed. Download the shards' report artifacts of one run, then::

    python tools/update_test_durations.py <shard>/tests/test-durations.json ...

The tier comes from the marker the shards ran with (see ``TIER_MARKERS`` in ``tools/_selection.py``). Files the run
measured replace their entries; files it did not run keep theirs. Commit the result to rebalance the shards.
"""

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _selection import DURATIONS_FILE, TIER_MARKERS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", nargs="+", help="test-durations.json files written by the shards of one run")
    args = parser.parse_args()

    measured: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    tiers = set()
    for path in args.reports:
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
        tiers.add(next((tier for tier, marker in TIER_MARKERS.items() if marker == report["marker"]), None))
        for file, entry in report["files"].items():
            measured[file][0] += entry["seconds"]
            measured[file][1] += entry["tests"]
    if len(tiers) != 1 or None in tiers:
        raise SystemExit(f"The reports must all come from one tier of {sorted(TIER_MARKERS)}; got markers for {tiers}")
    (tier,) = tiers

    with open(DURATIONS_FILE, encoding="utf-8") as handle:
        table = json.load(handle)
    table.setdefault(tier, {}).update({file: [round(seconds, 1), tests] for file, (seconds, tests) in measured.items()})
    table[tier] = dict(sorted(table[tier].items()))
    with open(DURATIONS_FILE, "w", encoding="utf-8") as handle:
        json.dump(table, handle, indent=1)
        handle.write("\n")
    print(f"Updated {len(measured)} files of the {tier!r} tier in {DURATIONS_FILE}")


if __name__ == "__main__":
    main()
