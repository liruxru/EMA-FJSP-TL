from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def dominates(a, b) -> bool:
    return (all(x <= y + 1e-10 for x, y in zip(a, b))
            and any(x < y - 1e-10 for x, y in zip(a, b)))


def non_dominated(points):
    unique = sorted({tuple(float(v) for v in p) for p in points})
    return [p for p in unique if not any(dominates(q, p) for q in unique)]


def igd(approx, reference, spans) -> float:
    def distance(p, q):
        return math.sqrt(sum(((p[k] - q[k]) / spans[k]) ** 2 for k in range(3)))
    return sum(min(distance(p, q) for p in approx) for q in reference) / len(reference)


def dominated_area_2d(points, rx, ry) -> float:
    if not points:
        return 0.0
    area, min_y, previous_x = 0.0, ry, None
    for x, y in sorted(set(points)):
        if previous_x is not None and x > previous_x:
            area += (x - previous_x) * (ry - min_y)
        previous_x = x
        min_y = min(min_y, y)
    if previous_x is not None and rx > previous_x:
        area += (rx - previous_x) * (ry - min_y)
    return area


def hypervolume(points, reference) -> float:
    pts = [p for p in points if all(p[i] < reference[i] for i in range(3))]
    if not pts:
        return 0.0
    levels = sorted({p[2] for p in pts})
    total, previous_z, active = 0.0, None, []
    for z in levels:
        if previous_z is not None and z > previous_z:
            total += dominated_area_2d([(p[0], p[1]) for p in active],
                                       reference[0], reference[1]) * (z - previous_z)
        active = [p for p in pts if p[2] <= z]
        previous_z = z
    if previous_z is not None and reference[2] > previous_z:
        total += dominated_area_2d([(p[0], p[1]) for p in active],
                                   reference[0], reference[1]) * (reference[2] - previous_z)
    return total


def spacing(points) -> float:
    pts = sorted(points)
    if len(pts) < 2:
        return 0.0
    distances = [min(math.dist(p, q) for j, q in enumerate(pts) if j != i)
                 for i, p in enumerate(pts)]
    mean = statistics.mean(distances)
    return math.sqrt(sum((d - mean) ** 2 for d in distances) / (len(distances) - 1))


def coverage(a_front, b_front) -> float:
    if not b_front:
        return 0.0
    return sum(1 for b in b_front if any(dominates(a, b) for a in a_front)) / len(b_front)


def load_runs(folder: Path) -> dict:
    grouped: dict[str, dict[str, list]] = {}
    for path in sorted(folder.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        case = payload["instance"]
        name = payload.get("variant") or payload.get("algorithm")
        grouped.setdefault(case, {}).setdefault(name, []).append(
            [tuple(p) for p in payload["front"]])
    return grouped


def summarise(folder: Path) -> dict:
    grouped = load_runs(folder)
    cases = sorted(grouped)
    names = sorted({name for case in cases for name in grouped[case]})
    per_case = {name: {} for name in names}
    for case in cases:
        pooled = [p for name in names for front in grouped[case][name] for p in front]
        lows = [min(p[k] for p in pooled) for k in range(3)]
        highs = [max(p[k] for p in pooled) for k in range(3)]
        spans = [max(highs[k] - lows[k], 1e-9) for k in range(3)]
        reference = non_dominated(pooled)
        for name in names:
            fronts = grouped[case][name]
            normalised = [[tuple((p[k] - lows[k]) / spans[k] for k in range(3)) for p in front]
                          for front in fronts]
            per_case[name][case] = {
                "igd": statistics.mean(igd(front, reference, spans) for front in fronts),
                "hv": statistics.mean(hypervolume(front, (1.1, 1.1, 1.1))
                                      for front in normalised),
                "spacing": statistics.mean(spacing(sorted(front)) for front in fronts),
                "size": statistics.mean(len(front) for front in fronts),
            }
    summary = {"cases": cases, "methods": names, "per_case": per_case}
    print(f"{'method':24} {'IGD':>9} {'HV':>9} {'Spacing':>9} {'front':>7}")
    for name in names:
        values = per_case[name]
        print(f"{name:24} {statistics.mean(v['igd'] for v in values.values()):9.4f} "
              f"{statistics.mean(v['hv'] for v in values.values()):9.4f} "
              f"{statistics.mean(v['spacing'] for v in values.values()):9.3f} "
              f"{statistics.mean(v['size'] for v in values.values()):7.1f}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()
    summary = summarise(args.results)
    if args.save:
        args.save.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
