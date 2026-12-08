from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from .algorithm import Config, run
from .instance import load_instance
from .pareto import dominates


LEVELS = {

    "ps": (80, 100, 120, 150),
    "pc": (0.6, 0.7, 0.8, 0.9),
    "pm": (0.05, 0.10, 0.15, 0.20),

    "lp": (0.4, 0.5, 0.6, 0.7),
}


def _gf4_mul(a: int, b: int) -> int:
    result = 0
    while b:
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
        if a & 4:
            a ^= 7
    return result


def l16() -> list[tuple[int, int, int, int]]:
    rows = [(a, b, a ^ b, a ^ _gf4_mul(2, b)) for a in range(4) for b in range(4)]
    for x in range(4):
        for y in range(x + 1, 4):
            if len({(row[x], row[y]) for row in rows}) != 16:
                raise AssertionError("The orthogonal-array columns are not pairwise balanced")
    return rows


def _nondominated_points(points: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    unique = list(dict.fromkeys(points))
    return [p for p in unique if not any(dominates(q, p) for q in unique)]


def _igd(approx: list[tuple[float, float, float]], reference: list[tuple[float, float, float]],
         lows: tuple[float, ...], highs: tuple[float, ...]) -> float:
    def distance(a, b):
        return math.sqrt(sum(((a[k] - b[k]) / max(1e-9, highs[k] - lows[k])) ** 2 for k in range(3)))
    return sum(min(distance(ref, point) for point in approx) for ref in reference) / len(reference)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json_atomic(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def _save_effects_plot(path: Path, effects: list[dict]) -> None:
    width, height = 1360, 780
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((50, 25), "L16 parameter main effects - mean normalized IGD", fill="#172436")
    all_values = [row["mean_igd"] for row in effects]
    low, high = min(all_values), max(all_values)
    span = max(high - low, 1e-9)
    for panel, key in enumerate(LEVELS):
        col, row = panel % 2, panel // 2
        left, top = 55 + col * 670, 80 + row * 340
        x0, x1, y0, y1 = left + 95, left + 595, top + 35, top + 255
        draw.text((left + 5, top), key.upper(), fill="#172436")
        draw.line((x0, y0, x0, y1), fill="#44546A", width=2)
        draw.line((x0, y1, x1, y1), fill="#44546A", width=2)
        points = []
        for i, level in enumerate(LEVELS[key]):
            value = next(x["mean_igd"] for x in effects if x["factor"] == key and x["level"] == level)
            x = x0 + i * (x1 - x0) / 3
            y = y1 - 12 - (value - low) / span * (y1 - y0 - 24)
            points.append((x, y))
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#2570B8")
            draw.text((x - 18, y1 + 12), str(level), fill="#44546A")
            draw.text((x - 21, y - 23), f"{value:.3f}", fill="#2570B8")
        draw.line(points, fill="#2570B8", width=3)
        draw.text((left + 5, y0 - 5), f"{high:.3f}", fill="#65758A")
        draw.text((left + 5, y1 - 15), f"{low:.3f}", fill="#65758A")
    image.save(path)


def run_l16(instance_paths: list[str | Path], output: str | Path, *, max_nfes: int = 20000,
            repeats: int = 10, seed: int = 1124) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run_folder = output / "runs"
    run_folder.mkdir(exist_ok=True)
    instances = [load_instance(p) for p in instance_paths]
    if len({instance.name for instance in instances}) != len(instances):
        raise ValueError("Instance names must be unique for checkpoint filenames")
    source_hashes = {load_instance(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                     for path in instance_paths}
    implementation = hashlib.sha256()
    for filename in ("algorithm.py", "operators.py", "schedule.py", "instance.py", "pareto.py", "orthogonal.py"):
        implementation.update((Path(__file__).parent / filename).read_bytes())
    implementation_hash = implementation.hexdigest()
    trial_rows = []
    solution_sets: dict[str, list[tuple[int, int, list[tuple[float, float, float]]]]] = {x.name: [] for x in instances}
    for trial, levels in enumerate(l16(), start=1):
        values = {key: LEVELS[key][level] for key, level in zip(LEVELS, levels)}
        for instance_index, instance in enumerate(instances):
            for repetition in range(repeats):
                run_seed = seed + 100_003 * trial + 1009 * repetition + 17 * instance_index
                config = Config(**values, max_nfes=max_nfes, seed=run_seed)
                checkpoint = run_folder / f"{instance.name}_trial{trial:02d}_repeat{repetition + 1:02d}.json"
                identity = {"trial": trial, "instance": instance.name, "repeat": repetition + 1,
                            "source_sha256": source_hashes[instance.name],
                            "implementation_sha256": implementation_hash, "config": config.__dict__}
                if checkpoint.exists():
                    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                    if saved.get("identity") != identity:
                        raise ValueError(f"Checkpoint settings differ: {checkpoint}")
                    points = [tuple(p) for p in saved["points"]]
                    nfes = saved["nfes"]
                    status = "resumed"
                else:
                    result = run(instance, config)
                    points = [candidate.objectives for candidate in result.archive]
                    nfes = result.nfes
                    _write_json_atomic(checkpoint, {"identity": identity, "points": points, "nfes": nfes,
                                                    "generations": result.generations})
                    status = "completed"
                solution_sets[instance.name].append((trial, repetition + 1, points))
                trial_rows.append({"trial": trial, "instance": instance.name, "repeat": repetition + 1,
                                   "seed": run_seed, **values, "nfes": nfes,
                                   "front_size": len(points), "igd": None})
                print(f"L16 {trial:02d}/16 {instance.name} repeat {repetition + 1}/{repeats}: {status}", flush=True)
    reference_sets: dict[str, list[tuple[float, float, float]]] = {}
    for instance in instances:
        all_points = [p for _, _, points in solution_sets[instance.name] for p in points]
        reference = _nondominated_points(all_points)
        reference_sets[instance.name] = reference
        lows = tuple(min(p[k] for p in all_points) for k in range(3))
        highs = tuple(max(p[k] for p in all_points) for k in range(3))
        for row in trial_rows:
            if row["instance"] == instance.name:
                points = next(points for trial, repetition, points in solution_sets[instance.name]
                              if trial == row["trial"] and repetition == row["repeat"])
                row["igd"] = _igd(points, reference, lows, highs)
    _write_csv(output / "l16_runs.csv", trial_rows)
    summary = []
    for trial, levels in enumerate(l16(), start=1):
        subset = [row["igd"] for row in trial_rows if row["trial"] == trial]
        summary.append({"trial": trial, **{key: LEVELS[key][level] for key, level in zip(LEVELS, levels)},
                        "mean_igd": sum(subset) / len(subset), "runs": len(subset)})
    _write_csv(output / "l16_summary.csv", summary)
    effects = []
    for key in LEVELS:
        for value in LEVELS[key]:
            subset = [row["igd"] for row in trial_rows if row[key] == value]
            effects.append({"factor": key, "level": value, "mean_igd": sum(subset) / len(subset),
                            "runs": len(subset)})
    _write_csv(output / "factor_effects.csv", effects)
    _save_effects_plot(output / "main_effects.png", effects)
    (output / "reference_fronts.json").write_text(json.dumps(reference_sets, indent=2), encoding="utf-8")
    manifest = {"experiment": "Taguchi L16(4^4)", "instances": [x.name for x in instances],
                "max_nfes": max_nfes, "repeats": repeats, "seed": seed, "levels": LEVELS,
                "metric": "normalized IGD against pooled empirical nondominated reference",
                "pilot": max_nfes != 20000 or repeats != 10,
                "note": "Synthetic data and pilot settings are not publishable final experimental claims."}
    manifest["checkpoints"] = "runs/*.json; reused only when instance hash, implementation hash, and settings match"
    manifest["implementation_sha256"] = implementation_hash
    _write_json_atomic(output / "manifest.json", manifest)
    return manifest
