from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ema1124.comparison_algorithms import (
    ALGORITHMS,
    ComparisonConfig,
    run_comparison,
)
from ema1124.instance import load_instance
from ema1124.schedule import Chromosome


def load_witness(path: Path) -> Chromosome:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return Chromosome(tuple(payload["os"]), tuple(payload["ms"]), tuple(payload["ts"]))


def run_one(job: tuple) -> dict:
    case, algorithm, seed, dataset, output, max_nfes = job
    dataset = Path(dataset)
    output = Path(output)
    instance = load_instance(dataset / f"{case}.json")
    witness = load_witness(dataset / f"{case}.witness.json")
    config = ComparisonConfig(max_nfes=max_nfes, seed=seed)
    started = time.perf_counter()
    result = run_comparison(instance, algorithm, config, witness)
    payload = {
        "instance": case,
        "algorithm": algorithm,
        "seed": seed,
        "max_nfes": result.nfes,
        "generations": result.generations,
        "seconds": round(time.perf_counter() - started, 3),
        "front": [[round(float(v), 6) for v in c.objectives] for c in result.archive],
        "notes": result.notes,
        "stats": result.stats,
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{case}__{algorithm.replace('/', '_')}__{seed}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def list_cases(dataset: Path) -> list[str]:
    return sorted(p.stem for p in dataset.glob("*.json") if not p.stem.endswith(".witness"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS),
                        choices=list(ALGORITHMS))
    parser.add_argument("--cases", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1124])
    parser.add_argument("--max-nfes", type=int, default=20_000)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    cases = args.cases or list_cases(args.dataset)
    jobs = [(case, algorithm, seed, str(args.dataset), str(args.output), args.max_nfes)
            for case in cases for algorithm in args.algorithms for seed in args.seeds]
    print(f"{len(jobs)} runs, {len(cases)} cases, {len(args.algorithms)} algorithms")

    finished = 0
    with ProcessPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for future in as_completed(futures):
            finished += 1
            payload = future.result()
            print(f"[{finished}/{len(jobs)}] {payload['instance']:10} "
                  f"{payload['algorithm']:22} seed={payload['seed']:<6} "
                  f"front={len(payload['front']):3d} {payload['seconds'] / 60:.1f} min",
                  flush=True)


if __name__ == "__main__":
    main()
