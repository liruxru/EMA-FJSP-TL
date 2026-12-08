from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ema1124.algorithm import run
from ema1124.configs import DEFAULT_NFES, build_config
from ema1124.instance import load_instance
from ema1124.schedule import Chromosome

VARIANTS = ("EMA", "EMA1", "EMA2", "EMA3", "EMA4")
VARIANT_DESCRIPTION = {
    "EMA": "full method",
    "EMA1": "random initialisation instead of the heuristic one",
    "EMA2": "uniform operator selection without success feedback",
    "EMA3": "success criterion without the cross-generation archive",
    "EMA4": "no cross-generation archive",
}


def load_witness(path: Path) -> Chromosome:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return Chromosome(tuple(payload["os"]), tuple(payload["ms"]), tuple(payload["ts"]))


def run_one(job: tuple) -> dict:
    case, variant, seed, dataset, output, preset, max_nfes = job
    dataset = Path(dataset)
    output = Path(output)
    instance = load_instance(dataset / f"{case}.json")
    witness = load_witness(dataset / f"{case}.witness.json")
    config = build_config(max_nfes=max_nfes, seed=seed, preset=preset)
    started = time.perf_counter()
    result = run(instance, config, variant=variant, random_base=witness)
    payload = {
        "instance": case,
        "variant": variant,
        "seed": seed,
        "max_nfes": result.nfes,
        "generations": len(result.history),
        "seconds": round(time.perf_counter() - started, 3),
        "front": [[round(float(v), 6) for v in c.objectives] for c in result.archive],
        "operator_calls": list(result.operator_calls),
        "operator_successes": list(result.operator_successes),
        "preset": preset,
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{case}__{variant}__{seed}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def list_cases(dataset: Path) -> list[str]:
    return sorted(p.stem for p in dataset.glob("*.json") if not p.stem.endswith(".witness"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="directory holding <case>.json and <case>.witness.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--cases", nargs="+", default=None,
                        help="subset of case names; default is every case found")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1124])
    parser.add_argument("--max-nfes", type=int, default=DEFAULT_NFES)
    parser.add_argument("--preset", default="paper", choices=("paper", "baseline"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    cases = args.cases or list_cases(args.dataset)
    jobs = [(case, variant, seed, str(args.dataset), str(args.output),
             args.preset, args.max_nfes)
            for case in cases for variant in args.variants for seed in args.seeds]
    print(f"{len(jobs)} runs, {len(cases)} cases, workers={args.workers}")

    finished = 0
    with ProcessPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for future in as_completed(futures):
            finished += 1
            payload = future.result()
            print(f"[{finished}/{len(jobs)}] {payload['instance']:10} "
                  f"{payload['variant']:5} seed={payload['seed']:<6} "
                  f"front={len(payload['front']):3d} {payload['seconds'] / 60:.1f} min",
                  flush=True)


if __name__ == "__main__":
    main()
