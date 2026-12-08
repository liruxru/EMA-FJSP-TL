# EMA-FJSP-TL

Reference implementation of **EMA**, a multi-objective evolutionary algorithm for the
**energy-aware flexible job-shop scheduling problem with tool life (EFJSP-TL)**, together
with the five baseline algorithms used in the comparison study.

The repository contains the algorithm and the experiment drivers only. Instances and
witness schedules live in a separate repository:
[EMA-FJSP-Dataset](https://github.com/liruxru/EMA-FJSP-Dataset) (see [Data](#data)).

## Problem

Each operation can be processed on a machine from an alternative set and requires a tool
from a tool set; every tool has a finite life measured in processing time. A solution must
assign each operation a machine, a tool, a position in the machine sequence and a position
in the tool sequence, and must satisfy precedence, machine capacity and tool life.

Three objectives are minimised simultaneously:

| Symbol  | Objective | Definition |
|---------|-----------|------------|
| Cmax    | makespan | completion time of the last operation |
| TEC     | total energy consumption | processing, tool change, transport and standby energy |
| MAD-MW  | machine load balance | mean absolute deviation of machine workloads |

## Algorithm

EMA maintains a population of chromosomes encoded as three vectors (operation sequence,
machine assignment, tool assignment). Each generation performs:

1. binary tournament selection, uniform crossover and mutation;
2. environmental selection by reference-point niching;
3. local search on every non-dominated individual, with nine neighbourhood operators;
4. success/failure memory (SM-FM) that reweights the operators, bounded by a floor and a
   cap, plus a stagnation-triggered uniform exploration phase;
5. a cross-generation archive used for the success criterion and for the returned front.

The ablation variants disable one component at a time:

| Variant | Change | Question |
|---------|--------|----------|
| EMA     | full method | - |
| EMA1    | random feasible initialisation | contribution of the heuristic initialisation |
| EMA2    | uniform operator selection | contribution of the success feedback |
| EMA3    | archive not used in the success criterion | contribution of the archive as feedback |
| EMA4    | no archive | necessity of the archive |

## Baselines

`ema1124/comparison_algorithms.py` implements MOEA/D, NSGA-II-SA-VNS, NSGA-III,
SPAMA-style and SPEA2 on top of the same decoder, operators and budget, so that the only
difference between algorithms is the search framework.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src            # Windows: set PYTHONPATH=src
```

Python 3.10 or newer is required.

The scheduler uses a small C kernel for the critical-path scoring. Pre-built binaries for
Windows (`_kernel_lib.dll`) are included; on Linux build it once with

```bash
gcc -O2 -shared -fPIC src/ema1124/_kernel.c -o src/ema1124/_kernel_lib.so
```

Without the binary the package falls back to a pure-Python implementation that produces
identical schedules at roughly a third of the speed.

## Data

Instances are distributed in
[EMA-FJSP-Dataset](https://github.com/liruxru/EMA-FJSP-Dataset). Clone it next to this
repository so that the directory looks like

```
data/instances/
├── MK01-L.json
├── MK01-L.witness.json
├── MK01-M.json
├── MK01-M.witness.json
└── ...
```

`<case>.witness.json` holds one feasible schedule (`os`, `ms`, `ts`) used as a fallback by
the random-initialisation variant. See `docs/INSTANCES.md` for the instance schema.

## Usage

Ablation study (five variants, two seeds, 20 000 evaluations):

```bash
python scripts/run_ablation.py \
    --dataset data/instances \
    --output results/ablation \
    --variants EMA EMA1 EMA2 EMA3 EMA4 \
    --seeds 1209 7 \
    --max-nfes 20000 \
    --preset paper \
    --workers 8
```

Six-algorithm comparison:

```bash
python scripts/run_comparison.py \
    --dataset data/instances \
    --output results/comparison \
    --seeds 1124 \
    --max-nfes 20000 \
    --workers 8
```

Indicators from the recorded fronts:

```bash
python scripts/compute_metrics.py --results results/ablation --save results/ablation/summary.json
```

## Configuration presets

`--preset` selects the operator-selection settings:

| Preset | Description |
|--------|-------------|
| `paper` | final settings: smoothing, weight floor 0.10, weight cap 0.25, stagnation exploration 0.50 |
| `baseline` | plain success-ratio weights without floor, cap or exploration |

Both are defined in `src/ema1124/configs.py`.

## Output

Each run writes one JSON file:

```json
{
  "instance": "MK01-M",
  "variant": "EMA",
  "seed": 1209,
  "max_nfes": 20000,
  "generations": 140,
  "seconds": 512.3,
  "front": [[98.0, 1643.95, 28.17], ...],
  "operator_calls": [274, 897, ...],
  "operator_successes": [45, 190, ...],
  "preset": "paper"
}
```

`compute_metrics.py` turns a directory of such files into IGD, hypervolume, spacing and
front size per method.

## Repository layout

```
src/ema1124/       algorithm, decoder, operators, archive, baselines
scripts/           ablation driver, comparison driver, indicators
tests/             unit tests for the decoder and the operators
docs/              instance schema
data/              placeholder for the instances repository
```

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

## Citation

If you use this code, please cite the accompanying paper.

## License

Released for academic use. Contact the authors before any commercial use.
