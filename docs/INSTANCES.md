# Instances

Each instance is a JSON file with the following fields.

| Field | Type | Meaning |
|-------|------|---------|
| `name` | string | instance identifier |
| `source` | string | provenance of the benchmark data |
| `counts` | list[int] | number of operations of every job, in job order |
| `machines` | int | number of machines |
| `tools` | int | number of tools |
| `alternatives` | list[list[list[int]]] | for every operation, the list of (machine, tool) pairs able to process it |
| `travel` | list[list[float]] | transport time between machines; index 0 is the load/unload station |
| `loading` | list[list[float]] | machine x tool loading time |
| `unloading` | list[list[float]] | machine x tool unloading time |

Operations are numbered consecutively over jobs: the operations of job `j` occupy the
indices `offset(j) .. offset(j) + counts[j] - 1`.

Processing times follow the benchmark convention and are derived from the machine and the
tool selected for the operation.

## Witness files

Every instance ships with a `<case>.witness.json` holding one feasible schedule:

| Field | Type | Meaning |
|-------|------|---------|
| `os` | list[int] | operation sequence (job identifiers in execution order) |
| `ms` | list[int] | machine assigned to every operation |
| `ts` | list[int] | tool assigned to every operation |

The random-initialisation variant uses the witness as a fallback when random construction
cannot satisfy the tool lives; without it that variant would abort on tight instances.

## Validation

```python
from ema1124.instance import load_instance
from ema1124.schedule import Chromosome, evaluate

instance = load_instance("data/instances/MK01-M.json")
chromosome = Chromosome((0, 1, 0, ...), (2, 1, 5, ...), (3, 1, 4, ...))
schedule = evaluate(instance, chromosome)
print(schedule.objectives)
```
