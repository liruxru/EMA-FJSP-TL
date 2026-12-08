import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "instances"
SRC = ROOT / "src"

DUMP = """
import json
import sys
sys.path.insert(0, r"__SRC__")
from ema1124.algorithm import Config, run
from ema1124.instance import load_instance
from ema1124.schedule import Chromosome, evaluate

case = "__CASE__"
root = r"__INSTANCES__"
instance = load_instance(root + "/" + case + ".json")
witness = json.load(open(root + "/" + case + ".witness.json", encoding="utf-8"))
base = Chromosome(tuple(witness["os"]), tuple(witness["ms"]), tuple(witness["ts"]))
result = run(instance, Config(ps=100, pc=0.9, pm=0.1, lp=0.6, max_nfes=120, seed=7),
             variant="EMA", random_base=base)
batch = [c.chromosome for c in result.archive[:3]] + [base]
payload = []
for chromosome in batch:
    schedule = evaluate(instance, chromosome)
    payload.append({
        "objectives": list(schedule.objectives),
        "machines": schedule.machine_orders,
        "tools": schedule.tool_orders,
        "starts": [record.start for record in schedule.records],
    })
print(json.dumps(payload))
"""


def dump(case: str, disable_kernel: bool):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    if disable_kernel:
        env["EMA_NO_KERNEL"] = "1"
    else:
        env.pop("EMA_NO_KERNEL", None)
    code = (DUMP.replace("__SRC__", str(SRC))
                .replace("__INSTANCES__", str(DATA))
                .replace("__CASE__", case))
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=env, timeout=900)
    if result.returncode != 0:
        raise AssertionError(result.stderr[-2000:])
    return json.loads(result.stdout)


class KernelEquivalenceTests(unittest.TestCase):
    def test_kernel_matches_python(self):
        try:
            from ema1124 import _kernel
        except ImportError:
            self.skipTest("package not importable")
        sys.path.insert(0, str(SRC))
        from ema1124 import _kernel
        if _kernel.load() is None:
            self.skipTest("kernel library not built")
        if not (DATA / "MK01-H.json").exists():
            self.skipTest("dataset not available")

        for case in ("MK01-H", "MK04-H"):
            with self.subTest(case=case):
                fast = dump(case, disable_kernel=False)
                slow = dump(case, disable_kernel=True)
                self.assertEqual(fast, slow)


if __name__ == "__main__":
    unittest.main()
