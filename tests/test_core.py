import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ema1124.algorithm import Config, Memory, run
from ema1124.energy_policy import StandbyConfig, apply_standby
from ema1124.instance import Alternative, Instance, generate_cases, load_instance
from ema1124.operators import crossover, initialize, mutate, neighbor
from ema1124.orthogonal import l16, run_l16
from ema1124.pareto import dominates, select_reference
from ema1124.schedule import (Chromosome, Infeasible, check_chromosome, evaluate,
                             evaluate_fixed_orders, validate_schedule)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        generate_cases(self.temp.name, count=1, seed=1124)
        self.instance = load_instance(Path(self.temp.name) / "SYN01.json")

    def tearDown(self):
        self.temp.cleanup()

    def test_all_initialization_rule_pairs_make_feasible_schedules(self):
        for m in range(4):
            for t in range(3):
                chromosome = initialize(self.instance, random.Random(100 + m * 3 + t), m, t)
                schedule = evaluate(self.instance, chromosome)
                validate_schedule(self.instance, schedule)
                self.assertAlmostEqual(sum(schedule.energy.values()), schedule.objectives[1])

    def test_crossover_mutation_and_nine_neighborhoods(self):
        rng = random.Random(42)
        a, b = initialize(self.instance, rng), initialize(self.instance, rng)
        child = crossover(self.instance, a, b, rng)
        mutated = mutate(self.instance, child, rng)
        schedule = evaluate(self.instance, mutated)
        for op in range(1, 10):
            moved = neighbor(self.instance, mutated, schedule, op, rng)
            check_chromosome(self.instance, moved)
            validate_schedule(self.instance, evaluate(self.instance, moved))

    def test_life_rejection(self):
        chromosome = initialize(self.instance, random.Random(7))
        raw = self.instance.to_dict()
        raw["life"] = [0.1] * self.instance.tools
        limited = Instance(**{**self.instance.__dict__, "life": tuple(raw["life"])})
        with self.assertRaises(Infeasible):
            check_chromosome(limited, chromosome)

    def test_gap_insertion_can_precede_an_already_placed_operation(self):
        instance = Instance(
            "gap_example", (2, 1), 2, 2,
            ((Alternative(0, 0, 10.0),), (Alternative(1, 0, 2.0),), (Alternative(1, 1, 2.0),)),
            ((0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0)),
            ((0.5, 0.5), (0.5, 0.5)), ((0.5, 0.5), (0.5, 0.5)),
            (30.0, 30.0), (4.0, 4.0), (0.5, 0.5), (1.0, 1.0), 0.5,
        )
        schedule = evaluate(instance, Chromosome((0, 0, 1), (0, 1, 1), (0, 0, 1)))
        self.assertEqual(schedule.machine_orders[1], (2, 1))
        validate_schedule(instance, schedule)

    def test_fixed_order_retiming_matches_decoder_and_rejects_missing_operation(self):
        chromosome = initialize(self.instance, random.Random(14))
        decoded = evaluate(self.instance, chromosome)
        fixed = evaluate_fixed_orders(self.instance, chromosome,
                                      decoded.machine_orders, decoded.tool_orders)
        self.assertEqual(decoded.objectives, fixed.objectives)
        self.assertEqual(decoded.energy, fixed.energy)
        invalid = tuple(tuple(order[1:]) if index == chromosome.ms[0] else order
                        for index, order in enumerate(decoded.machine_orders))
        with self.assertRaises(Infeasible):
            evaluate_fixed_orders(self.instance, chromosome, invalid, decoded.tool_orders)

    def test_short_run_reaches_budget(self):
        result = run(self.instance, Config(ps=20, max_nfes=80, seed=5))
        self.assertEqual(result.nfes, 80)
        self.assertTrue(result.archive)

    def test_reference_selection_preserves_better_front_and_size(self):
        class Point:
            def __init__(self, objectives):
                self.objectives = objectives

        points = [Point((1, 8, 8)), Point((8, 1, 8)), Point((8, 8, 1)),
                  Point((9, 9, 9)), Point((10, 10, 10)), Point((11, 11, 11))]
        selected = select_reference(points, 4, random.Random(13))
        self.assertEqual(len(selected), 4)
        self.assertTrue(all(point in selected for point in points[:3]))
        self.assertFalse(any(dominates(point.objectives, first.objectives)
                             for point in selected for first in points[:3]))

    def test_standby_policy_uses_only_free_machine_gaps(self):
        instance = Instance(
            "standby_example", (2, 1), 2, 2,
            ((Alternative(0, 0, 10.0),), (Alternative(1, 0, 2.0),), (Alternative(1, 1, 2.0),)),
            ((0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0)),
            ((0.5, 0.5), (0.5, 0.5)), ((0.5, 0.5), (0.5, 0.5)),
            (30.0, 30.0), (4.0, 4.0), (1.0, 1.0), (1.0, 1.0), 0.5,
        )
        schedule = evaluate(instance, Chromosome((0, 0, 1), (0, 1, 1), (0, 0, 1)))
        result = apply_standby(instance, schedule, StandbyConfig(0.1, 1.0, 1.0))
        self.assertTrue(result.gaps)
        self.assertGreater(result.savings, 0)
        self.assertAlmostEqual(sum(result.energy.values()), result.policy_tec)
        self.assertEqual(schedule.objectives[0], max(r.unload_end for r in schedule.records))

    def test_repeated_edits_preserve_feasibility_and_tool_life(self):
        rng = random.Random(2124)
        current = initialize(self.instance, rng)
        for iteration in range(100):
            base = evaluate(self.instance, current)
            if iteration % 3 == 0:
                current = mutate(self.instance, current, rng)
            elif iteration % 3 == 1:
                current = crossover(self.instance, current, initialize(self.instance, rng), rng)
            else:
                current = neighbor(self.instance, current, base, 1 + iteration % 9, rng)
            schedule = evaluate(self.instance, current)
            validate_schedule(self.instance, schedule)
            self.assertTrue(all(use <= life + 1e-8 for use, life in zip(schedule.tool_use, self.instance.life)))


class DesignTests(unittest.TestCase):
    def test_l16_pairwise_balance(self):
        rows = l16()
        self.assertEqual(len(rows), 16)
        for x in range(4):
            for y in range(x + 1, 4):
                self.assertEqual(len({(row[x], row[y]) for row in rows}), 16)

    def test_memory_window(self):
        m = Memory(2)
        m.record(1, True)
        m.record(2, False)
        m.record(1, False)
        self.assertEqual(m.calls[0], 1)
        self.assertEqual(m.successes[0], 0)
        self.assertAlmostEqual(sum(m.weights([1, 2, 3])), 1.0)

    def test_l16_checkpoints_resume_without_new_search(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "instances"
            output = root / "results"
            generate_cases(source, count=1, seed=9)
            path = source / "SYN01.json"
            run_l16([path], output, max_nfes=200, repeats=1, seed=9)
            self.assertEqual(len(list((output / "runs").glob("*.json"))), 16)
            self.assertTrue((output / "main_effects.png").exists())
            with patch("ema1124.orthogonal.run", side_effect=AssertionError("search should not rerun")):
                run_l16([path], output, max_nfes=200, repeats=1, seed=9)


if __name__ == "__main__":
    unittest.main()
