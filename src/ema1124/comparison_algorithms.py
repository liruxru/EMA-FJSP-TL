from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

from .algorithm import Candidate, Config, run as run_ema
from .instance import Instance
from .operators import crossover, initialize, mutate, neighbor, random_os
from .pareto import crowding, dominates, fronts, non_dominated, select, select_reference
from .schedule import Chromosome, Infeasible, evaluate

ALGORITHMS = ("EMA", "NSGA-III", "MOEA/D", "SPEA2", "NSGA-II-SA-VNS-adapted", "SPAMA-style-adapted")


HISTORY_SAMPLES = 100


def _history_grid(max_nfes: int, samples: int = HISTORY_SAMPLES) -> set[int]:
    if max_nfes <= 0:
        return set()
    step = max(1, max_nfes // max(1, samples))
    grid = {n for n in range(step, max_nfes + 1, step)}
    grid.add(max_nfes)
    return grid


@dataclass(frozen=True)
class ComparisonConfig:
    ps: int = 100
    max_nfes: int = 20_000
    seed: int = 1124
    pc: float = 0.6
    pm: float = 0.1
    nsga3_divisions: int = 7
    moead_neighbors: int = 20
    moead_mating_probability: float = 0.9
    moead_max_replacements: int = 2
    sa_initial_temperature: float = 5.0
    sa_final_temperature: float = 0.1
    sa_steps_per_call: int = 20
    spama_window: int = 30
    spama_elite_fraction: float = 0.15

    def validate(self) -> None:
        if self.ps < 4 or self.max_nfes < self.ps:
            raise ValueError("Require 4 <= population size <= MaxNFEs")
        if not 0 <= self.pc <= 1 or not 0 <= self.pm <= 1:
            raise ValueError("Invalid crossover or mutation probability")
        if not 0 < self.spama_elite_fraction <= 1 or self.sa_steps_per_call < 1:
            raise ValueError("Invalid local-search setting")


@dataclass
class ComparisonResult:
    algorithm: str
    archive: list[Candidate]
    nfes: int
    generations: int
    notes: dict
    history: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


class SearchState:
    def __init__(self, instance: Instance, config: ComparisonConfig, witness: Chromosome):
        self.instance, self.config, self.witness = instance, config, witness
        self.rng = random.Random(config.seed)
        self.nfes = 0
        self.report_front: list[Candidate] = []
        self.history: list[dict] = []
        self.history_grid = _history_grid(config.max_nfes)
        self.extra_stats: dict = {}

    def assess(self, chromosome: Chromosome) -> Candidate:
        if self.nfes >= self.config.max_nfes:
            raise RuntimeError("Evaluation budget exhausted")
        result = Candidate(evaluate(self.instance, chromosome))
        self.nfes += 1
        self.remember(result)
        if self.nfes in self.history_grid:
            self.snapshot()
        return result

    def snapshot(self) -> None:
        points = sorted([round(value, 6) for value in item.objectives]
                        for item in self.report_front)
        best = [min(point[axis] for point in points) for axis in range(3)] if points else None
        self.history.append({"nfes": self.nfes, "front_size": len(points),
                             "best": best, "points": points})

    def remember(self, candidate: Candidate) -> None:
        point = candidate.objectives
        if any(all(a <= b + 1e-10 for a, b in zip(old.objectives, point))
               for old in self.report_front):
            return
        self.report_front = [old for old in self.report_front
                             if not dominates(point, old.objectives)]
        self.report_front.append(candidate)

    def initial(self) -> Candidate:


        for _ in range(100):
            try:
                return self.assess(initialize(self.instance, self.rng, 0, 0))
            except Infeasible:
                pass
        fallback = Chromosome(random_os(self.instance, self.rng),
                              self.witness.ms, self.witness.ts)
        return self.assess(fallback)

    def variation(self, first: Candidate, second: Candidate, pc: float, pm: float) -> Candidate:
        try:
            chromosome = (crossover(self.instance, first.chromosome, second.chromosome, self.rng)
                          if self.rng.random() < pc else first.chromosome)
        except Infeasible:
            chromosome = first.chromosome
        if self.rng.random() < pm:
            try:
                chromosome = mutate(self.instance, chromosome, self.rng)
            except Infeasible:
                pass
        return self.assess(chromosome)

    def result(self, name: str, generations: int, notes: dict | None = None) -> ComparisonResult:
        return ComparisonResult(name, list(select(self.report_front, self.config.ps)),
                                self.nfes, generations, notes or {},
                                history=list(self.history),
                                stats={"history_samples": len(self.history), **self.extra_stats})


def _scores(population: list[Candidate]) -> tuple[dict[int, int], dict[int, float]]:
    rank, distance = {}, {}
    for level, front in enumerate(fronts(population)):
        rank.update({i: level for i in front})
        distance.update(crowding(population, front))
    return rank, distance


def _tournament(population: list[Candidate], rng: random.Random,
                scores: tuple[dict[int, int], dict[int, float]]) -> Candidate:
    rank, distance = scores
    a, b = rng.sample(range(len(population)), 2)
    return population[min((a, b), key=lambda i: (rank[i], -distance[i]))]


def _unique(items: list[Candidate]) -> list[Candidate]:
    seen, result = set(), []
    for item in items:
        key = item.chromosome.key()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _fill(state: SearchState, population: list[Candidate]) -> list[Candidate]:
    seen = {x.chromosome.key() for x in population}
    attempts = 0
    while len(population) < state.config.ps and state.nfes < state.config.max_nfes:
        candidate = state.initial()
        attempts += 1
        if candidate.chromosome.key() not in seen or attempts > 10 * state.config.ps:
            population.append(candidate)
            seen.add(candidate.chromosome.key())
    return population


def _simplex_weights(n: int, rng: random.Random) -> list[tuple[float, float, float]]:
    p = 1
    while (p + 1) * (p + 2) // 2 < n:
        p += 1
    vectors = [(a / p, b / p, (p - a - b) / p)
               for a in range(p + 1) for b in range(p - a + 1)]
    extreme = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    selected = extreme + rng.sample([x for x in vectors if x not in extreme], n - 3)
    return selected


def _moead(state: SearchState) -> ComparisonResult:
    c, rng = state.config, state.rng
    population = [state.initial() for _ in range(c.ps)]
    weights = _simplex_weights(c.ps, rng)
    neighbors = [sorted(range(c.ps), key=lambda j:
                        sum((weights[i][k] - weights[j][k]) ** 2 for k in range(3)))
                 [:min(c.moead_neighbors, c.ps)] for i in range(c.ps)]
    ideal = [min(x.objectives[k] for x in population) for k in range(3)]
    nadir = [max(x.objectives[k] for x in population) for k in range(3)]

    def scalar(point, weight):
        return max(max(weight[k], 1e-6) * abs(point[k] - ideal[k]) /
                   max(nadir[k] - ideal[k], 1e-9) for k in range(3))

    generations = 0
    while state.nfes < c.max_nfes:
        generations += 1
        for i in rng.sample(range(c.ps), c.ps):
            if state.nfes >= c.max_nfes:
                break
            pool = neighbors[i] if rng.random() < c.moead_mating_probability else list(range(c.ps))
            if len(pool) < 2:
                pool = list(range(c.ps))
            a, b = rng.sample(pool, 2)
            child = state.variation(population[a], population[b], c.pc, c.pm)
            for k in range(3):
                ideal[k] = min(ideal[k], child.objectives[k])
                nadir[k] = max(nadir[k], child.objectives[k])
            replaced = 0
            for j in rng.sample(neighbors[i], len(neighbors[i])):
                if scalar(child.objectives, weights[j]) <= scalar(population[j].objectives, weights[j]):
                    population[j] = child
                    replaced += 1
                    if replaced >= c.moead_max_replacements:
                        break
    return state.result("MOEA/D", generations, {"decomposition": "normalized Tchebycheff",
        "weight_count": len(weights), "neighborhood_size": c.moead_neighbors,
        "mating_probability": c.moead_mating_probability,
        "maximum_replacements": c.moead_max_replacements})


def _spea2_select(items: list[Candidate], size: int) -> list[Candidate]:
    items = _unique(items)
    n = len(items)
    if n <= size:
        return items
    wins = [[j for j in range(n) if dominates(items[i].objectives, items[j].objectives)]
            for i in range(n)]
    strengths = [len(row) for row in wins]
    raw = [sum(strengths[j] for j in range(n) if i in wins[j]) for i in range(n)]
    lows = [min(x.objectives[k] for x in items) for k in range(3)]
    spans = [max(max(x.objectives[k] for x in items) - lows[k], 1e-9) for k in range(3)]
    distances = [[math.sqrt(sum(((items[i].objectives[k] - items[j].objectives[k]) /
                                  spans[k]) ** 2 for k in range(3))) if i != j else 0.0
                  for j in range(n)] for i in range(n)]
    kth = max(1, min(n - 1, int(math.sqrt(n))))
    density = [1.0 / (sorted(distances[i])[kth] + 2.0) for i in range(n)]
    chosen = [i for i in range(n) if raw[i] == 0]
    if len(chosen) < size:
        chosen.extend(sorted((i for i in range(n) if raw[i] != 0),
                             key=lambda i: (raw[i] + density[i], i))[:size - len(chosen)])
    while len(chosen) > size:
        remove = min(chosen, key=lambda i: (tuple(sorted(distances[i][j] for j in chosen if j != i)), i))
        chosen.remove(remove)
    return [items[i] for i in chosen]


def _spea2(state: SearchState) -> ComparisonResult:
    c, rng = state.config, state.rng
    population = [state.initial() for _ in range(c.ps)]
    archive: list[Candidate] = []
    generations = 0
    while state.nfes < c.max_nfes:
        archive = _spea2_select(population + archive, c.ps)
        scores = _scores(archive)
        offspring = []
        while len(offspring) < c.ps and state.nfes < c.max_nfes:
            offspring.append(state.variation(_tournament(archive, rng, scores),
                                             _tournament(archive, rng, scores), c.pc, c.pm))
        population = offspring
        generations += 1
    return state.result("SPEA2", generations, {"archive_capacity": c.ps,
        "density_k": int(math.sqrt(2 * c.ps)), "mating": "binary tournament"})


def _nsga3(state: SearchState) -> ComparisonResult:
    c, rng = state.config, state.rng
    population = [state.initial() for _ in range(c.ps)]
    generations = 0
    while state.nfes < c.max_nfes:
        scores = _scores(population)
        offspring = []
        while len(offspring) < c.ps and state.nfes < c.max_nfes:
            offspring.append(state.variation(_tournament(population, rng, scores),
                                             _tournament(population, rng, scores), c.pc, c.pm))
        population = _fill(state, list(select_reference(_unique(population + offspring),
                                                         c.ps, rng, divisions=c.nsga3_divisions)))
        generations += 1
    return state.result("NSGA-III", generations, {"reference_divisions": c.nsga3_divisions,
        "reference_directions": (c.nsga3_divisions + 1) * (c.nsga3_divisions + 2) // 2})


def _cluster_parents(population: list[Candidate], rng: random.Random,
                     scores: tuple[dict[int, int], dict[int, float]]) -> tuple[Candidate, Candidate]:
    if rng.random() < 0.7:
        ordered = sorted(population, key=lambda x: x.objectives[0])
        groups = [ordered[i * len(ordered) // 4:(i + 1) * len(ordered) // 4]
                  for i in range(4)]
        group = rng.choice(groups)
        if len(group) >= 2:
            return tuple(rng.sample(group, 2))
    return _tournament(population, rng, scores), _tournament(population, rng, scores)


def _normalized_sum(point, lows, spans) -> float:
    return sum((point[k] - lows[k]) / spans[k] for k in range(3)) / 3


def _sa_vns(state: SearchState) -> ComparisonResult:
    c, rng = state.config, state.rng
    population = [state.initial() for _ in range(c.ps)]
    generations = 0
    local_calls = 0
    while state.nfes < c.max_nfes:
        scores = _scores(population)
        progress = state.nfes / c.max_nfes
        pc, pm = 0.95 - 0.35 * progress, 0.45 - 0.15 * progress
        offspring = []
        while len(offspring) < c.ps and state.nfes < c.max_nfes:
            a, b = _cluster_parents(population, rng, scores)
            offspring.append(state.variation(a, b, pc, pm))
        population = _fill(state, list(select(_unique(population + offspring), c.ps)))
        generations += 1
        if state.nfes >= c.max_nfes:
            break
        parent = rng.choice(non_dominated(population))
        current = parent
        lows = [min(x.objectives[k] for x in population) for k in range(3)]
        spans = [max(max(x.objectives[k] for x in population) - lows[k], 1e-9)
                 for k in range(3)]
        for step in range(c.sa_steps_per_call):
            if state.nfes >= c.max_nfes:
                break
            local_calls += 1
            operator = 1 + step % 9
            try:
                chromosome = neighbor(state.instance, current.chromosome, current.schedule,
                                      operator, rng)
            except Infeasible:
                continue
            child = state.assess(chromosome)
            delta = (_normalized_sum(child.objectives, lows, spans) -
                     _normalized_sum(current.objectives, lows, spans))
            fraction = step / max(1, c.sa_steps_per_call - 1)
            temperature = c.sa_initial_temperature * (
                c.sa_final_temperature / c.sa_initial_temperature) ** fraction
            if delta <= 0 or rng.random() < math.exp(-delta / temperature):
                current = child
            if (step + 1) % 20 == 0 and state.nfes < c.max_nfes:
                try:
                    perturbed = mutate(state.instance, current.chromosome, rng)
                    candidate = state.assess(perturbed)
                    if _normalized_sum(candidate.objectives, lows, spans) < _normalized_sum(current.objectives, lows, spans):
                        current = candidate
                except Infeasible:
                    pass
        population = _fill(state, list(select(_unique(population + [current]), c.ps)))
    state.extra_stats["local_attempts"] = local_calls
    return state.result("NSGA-II-SA-VNS-adapted", generations, {
        "source": "Zuo et al. 2026, adapted to three objectives and finite movable tools",
        "mating_clusters": 4, "intra_cluster_probability": 0.7,
        "local_neighborhoods": 9, "local_attempts": local_calls,
        "sa_acceptance": "equal-weight min-max-normalized objective sum",
        "temperature_start": c.sa_initial_temperature,
        "temperature_end": c.sa_final_temperature})


class SurpriseFeedback:
    def __init__(self, length: int):
        self.events: deque[tuple[int, bool]] = deque(maxlen=length)

    def probabilities(self) -> list[float]:
        calls = [sum(op == i for op, _ in self.events) for i in range(4)]
        successes = [sum(op == i and good for op, good in self.events) for i in range(4)]
        total = len(self.events)
        weights = [((successes[i] + 1) / (calls[i] + 2)) /
                   ((calls[i] + 1) / (total + 4) + 0.15) for i in range(4)]
        return [weight / sum(weights) for weight in weights]

    def record(self, operator: int, success: bool) -> None:
        self.events.append((operator, success))


def _spama_style(state: SearchState) -> ComparisonResult:
    c, rng = state.config, state.rng
    population = [state.initial() for _ in range(c.ps)]
    feedback = SurpriseFeedback(c.spama_window)
    local_ops = (6, 7, 8, 9)
    generations = 0
    local_calls = 0
    while state.nfes < c.max_nfes:
        scores = _scores(population)
        offspring = []
        while len(offspring) < c.ps and state.nfes < c.max_nfes:
            offspring.append(state.variation(_tournament(population, rng, scores),
                                             _tournament(population, rng, scores), 1.0, 0.2))
        population = _fill(state, list(select(_unique(population + offspring), c.ps)))
        generations += 1
        elites = non_dominated(population)
        rng.shuffle(elites)
        candidates = elites[:max(1, math.ceil(c.spama_elite_fraction * c.ps))]
        local_children = []
        for parent in candidates:
            if state.nfes >= c.max_nfes:
                break
            index = rng.choices(range(4), weights=feedback.probabilities(), k=1)[0]
            local_calls += 1
            try:
                chromosome = neighbor(state.instance, parent.chromosome,
                                      parent.schedule, local_ops[index], rng)
            except Infeasible:
                feedback.record(index, False)
                continue
            child = state.assess(chromosome)
            feedback.record(index, dominates(child.objectives, parent.objectives) or
                            not any(dominates(x.objectives, child.objectives)
                                    for x in state.report_front if x is not child))
            local_children.append(child)
        if local_children:
            population = _fill(state, list(select(_unique(population + local_children), c.ps)))
    state.extra_stats.update({
        "local_attempts": local_calls,
        "feedback_events": len(feedback.events),
        "operator_selection_counts": [sum(op == i for op, _ in feedback.events) for i in range(4)],
        "operator_success_counts": [sum(op == i and good for op, good in feedback.events)
                                    for i in range(4)]})
    return state.result("SPAMA-style-adapted", generations, {
        "source": "Li et al. 2023, SPD-inspired adaptation; not an exact reproduction",
        "feedback_window": c.spama_window, "elite_fraction": c.spama_elite_fraction,
        "local_neighborhoods": list(local_ops), "local_attempts": local_calls,
        "feedback_rule": "smoothed success rate divided by smoothed selection frequency"})


def run_comparison(instance: Instance, algorithm: str, config: ComparisonConfig,
                   witness: Chromosome) -> ComparisonResult:
    config.validate()
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    if algorithm == "EMA":
        trace: list[dict] = []

        def keep(nfes: int, points) -> None:
            ordered = sorted([round(value, 6) for value in point] for point in points)
            trace.append({"nfes": nfes, "front_size": len(ordered),
                          "best": [min(point[axis] for point in ordered) for axis in range(3)],
                          "points": ordered})

        step = max(1, config.max_nfes // HISTORY_SAMPLES)
        result = run_ema(instance, Config(ps=config.ps, pc=0.9, pm=0.1, lp=0.6,
                                          max_nfes=config.max_nfes, seed=config.seed),
                         trace_every=step, trace_callback=keep)
        return ComparisonResult("EMA", result.archive, result.nfes, result.generations,
                                {"lp": 0.6, "archive_capacity": config.ps},
                                history=trace,
                                stats={"operator_calls": list(result.operator_calls),
                                       "operator_successes": list(result.operator_successes),
                                       "history_samples": len(trace)})
    state = SearchState(instance, config, witness)
    if algorithm == "NSGA-III":
        return _nsga3(state)
    if algorithm == "MOEA/D":
        return _moead(state)
    if algorithm == "SPEA2":
        return _spea2(state)
    if algorithm == "NSGA-II-SA-VNS-adapted":
        return _sa_vns(state)
    return _spama_style(state)
