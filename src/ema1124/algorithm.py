from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from .instance import Instance
from .operators import crossover, initialize, mutate, neighbor, random_os
from .pareto import (crowding, dominates, fronts, non_dominated, select,
                     select_hv, select_reference, select_volume)
from .schedule import Chromosome, Infeasible, Schedule, evaluate


@dataclass(frozen=True)
class Config:
    ps: int = 50
    pc: float = 0.8
    pm: float = 0.1
    lp: float = 0.5
    max_nfes: int = 1000
    seed: int = 1124

    smfm_pool: str = "dedicated"
    smfm_explore: float = 0.0
    smfm_smoothing: bool = True
    smfm_blend: float = 0.0
    hocs_sampling: bool = False
    hocs_share: float = 0.25
    strict_success: bool = False
    success_mode: str = "novel"

    directed_neighbors: bool = False
    hocs_mode: str = "crowding"
    hocs_period: int = 10
    hocs_slack: float = 1.0
    hocs_keep_extremes: bool = True

    ls_limit: int = 0
    ls_elite_per_objective: int = 0
    ls_targeted_operator: bool = False
    memory_window: int = 0

    skip_unchanged: bool = False
    hocs_target_prob: float = 0.0
    smfm_floor: float = 0.0
    smfm_weight_cap: float = 0.0

    hocs_replace: float = 0.0


    smfm_adapt_explore: float = 0.0


    smfm_adapt_window: int = 20
    success_reference: str = "archive"


    def validate(self) -> None:
        if self.ps < 4 or self.ps > self.max_nfes:
            raise ValueError("Population must be in [4, max_nfes]")
        if not (0 <= self.pc <= 1 and 0 <= self.pm <= 1 and 0 < self.lp <= 1):
            raise ValueError("Invalid Pc, Pm or LP")


@dataclass(frozen=True)
class Candidate:
    schedule: Schedule

    @property
    def objectives(self) -> tuple[float, float, float]:
        return self.schedule.objectives

    @property
    def chromosome(self) -> Chromosome:
        return self.schedule.chromosome


@dataclass
class Result:
    instance: str
    config: Config
    nfes: int
    generations: int
    archive: list[Candidate]
    history: list[dict]
    operator_calls: tuple[int, ...]
    operator_successes: tuple[int, ...]
    trace_fronts: list[dict] = field(default_factory=list)


    population_front: list[Candidate] = field(default_factory=list)

    def representative(self) -> Candidate:
        low = [min(x.objectives[k] for x in self.archive) for k in range(3)]
        high = [max(x.objectives[k] for x in self.archive) for k in range(3)]
        return min(self.archive, key=lambda x: sum(((x.objectives[k] - low[k]) / max(1e-9, high[k] - low[k])) ** 2
                                                    for k in range(3)))


class Memory:
    def __init__(self, length: int):
        self.events: deque[tuple[int, bool]] = deque(maxlen=max(1, length))
        self.calls = [0] * 9
        self.successes = [0] * 9

    def record(self, operator: int, success: bool) -> None:
        if len(self.events) == self.events.maxlen:
            old_op, old_success = self.events[0]
            self.calls[old_op - 1] -= 1
            self.successes[old_op - 1] -= int(old_success)
        self.events.append((operator, success))
        self.calls[operator - 1] += 1
        self.successes[operator - 1] += int(success)

    def weights(self, pool: list[int], smoothing: bool = True,
                blend: float = 0.0, floor: float = 0.0,
                cap: float = 0.0) -> list[float]:
        if smoothing:
            rates = [(self.successes[op - 1] + 1.0) / (self.calls[op - 1] + 2.0)
                     for op in pool]
        else:
            rates = [(self.successes[op - 1] / self.calls[op - 1]) if self.calls[op - 1] else 1.0
                     for op in pool]
            if sum(rates) <= 0:
                rates = [1.0] * len(pool)
        if floor > 0.0:
            ceiling = max(rates) if max(rates) > 0 else 1.0
            rates = [max(value, floor * ceiling) for value in rates]
        total = sum(rates)
        weights = [value / total for value in rates]
        if blend > 0.0:
            uniform = 1.0 / len(pool)
            weights = [(1.0 - blend) * w + blend * uniform for w in weights]
        if cap > 0.0 and weights:

            for _ in range(20):
                excess = sum(max(0.0, w - cap) for w in weights)
                if excess <= 1e-12:
                    break
                weights = [min(w, cap) for w in weights]
                slack = [i for i, w in enumerate(weights) if w < cap - 1e-12]
                base = sum(weights[i] for i in slack)
                if not slack or base <= 0.0:
                    break
                for i in slack:
                    weights[i] += excess * weights[i] / base
        return weights


def _unique(candidates: list[Candidate]) -> list[Candidate]:
    seen: set[tuple] = set()
    result = []
    for candidate in candidates:
        key = candidate.chromosome.key()
        if key not in seen:
            seen.add(key)
            result.append(candidate)
    return result


def _archive(items: list[Candidate], limit: int, mode: str = "crowding",
             slack: float = 1.0, keep_extremes: bool = True) -> list[Candidate]:
    unique = _unique(items)
    front = non_dominated(unique)
    if len(front) <= limit or (slack > 1.0 and len(front) <= limit * slack):

        return front
    if mode == "volume":
        return select_volume(front, limit)
    if mode == "hv":
        return select_hv(front, limit, keep_extremes=keep_extremes)
    return [x for x in select(front, limit)]


def _selection_scores(population: list[Candidate]) -> tuple[dict[int, int], dict[int, float]]:
    ranks: dict[int, int] = {}
    distances: dict[int, float] = {}
    for rank, front in enumerate(fronts(population)):
        for i in front:
            ranks[i] = rank
        distances.update(crowding(population, front))
    return ranks, distances


def _tournament(population: list[Candidate], rng: random.Random,
                scores: tuple[dict[int, int], dict[int, float]]) -> Candidate:
    ranks, distances = scores
    a, b = rng.sample(range(len(population)), 2)
    return population[min((a, b), key=lambda i: (ranks[i], -distances[i]))]


def _elite_objectives(archive: list[Candidate]) -> dict[tuple, int]:
    result = {}
    for axis in range(3):
        elite = min(archive, key=lambda x: x.objectives[axis])
        result.setdefault(elite.chromosome.key(), axis)
    return result


def _operator_pool(axis: int | None, rng: random.Random) -> list[int]:
    if axis is None:
        return list(range(1, 10))
    dedicated = 6 if axis == 0 else (rng.choice((7, 8)) if axis == 1 else 9)
    return [dedicated] + rng.sample([op for op in range(1, 10) if op != dedicated], 5)


def _target_operator(axis: int, energy_turn: int) -> int:
    return (6, 7 + energy_turn % 2, 9)[axis]


def _limit_search_candidates(
        front: list[Candidate], limit: int,
        elite_per_objective: int) -> list[tuple[Candidate, "int | None"]]:
    if limit <= 0 or not front:
        return [(candidate, None) for candidate in front]
    selected: list[tuple[Candidate, "int | None"]] = []
    used: set[tuple[float, float, float]] = set()
    if elite_per_objective > 0:
        for axis in range(3):
            values = [candidate.objectives[axis] for candidate in front]
            if max(values) - min(values) <= 1e-10:
                continue
            order = sorted(range(len(front)),
                           key=lambda i: (front[i].objectives[axis], front[i].objectives, i))
            taken = 0
            for index in order:
                if len(selected) >= limit or taken >= elite_per_objective:
                    break
                vector = front[index].objectives
                if vector in used:
                    continue
                selected.append((front[index], axis))
                used.add(vector)
                taken += 1
    if len(selected) < limit:
        distances = crowding(front, list(range(len(front))))
        order = sorted(range(len(front)),
                       key=lambda i: (-distances[i], front[i].objectives, i))
        for index in order:
            if len(selected) >= limit:
                break
            vector = front[index].objectives
            if vector in used:
                continue
            selected.append((front[index], None))
            used.add(vector)
    return selected


def run(instance: Instance, config: Config, variant: str = "EMA",
        random_base: Chromosome | None = None, trace_every: int | None = None,
        trace_callback: Callable[[int, list[tuple[float, float, float]]], None] | None = None) -> Result:
    config.validate()
    if variant not in {"EMA", "EMA1", "EMA2", "EMA3", "EMA4"}:
        raise ValueError(f"Unknown ablation variant: {variant}")
    rng = random.Random(config.seed)
    window = config.memory_window or round(config.lp * config.max_nfes)
    memory = Memory(window)
    nfes = 0
    trace_front: list[tuple[float, float, float]] = []
    trace_fronts: list[dict] = []

    def assess(chromosome: Chromosome) -> Candidate:
        nonlocal nfes
        if nfes >= config.max_nfes:
            raise RuntimeError("Evaluation budget exhausted")
        result = Candidate(evaluate(instance, chromosome))
        nfes += 1
        if trace_every:
            point = result.objectives
            if not any(all(a <= b + 1e-10 for a, b in zip(old, point)) for old in trace_front):
                trace_front[:] = [old for old in trace_front if not dominates(point, old)]
                trace_front.append(point)
            if nfes % trace_every == 0 or nfes == config.max_nfes:
                snapshot = sorted(trace_front)
                trace_fronts.append({"nfes": nfes, "points": snapshot})
                if trace_callback is not None:
                    trace_callback(nfes, snapshot)
        return result

    def feasible_initialization() -> Chromosome:


        for _ in range(100):
            try:
                if variant == "EMA1":
                    if random_base is not None:
                        chromosome = Chromosome(random_os(instance, rng), random_base.ms, random_base.ts)
                        for _ in range(rng.randint(1, 3)):
                            try:
                                chromosome = mutate(instance, chromosome, rng)
                            except Infeasible:
                                pass
                        return chromosome
                    return initialize(instance, rng, machine_rule=0, tool_rule=0)
                return initialize(instance, rng)
            except Infeasible:
                pass
        raise Infeasible("Could not initialize a life-feasible chromosome in 100 attempts")

    population = [assess(feasible_initialization()) for _ in range(config.ps)]
    archive = (_archive(population, config.ps) if variant != "EMA4"
               else non_dominated(population))
    history: list[dict] = []
    generation = 0
    last_improve = 0
    best_seen: tuple[float, float, float] | None = None
    while nfes < config.max_nfes:
        generation += 1
        offspring: list[Candidate] = []
        scores = _selection_scores(population)
        while len(offspring) < config.ps and nfes < config.max_nfes:
            p1, p2 = _tournament(population, rng, scores), _tournament(population, rng, scores)


            try:
                chromosome = (crossover(instance, p1.chromosome, p2.chromosome, rng)
                              if rng.random() < config.pc else p1.chromosome)
            except Infeasible:
                chromosome = p1.chromosome
            if rng.random() < config.pm:
                try:
                    chromosome = mutate(instance, chromosome, rng)
                except Infeasible:
                    pass
            offspring.append(assess(chromosome))
        population = [x for x in select_reference(_unique(population + offspring), config.ps, rng)]


        attempts = 0
        while len(population) < config.ps and nfes < config.max_nfes and attempts < config.ps:
            attempts += 1
            candidate = assess(feasible_initialization())
            if candidate.chromosome.key() not in {x.chromosome.key() for x in population}:
                population.append(candidate)
        if len(population) < 2:
            break


        if variant != "EMA4":
            mode = config.hocs_mode
            if mode == "hv" and generation % max(1, config.hocs_period) != 0:
                mode = "volume"
            archive = _archive(archive + population + offspring, config.ps, mode,
                               config.hocs_slack, config.hocs_keep_extremes)
        else:
            archive = non_dominated(population)


        search_candidates = non_dominated(population)


        if config.hocs_sampling and variant != "EMA4" and archive:
            archive_pool = [c for c in archive if c.chromosome.key()
                            not in {x.chromosome.key() for x in search_candidates}]
            extra = max(1, round(config.hocs_share * len(search_candidates))) \
                if archive_pool else 0
            if extra:
                search_candidates = search_candidates + rng.sample(
                    archive_pool, min(extra, len(archive_pool)))


        if config.hocs_replace > 0.0 and variant != "EMA4" and archive and search_candidates:
            keys = {x.chromosome.key() for x in search_candidates}
            archive_pool = [c for c in archive if c.chromosome.key() not in keys]
            count = min(int(round(config.hocs_replace * len(search_candidates))),
                        len(archive_pool), len(search_candidates) - 1)
            if count > 0:
                picked = rng.sample(archive_pool, count)
                search_candidates = search_candidates[:len(search_candidates) - count] + picked
        elites = _elite_objectives(search_candidates)


        axes: dict[tuple, "int | None"] = {}
        if config.ls_limit > 0:
            limited = _limit_search_candidates(search_candidates, config.ls_limit,
                                               config.ls_elite_per_objective)
            search_candidates = [candidate for candidate, _ in limited]
            axes = {candidate.chromosome.key(): axis for candidate, axis in limited}
        local_children: list[Candidate] = []
        infeasible_moves = 0
        energy_turn = 0

        for parent in search_candidates:
            if nfes >= config.max_nfes:
                break
            axis = axes.get(parent.chromosome.key())
            targeted = config.ls_targeted_operator and axis is not None


            forced = targeted
            if (not forced and config.hocs_target_prob > 0.0 and axis is not None
                    and variant in {"EMA", "EMA1", "EMA4"}):
                forced = rng.random() < config.hocs_target_prob
            if forced:
                operator = _target_operator(axis, energy_turn)
                if axis == 1:
                    energy_turn += 1
                pool = [operator]
            else:
                pool = (list(range(1, 10)) if variant in {"EMA2", "EMA3"}
                        or config.smfm_pool == "all"
                        else _operator_pool(elites.get(parent.chromosome.key()), rng))


            if forced:
                operator = pool[0]
            else:


                explore_prob = config.smfm_explore
                if config.smfm_adapt_explore > 0.0:
                    window = max(1, config.smfm_adapt_window)
                    stagnation = generation - last_improve
                    scaled = min(1.0, stagnation / window) * config.smfm_adapt_explore
                    explore_prob = max(explore_prob, scaled)
                uniform = variant == "EMA2" or (explore_prob > 0.0
                                                and rng.random() < explore_prob)
                operator = (rng.choice(pool) if uniform else
                            rng.choices(pool,
                                        weights=memory.weights(pool, config.smfm_smoothing,
                                                               config.smfm_blend,
                                                               config.smfm_floor,
                                                               config.smfm_weight_cap),
                                        k=1)[0])
            try:
                chromosome = neighbor(instance, parent.chromosome, parent.schedule, operator, rng,
                                      directed=config.directed_neighbors)
            except Infeasible:
                infeasible_moves += 1
                if not targeted:
                    memory.record(operator, False)
                continue


            if config.skip_unchanged and chromosome.key() == parent.chromosome.key():
                if not targeted:
                    memory.record(operator, False)
                continue
            child = assess(chromosome)


            reference_set = population if config.success_reference == "population" else archive
            if config.success_mode == "dominates_archive":


                success = (dominates(child.objectives, parent.objectives) or
                           any(dominates(child.objectives, other.objectives)
                               for other in reference_set))
            elif config.strict_success:


                success = (dominates(child.objectives, parent.objectives) or
                           not any(dominates(other.objectives, child.objectives)
                                   for other in population))
            elif config.success_mode == "strict_novel":


                duplicate = any(all(abs(a - b) <= 1e-10
                                    for a, b in zip(child.objectives, other.objectives))
                                for other in reference_set)
                success = (dominates(child.objectives, parent.objectives) or
                           (not duplicate and
                            not any(dominates(other.objectives, child.objectives)
                                    for other in reference_set)))
            else:
                success = (dominates(child.objectives, parent.objectives) or
                           (child.chromosome.key() != parent.chromosome.key() and
                            not any(dominates(other.objectives, child.objectives)
                                    for other in reference_set)))
            if not targeted:
                memory.record(operator, success)
            local_children.append(child)
            if variant != "EMA4":
                child_mode = ("volume" if config.hocs_mode in ("hv", "volume")
                              else "crowding")
                archive = _archive(archive + [child], config.ps, child_mode,
                                   config.hocs_slack, config.hocs_keep_extremes)
        if local_children:
            population = [x for x in select_reference(_unique(population + local_children), config.ps, rng)]
        if variant == "EMA4":
            archive = non_dominated(population)
        best = [min(x.objectives[axis] for x in archive) for axis in range(3)]
        current = (best[0], best[1], best[2])
        if best_seen is None or any(b < a - 1e-10 for a, b in zip(best_seen, current)):
            best_seen = current
            last_improve = generation
        history.append({"generation": generation, "nfes": nfes, "front_size": len(archive),
                        "best_makespan": best[0], "best_tec": best[1], "best_mad_mw": best[2],

                        "population": len(population), "candidates": len(search_candidates),
                        "local_children": len(local_children), "infeasible_moves": infeasible_moves})
    return Result(instance.name, config, nfes, generation, archive, history,
                  tuple(memory.calls), tuple(memory.successes), trace_fronts,
                  population_front=non_dominated(population))
