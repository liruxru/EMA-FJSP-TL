from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush

from . import _kernel
from .instance import Instance


@dataclass(frozen=True)
class Chromosome:
    os: tuple[int, ...]
    ms: tuple[int, ...]
    ts: tuple[int, ...]

    def key(self) -> tuple:
        return self.os, self.ms, self.ts


@dataclass(frozen=True)
class Record:
    op: int
    job: int
    step: int
    machine: int
    tool: int
    start: float
    end: float
    load_start: float
    load_end: float
    unload_start: float
    unload_end: float
    travel_start: float
    travel_end: float
    travel_from: int


@dataclass(frozen=True)
class Schedule:
    chromosome: Chromosome
    records: tuple[Record, ...]
    machine_orders: tuple[tuple[int, ...], ...]
    tool_orders: tuple[tuple[int, ...], ...]
    objectives: tuple[float, float, float]
    energy: dict[str, float]
    workloads: tuple[float, ...]
    tool_use: tuple[float, ...]
    critical: frozenset[int]

    def to_dict(self) -> dict:
        return {
            "objectives": {"makespan": self.objectives[0], "tec": self.objectives[1], "mad_mw": self.objectives[2]},
            "energy": self.energy, "workloads": self.workloads, "tool_use": self.tool_use,
            "critical_operations": sorted(self.critical),
            "operations": [r.__dict__ for r in self.records],
            "chromosome": {"os": self.chromosome.os, "ms": self.chromosome.ms, "ts": self.chromosome.ts},
        }


class Infeasible(ValueError):
    pass


@dataclass
class _Timing:
    starts: dict[int, float]
    best_pred: dict[int, int | None]


def check_chromosome(instance: Instance, chromosome: Chromosome) -> tuple[list[int], list[float]]:
    if len(chromosome.os) != instance.operations or len(chromosome.ms) != instance.operations or len(chromosome.ts) != instance.operations:
        raise Infeasible("Wrong chromosome length")
    if tuple(chromosome.os.count(j) for j in range(instance.jobs)) != instance.counts:
        raise Infeasible("OS does not contain exactly the required job occurrences")
    used = [0.0] * instance.tools
    operation_ids: list[int] = []
    seen = [0] * instance.jobs
    for job in chromosome.os:
        op = instance.op_id(job, seen[job])
        seen[job] += 1
        machine, tool = chromosome.ms[op], chromosome.ts[op]
        duration = instance.duration(op, machine, tool)
        if duration is None:
            raise Infeasible(f"Operation {op} has incompatible machine/tool pair {machine}/{tool}")
        used[tool] += duration
        operation_ids.append(op)
    for tool, amount in enumerate(used):
        if amount > instance.life[tool] + 1e-8:
            raise Infeasible(f"Tool {tool} life exceeded: {amount:.3f} > {instance.life[tool]:.3f}")
    return operation_ids, used


def _timing(instance: Instance, machine_orders: list[list[int]], tool_orders: list[list[int]],
            assigned: dict[int, tuple[int, int, float]]) -> _Timing | None:
    nodes = set(assigned)
    incoming: dict[int, int] = {op: 0 for op in nodes}
    successors: dict[int, list[tuple[int, float]]] = {op: [] for op in nodes}
    bases: dict[int, float] = {op: 0.0 for op in nodes}
    best_pred: dict[int, int | None] = {op: None for op in nodes}

    def edge(before: int, after: int, lag: float) -> None:
        successors[before].append((after, lag))
        incoming[after] += 1

    for op in nodes:
        job, step = instance.job_step(op)
        if step:
            prev = instance.op_id(job, step - 1)
            if prev in nodes:
                edge(prev, op, assigned[prev][2])
    tool_prev = {op: (order[i - 1] if i else None)
                 for order in tool_orders for i, op in enumerate(order)}
    machine_prev: dict[int, int | None] = {}
    for machine, order in enumerate(machine_orders):
        for position, op in enumerate(order):
            tool = assigned[op][1]
            prev = order[position - 1] if position else None
            machine_prev[op] = prev
            if prev is None:
                bases[op] = max(bases[op], instance.loading[machine][tool])
            else:
                prev_tool = assigned[prev][1]
                continuous = prev_tool == tool and tool_prev[op] == prev
                setup = 0.0 if continuous else instance.unloading[machine][prev_tool] + instance.loading[machine][tool]
                edge(prev, op, assigned[prev][2] + setup)
    for tool, order in enumerate(tool_orders):
        for position, op in enumerate(order):
            machine = assigned[op][0]
            if position == 0:
                bases[op] = max(bases[op], instance.travel[0][machine + 1] + instance.loading[machine][tool])
                continue
            prev = order[position - 1]
            previous_machine = assigned[prev][0]


            continuous = previous_machine == machine and machine_prev.get(op) == prev
            lag = assigned[prev][2] if continuous else (
                assigned[prev][2] + instance.unloading[previous_machine][tool]
                + instance.travel[previous_machine + 1][machine + 1]
                + instance.loading[machine][tool]
            )
            edge(prev, op, lag)

    ready: list[int] = []
    for op in nodes:
        if incoming[op] == 0:
            heappush(ready, op)
    starts = bases.copy()
    visited = 0
    while ready:
        op = heappop(ready)
        visited += 1
        for nxt, lag in successors[op]:
            candidate = starts[op] + lag
            if candidate > starts[nxt] + 1e-10:
                starts[nxt] = candidate
                best_pred[nxt] = op
            incoming[nxt] -= 1
            if incoming[nxt] == 0:
                heappush(ready, nxt)
    if visited != len(nodes):
        return None
    return _Timing(starts, best_pred)


def _timing_precomputed(instance: Instance, machine_orders: list[list[int]],
                        tool_orders: list[list[int]], active_ops: list[int],
                        job_edges: list[tuple[int, int, float]],
                        machines: tuple[int, ...], tools: tuple[int, ...],
                        durations: tuple[float, ...]) -> _Timing | None:
    count = len(machines)
    incoming = [0] * count
    successors: list[list[tuple[int, float]]] = [[] for _ in range(count)]
    starts = [0.0] * count
    best_pred: list[int | None] = [None] * count
    machine_prev = [-1] * count
    tool_prev = [-1] * count
    loading = instance.loading
    unloading = instance.unloading
    travel = instance.travel

    for before, after, lag in job_edges:
        successors[before].append((after, lag))
        incoming[after] += 1
    for order in tool_orders:
        previous = -1
        for op in order:
            tool_prev[op] = previous
            previous = op
    for machine, order in enumerate(machine_orders):
        previous = -1
        for op in order:
            tool = tools[op]
            machine_prev[op] = previous
            if previous == -1:
                starts[op] = max(starts[op], loading[machine][tool])
            else:
                previous_tool = tools[previous]
                continuous = previous_tool == tool and tool_prev[op] == previous
                setup = (0.0 if continuous else
                         unloading[machine][previous_tool] + loading[machine][tool])
                successors[previous].append((op, durations[previous] + setup))
                incoming[op] += 1
            previous = op
    for tool, order in enumerate(tool_orders):
        previous = -1
        for op in order:
            machine = machines[op]
            if previous == -1:
                starts[op] = max(starts[op], travel[0][machine + 1] + loading[machine][tool])
            else:
                previous_machine = machines[previous]
                continuous = previous_machine == machine and machine_prev[op] == previous
                lag = (durations[previous] if continuous else
                       durations[previous] + unloading[previous_machine][tool]
                       + travel[previous_machine + 1][machine + 1]
                       + loading[machine][tool])
                successors[previous].append((op, lag))
                incoming[op] += 1
            previous = op

    ready: list[int] = []
    for op in active_ops:
        if incoming[op] == 0:
            heappush(ready, op)
    visited = 0
    while ready:
        op = heappop(ready)
        visited += 1
        for nxt, lag in successors[op]:
            candidate = starts[op] + lag
            if candidate > starts[nxt] + 1e-10:
                starts[nxt] = candidate
                best_pred[nxt] = op
            incoming[nxt] -= 1
            if incoming[nxt] == 0:
                heappush(ready, nxt)
    if visited != len(active_ops):
        return None


    return _Timing(starts, best_pred)


def _safe_to_prune_by_previous_starts(instance: Instance) -> bool:
    travel = instance.travel
    for tool in range(instance.tools):
        for middle in range(1, instance.machines + 1):
            handling = (instance.loading[middle - 1][tool]
                        + instance.unloading[middle - 1][tool])
            for before in range(instance.machines + 1):
                for after in range(instance.machines + 1):
                    if (travel[before][middle] + handling + travel[middle][after]
                            < travel[before][after] - 1e-10):
                        return False
    return True


def evaluate(instance: Instance, chromosome: Chromosome, *, prune: bool = True) -> Schedule:
    operation_ids, tool_use = check_chromosome(instance, chromosome)
    machine_orders: list[list[int]] = [[] for _ in range(instance.machines)]
    tool_orders: list[list[int]] = [[] for _ in range(instance.tools)]
    assigned: dict[int, tuple[int, int, float]] = {}
    timing: _Timing | None = None
    durations = tuple(instance.duration(op, chromosome.ms[op], chromosome.ts[op])
                      for op in range(instance.operations))
    assert all(duration is not None for duration in durations)


    kernel = _kernel.for_instance(instance)
    if kernel is not None:
        kernel.prepare(durations, chromosome.ms, chromosome.ts)
    job_previous: list[int | None] = [None] * instance.operations
    offset = 0
    for count in instance.counts:
        for step in range(1, count):
            job_previous[offset + step] = offset + step - 1
        offset += count
    active_ops: list[int] = []
    active_set: set[int] = set()
    job_edges: list[tuple[int, int, float]] = []
    use_pruning = prune and _safe_to_prune_by_previous_starts(instance)
    for op in operation_ids:
        machine, tool = chromosome.ms[op], chromosome.ts[op]
        duration = durations[op]
        assert duration is not None
        assigned[op] = (machine, tool, duration)
        previous = job_previous[op]
        if previous is not None and previous in active_set:
            previous_duration = durations[previous]
            assert previous_duration is not None
            job_edges.append((previous, op, previous_duration))
        active_ops.append(op)
        active_set.add(op)
        best: tuple[tuple[float, float, float], int, int, _Timing | None] | None = None
        previous_timing = timing
        job_earliest = (previous_timing.starts[previous] + durations[previous]
                        if previous is not None and previous_timing is not None else 0.0)
        if kernel is not None:
            kernel.set_orders(machine_orders, tool_orders, active_ops)
        for mi in range(len(machine_orders[machine]) + 1):
            machine_previous = machine_orders[machine][mi - 1] if mi else None


            if use_pruning and best is not None:
                machine_bound = job_earliest
                if machine_previous is None:
                    machine_bound = max(machine_bound, instance.loading[machine][tool])
                elif previous_timing is not None:


                    machine_bound = max(machine_bound,
                                        previous_timing.starts[machine_previous]
                                        + durations[machine_previous])
                if machine_bound > best[0][0] + 1e-10:
                    continue
            for ti in range(len(tool_orders[tool]) + 1):
                tool_previous = tool_orders[tool][ti - 1] if ti else None
                if use_pruning and previous_timing is not None and best is not None:
                    lower_bound = job_earliest
                    if machine_previous is None:
                        lower_bound = max(lower_bound, instance.loading[machine][tool])
                    else:
                        previous_tool = chromosome.ts[machine_previous]
                        continuous = previous_tool == tool and tool_previous == machine_previous
                        lag = (durations[machine_previous] if continuous else
                               durations[machine_previous]
                               + instance.unloading[machine][previous_tool]
                               + instance.loading[machine][tool])
                        lower_bound = max(lower_bound,
                                          previous_timing.starts[machine_previous] + lag)
                    if tool_previous is None:
                        lower_bound = max(lower_bound,
                                          instance.travel[0][machine + 1]
                                          + instance.loading[machine][tool])
                    else:
                        previous_machine = chromosome.ms[tool_previous]
                        continuous = previous_machine == machine and machine_previous == tool_previous
                        lag = (durations[tool_previous] if continuous else
                               durations[tool_previous]
                               + instance.unloading[previous_machine][tool]
                               + instance.travel[previous_machine + 1][machine + 1]
                               + instance.loading[machine][tool])
                        lower_bound = max(lower_bound,
                                          previous_timing.starts[tool_previous] + lag)
                    if lower_bound > best[0][0] + 1e-10:
                        continue
                if kernel is not None:
                    score = kernel.score(op, machine, mi, tool, ti)
                    if score is None:
                        continue
                else:
                    m_orders = machine_orders.copy()
                    row = machine_orders[machine].copy()
                    row.insert(mi, op)
                    m_orders[machine] = row
                    t_orders = tool_orders.copy()
                    row = tool_orders[tool].copy()
                    row.insert(ti, op)
                    t_orders[tool] = row
                    candidate = _timing_precomputed(
                        instance, m_orders, t_orders, active_ops, job_edges,
                        chromosome.ms, chromosome.ts, durations)
                    if candidate is None:
                        continue
                    makespan = max(candidate.starts[o] + assigned[o][2] for o in assigned)
                    score = (candidate.starts[op], makespan, sum(candidate.starts))
                if best is None or score < best[0]:
                    best = (score, mi, ti, None)
        if best is None:
            raise Infeasible(f"Cannot insert operation {op} in a feasible resource order")
        mi, ti = best[1], best[2]
        m_orders = machine_orders.copy()
        row = machine_orders[machine].copy()
        row.insert(mi, op)
        m_orders[machine] = row
        t_orders = tool_orders.copy()
        row = tool_orders[tool].copy()
        row.insert(ti, op)
        t_orders[tool] = row
        timing = _timing_precomputed(instance, m_orders, t_orders, active_ops, job_edges,
                                     chromosome.ms, chromosome.ts, durations)
        if timing is None:
            raise Infeasible(f"Cannot insert operation {op} in a feasible resource order")
        machine_orders, tool_orders = m_orders, t_orders
    assert timing is not None
    return _finish_schedule(instance, chromosome, machine_orders, tool_orders,
                            assigned, timing, tool_use)


def evaluate_fixed_orders(instance: Instance, chromosome: Chromosome,
                          machine_orders: tuple[tuple[int, ...], ...],
                          tool_orders: tuple[tuple[int, ...], ...]) -> Schedule:
    _, tool_use = check_chromosome(instance, chromosome)
    if len(machine_orders) != instance.machines or len(tool_orders) != instance.tools:
        raise Infeasible("Wrong number of resource timelines")
    assigned = {op: (chromosome.ms[op], chromosome.ts[op],
                     instance.duration(op, chromosome.ms[op], chromosome.ts[op]))
                for op in range(instance.operations)}
    if (sorted(op for order in machine_orders for op in order) != list(range(instance.operations))
            or sorted(op for order in tool_orders for op in order) != list(range(instance.operations))):
        raise Infeasible("Every operation must occur exactly once on each resource timeline")
    for machine, order in enumerate(machine_orders):
        if any(assigned[op][0] != machine for op in order):
            raise Infeasible("Operation on wrong machine timeline")
    for tool, order in enumerate(tool_orders):
        if any(assigned[op][1] != tool for op in order):
            raise Infeasible("Operation on wrong tool timeline")
    m_orders = [list(order) for order in machine_orders]
    t_orders = [list(order) for order in tool_orders]
    timing = _timing(instance, m_orders, t_orders, assigned)
    if timing is None:
        raise Infeasible("Cyclic resource order")
    return _finish_schedule(instance, chromosome, m_orders, t_orders,
                            assigned, timing, tool_use)


def _finish_schedule(instance: Instance, chromosome: Chromosome,
                     machine_orders: list[list[int]], tool_orders: list[list[int]],
                     assigned: dict[int, tuple[int, int, float]], timing: _Timing,
                     tool_use: list[float]) -> Schedule:
    starts = timing.starts

    processing = sum(assigned[o][2] * instance.processing_rate(o, assigned[o][0]) for o in assigned)
    setup_time = [0.0] * instance.machines
    finish = [0.0] * instance.machines
    workloads = [0.0] * instance.machines
    tool_prev = {op: (order[i - 1] if i else None)
                 for order in tool_orders for i, op in enumerate(order)}
    tool_next = {op: (order[i + 1] if i + 1 < len(order) else None)
                 for order in tool_orders for i, op in enumerate(order)}
    for machine, order in enumerate(machine_orders):
        if not order:
            continue
        first, last = order[0], order[-1]
        setup_time[machine] = instance.loading[machine][assigned[first][1]] + instance.unloading[machine][assigned[last][1]]
        for prev, curr in zip(order, order[1:]):
            pt, ct = assigned[prev][1], assigned[curr][1]
            if pt != ct or tool_prev[curr] != prev:
                setup_time[machine] += instance.unloading[machine][pt] + instance.loading[machine][ct]
        workloads[machine] = setup_time[machine] + sum(assigned[o][2] for o in order)
        finish[machine] = starts[last] + assigned[last][2] + instance.unloading[machine][assigned[last][1]]
    makespan = max(finish)
    idle = [max(0.0, finish[m] - workloads[m]) for m in range(instance.machines)]
    setup_energy = sum(setup_time[m] * instance.setup_power[m] for m in range(instance.machines))
    idle_energy = sum(idle[m] * instance.idle_power[m] for m in range(instance.machines))
    transport_duration = 0.0
    for tool, order in enumerate(tool_orders):
        if order:
            transport_duration += instance.travel[0][assigned[order[0]][0] + 1]
        for prev, curr in zip(order, order[1:]):
            transport_duration += instance.travel[assigned[prev][0] + 1][assigned[curr][0] + 1]
    transport_energy = transport_duration * instance.transport_power
    energy = {"processing": processing, "setup": setup_energy, "idle": idle_energy, "transport": transport_energy}
    average_workload = sum(workloads) / instance.machines
    mad_mw = max(abs(x - average_workload) for x in workloads)

    machine_position = {op: i for order in machine_orders for i, op in enumerate(order)}
    tool_position = {op: i for order in tool_orders for i, op in enumerate(order)}
    records: list[Record] = []
    for op in sorted(assigned):
        machine, tool, duration = assigned[op]
        mpos, tpos = machine_position[op], tool_position[op]
        m_order, t_order = machine_orders[machine], tool_orders[tool]
        prev_m = m_order[mpos - 1] if mpos else None
        next_m = m_order[mpos + 1] if mpos + 1 < len(m_order) else None
        prev_t = t_order[tpos - 1] if tpos else None
        continuous = prev_m is not None and prev_t == prev_m and assigned[prev_m][1] == tool
        load_duration = 0.0 if continuous else instance.loading[machine][tool]
        unload_duration = 0.0 if next_m is not None and assigned[next_m][1] == tool and tool_next[op] == next_m else instance.unloading[machine][tool]
        load_start = starts[op] - load_duration
        previous_machine = assigned[prev_t][0] if prev_t is not None else -1
        travel_duration = 0.0 if continuous else instance.travel[previous_machine + 1][machine + 1]
        records.append(Record(
            op=op, job=instance.job_step(op)[0], step=instance.job_step(op)[1], machine=machine, tool=tool,
            start=starts[op], end=starts[op] + duration, load_start=load_start, load_end=starts[op],
            unload_start=starts[op] + duration, unload_end=starts[op] + duration + unload_duration,
            travel_start=load_start - travel_duration, travel_end=load_start, travel_from=previous_machine,
        ))
    critical: set[int] = set()
    current = max((order[-1] for order in machine_orders if order), key=lambda o: starts[o] + assigned[o][2] + instance.unloading[assigned[o][0]][assigned[o][1]])
    while current is not None and current not in critical:
        critical.add(current)
        current = timing.best_pred[current]
    result = Schedule(chromosome, tuple(records), tuple(tuple(x) for x in machine_orders),
                      tuple(tuple(x) for x in tool_orders),
                      (makespan, sum(energy.values()), mad_mw), energy, tuple(workloads), tuple(tool_use), frozenset(critical))
    validate_schedule(instance, result)
    return result


def validate_schedule(instance: Instance, schedule: Schedule) -> None:
    by_op = {r.op: r for r in schedule.records}
    if len(by_op) != instance.operations:
        raise Infeasible("Missing or duplicate operation")
    for j, count in enumerate(instance.counts):
        for step in range(1, count):
            prev, curr = by_op[instance.op_id(j, step - 1)], by_op[instance.op_id(j, step)]
            if curr.start + 1e-8 < prev.end:
                raise Infeasible("Job precedence violated")
    for machine, order in enumerate(schedule.machine_orders):
        for before, after in zip(order, order[1:]):
            a, b = by_op[before], by_op[after]
            continuous = a.tool == b.tool and schedule.tool_orders[a.tool].index(before) + 1 == schedule.tool_orders[a.tool].index(after) if before in schedule.tool_orders[a.tool] and after in schedule.tool_orders[a.tool] else False
            required = a.end if continuous else a.end + instance.unloading[machine][a.tool] + instance.loading[machine][b.tool]
            if b.start + 1e-8 < required:
                raise Infeasible("Machine setup overlap")
    for tool, order in enumerate(schedule.tool_orders):
        for before, after in zip(order, order[1:]):
            a, b = by_op[before], by_op[after]
            machine_order = schedule.machine_orders[b.machine]
            continuous = a.machine == b.machine and machine_order.index(before) + 1 == machine_order.index(after) if before in machine_order and after in machine_order else False
            required = a.end if continuous else a.end + instance.unloading[a.machine][tool] + instance.travel[a.machine + 1][b.machine + 1] + instance.loading[b.machine][tool]
            if b.start + 1e-8 < required:
                raise Infeasible("Tool transport/setup overlap")
    for tool, use in enumerate(schedule.tool_use):
        if use > instance.life[tool] + 1e-8:
            raise Infeasible("Tool life exceeded")
