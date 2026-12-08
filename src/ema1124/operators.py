from __future__ import annotations

import random

from .instance import Instance
from .schedule import Chromosome, Schedule, Infeasible, check_chromosome


def random_os(instance: Instance, rng: random.Random) -> tuple[int, ...]:
    sequence = [j for j, count in enumerate(instance.counts) for _ in range(count)]
    rng.shuffle(sequence)
    return tuple(sequence)


def repair_pairs(instance: Instance, os: tuple[int, ...], ms: list[int], ts: list[int], rng: random.Random) -> Chromosome:
    used = [0.0] * instance.tools
    seen = [0] * instance.jobs
    for job in os:
        op = instance.op_id(job, seen[job])
        seen[job] += 1
        valid = instance.duration(op, ms[op], ts[op]) if 0 <= ms[op] < instance.machines and 0 <= ts[op] < instance.tools else None
        if valid is not None and used[ts[op]] + valid <= instance.life[ts[op]] + 1e-9:
            used[ts[op]] += valid
            continue
        alternatives = [a for a in instance.alternatives[op] if used[a.tool] + a.duration <= instance.life[a.tool] + 1e-9]
        if not alternatives:
            raise Infeasible("No lifetime-feasible repair for an operation")

        alternatives.sort(key=lambda a: (int(a.machine != ms[op]) + int(a.tool != ts[op]), a.duration, rng.random()))
        chosen = alternatives[0]
        ms[op], ts[op] = chosen.machine, chosen.tool
        used[chosen.tool] += chosen.duration
    result = Chromosome(os, tuple(ms), tuple(ts))
    check_chromosome(instance, result)
    return result


def initialize(instance: Instance, rng: random.Random, machine_rule: int | None = None,
               tool_rule: int | None = None) -> Chromosome:
    if machine_rule is None:
        machine_rule = rng.randrange(4)
    if tool_rule is None:
        tool_rule = rng.randrange(3)
    os = random_os(instance, rng)
    ms, ts = [-1] * instance.operations, [-1] * instance.operations
    used = [0.0] * instance.tools
    machine_ready = [0.0] * instance.machines
    machine_workload = [0.0] * instance.machines
    tool_ready = [0.0] * instance.tools
    tool_location = [-1] * instance.tools
    job_ready = [0.0] * instance.jobs
    seen = [0] * instance.jobs
    for job in os:
        op = instance.op_id(job, seen[job])
        seen[job] += 1
        feasible = [a for a in instance.alternatives[op] if used[a.tool] + a.duration <= instance.life[a.tool] + 1e-9]
        if not feasible:
            raise Infeasible("Initialization ran out of tool life")
        machines = sorted({a.machine for a in feasible})
        if machine_rule == 0:
            machine = rng.choice(machines)
        elif machine_rule == 1:
            machine = min(machines, key=lambda m: min(a.duration for a in feasible if a.machine == m))
        elif machine_rule == 2:
            machine = min(machines, key=lambda m: machine_workload[m])
        else:
            machine = min(machines, key=lambda m: min(max(job_ready[job],
                                                       machine_ready[m] + instance.loading[m][a.tool],
                                                       tool_ready[a.tool] + instance.travel[tool_location[a.tool] + 1][m + 1]
                                                       + instance.loading[m][a.tool]) + a.duration
                                                       for a in feasible if a.machine == m))
        choices = [a for a in feasible if a.machine == machine]
        if tool_rule == 0:
            chosen = rng.choice(choices)
        elif tool_rule == 1:
            chosen = min(choices, key=lambda a: a.duration)
        else:
            chosen = min(choices, key=lambda a: max(job_ready[job],
                                                    machine_ready[machine] + instance.loading[machine][a.tool],
                                                    tool_ready[a.tool] + instance.travel[tool_location[a.tool] + 1][machine + 1]
                                                    + instance.loading[machine][a.tool]) + a.duration)
        ms[op], ts[op] = chosen.machine, chosen.tool
        travel = instance.travel[tool_location[chosen.tool] + 1][machine + 1]
        finish = max(job_ready[job], machine_ready[machine] + instance.loading[machine][chosen.tool],
                     tool_ready[chosen.tool] + travel + instance.loading[machine][chosen.tool]) + chosen.duration
        machine_ready[machine] = finish + instance.unloading[machine][chosen.tool]
        machine_workload[machine] += (chosen.duration + instance.loading[machine][chosen.tool]
                                      + instance.unloading[machine][chosen.tool])
        tool_ready[chosen.tool] = finish + instance.unloading[machine][chosen.tool]
        tool_location[chosen.tool] = machine
        job_ready[job] = finish
        used[chosen.tool] += chosen.duration
    return Chromosome(os, tuple(ms), tuple(ts))


def _mpx_os(a: tuple[int, ...], b: tuple[int, ...], rng: random.Random) -> tuple[int, ...]:
    jobs = sorted(set(a))
    rng.shuffle(jobs)
    cuts = sorted(rng.sample(range(1, len(jobs)), min(2, len(jobs) - 1))) if len(jobs) > 1 else []
    groups: list[list[int]] = []
    previous = 0
    for cut in cuts + [len(jobs)]:
        groups.append(jobs[previous:cut])
        previous = cut
    from_a = {job for i, group in enumerate(groups) if i % 2 == 0 for job in group}
    result: list[int | None] = [None] * len(a)
    for i, job in enumerate(a):
        if job in from_a:
            result[i] = job
    missing = iter(job for job in b if job not in from_a)
    return tuple(job if job is not None else next(missing) for job in result)


def crossover(instance: Instance, first: Chromosome, second: Chromosome, rng: random.Random) -> Chromosome:
    os = _mpx_os(first.os, second.os, rng)
    n = instance.operations
    cuts = sorted(rng.sample(range(1, n), min(3, n - 1))) if n > 1 else []
    ms, ts = [], []
    source = 0
    next_cut = iter(cuts + [n])
    boundary = next(next_cut)
    for i in range(n):
        if i >= boundary:
            source = 1 - source
            boundary = next(next_cut)
        parent = first if source == 0 else second
        ms.append(parent.ms[i])
        ts.append(parent.ts[i])
    return repair_pairs(instance, os, ms, ts, rng)


def mutate(instance: Instance, chromosome: Chromosome, rng: random.Random) -> Chromosome:
    os, ms, ts = list(chromosome.os), list(chromosome.ms), list(chromosome.ts)
    if len(os) > 2:
        left, right = sorted(rng.sample(range(len(os)), 2))
        os[left:right + 1] = reversed(os[left:right + 1])
    op = rng.randrange(instance.operations)
    alt = rng.choice(instance.alternatives[op])
    ms[op], ts[op] = alt.machine, alt.tool
    return repair_pairs(instance, tuple(os), ms, ts, rng)


def _move_job_occurrence(os: list[int], instance: Instance, op: int, target: int) -> list[int]:
    job, step = instance.job_step(op)
    positions = [i for i, value in enumerate(os) if value == job]
    source = positions[step]
    value = os.pop(source)
    os.insert(min(target, len(os)), value)
    return os


def _resource_state(instance: Instance, schedule: Schedule):
    records = {r.op: r for r in schedule.records}
    machine_end = [0.0] * instance.machines
    tool_end = [0.0] * instance.tools
    tool_node = [0] * instance.tools
    for record in schedule.records:
        machine_end[record.machine] = max(
            machine_end[record.machine],
            record.end + instance.unloading[record.machine][record.tool])
        ready = record.end + instance.unloading[record.machine][record.tool]
        if ready > tool_end[record.tool]:
            tool_end[record.tool] = ready
            tool_node[record.tool] = record.machine + 1
    return records, machine_end, tool_end, tool_node


def _estimated_finish(instance: Instance, state, op: int, alternative) -> float:
    records, machine_end, tool_end, tool_node = state
    job, step = instance.job_step(op)
    job_ready = 0.0
    if step:
        previous = records.get(instance.op_id(job, step - 1))
        if previous is not None:
            job_ready = previous.end
    loading = instance.loading[alternative.machine][alternative.tool]
    start = max(job_ready,
                machine_end[alternative.machine] + loading,
                tool_end[alternative.tool]
                + instance.travel[tool_node[alternative.tool]][alternative.machine + 1]
                + loading)
    return start + alternative.duration


def neighbor(instance: Instance, chromosome: Chromosome, schedule: Schedule, operator: int,
             rng: random.Random, *, directed: bool = False) -> Chromosome:
    os, ms, ts = list(chromosome.os), list(chromosome.ms), list(chromosome.ts)
    records = {r.op: r for r in schedule.records}
    critical = list(schedule.critical) or list(records)
    all_ops = list(records)
    chosen: int | None = None
    if operator == 1:
        chosen = rng.choice(critical)
        alternatives = [a for a in instance.alternatives[chosen] if a.machine != ms[chosen]]
        if alternatives:
            if directed:

                state = _resource_state(instance, schedule)
                a = min(alternatives, key=lambda x: (_estimated_finish(instance, state, chosen, x),
                                                     rng.random()))
            else:
                a = rng.choice(alternatives)
            ms[chosen], ts[chosen] = a.machine, a.tool
    elif operator == 2:
        chosen = rng.choice(critical)
        choices = [a for a in instance.alternatives[chosen] if a.machine == ms[chosen] and a.tool != ts[chosen]]
        if choices:
            ts[chosen] = rng.choice(choices).tool
    elif operator == 3:
        machine = max(range(instance.machines), key=lambda m: schedule.workloads[m])
        candidates = list(schedule.machine_orders[machine])
        if candidates:
            chosen = rng.choice(candidates)
            choices = [a for a in instance.alternatives[chosen] if a.machine != machine]
            if choices:
                a = rng.choice(choices)
                ms[chosen], ts[chosen] = a.machine, a.tool
    elif operator == 4:
        noncritical = [op for op in all_ops if op not in schedule.critical]
        if noncritical:
            chosen = rng.choice(noncritical)
            choices = [a for a in instance.alternatives[chosen] if (a.machine, a.tool) != (ms[chosen], ts[chosen])]
            if choices:
                a = rng.choice(choices)
                ms[chosen], ts[chosen] = a.machine, a.tool
    elif operator == 5:
        pairs = [(a, b) for row in schedule.machine_orders for a, b in zip(row, row[1:])]
        if pairs:
            a, b = rng.choice(pairs)
            ja, jb = instance.job_step(a)[0], instance.job_step(b)[0]
            if ja != jb:
                pa = [i for i, job in enumerate(os) if job == ja][instance.job_step(a)[1]]
                pb = [i for i, job in enumerate(os) if job == jb][instance.job_step(b)[1]]
                os[pa], os[pb] = os[pb], os[pa]
    elif operator == 6:
        blocks: list[list[int]] = []
        for row in schedule.machine_orders:
            block: list[int] = []
            for op in row:
                if op in schedule.critical:
                    block.append(op)
                else:
                    if len(block) >= 2:
                        blocks.append(block)
                    block = []
            if len(block) >= 2:
                blocks.append(block)
        candidates = [block for block in blocks if len(block) >= 2]
        if candidates:
            block = rng.choice(candidates)
            chosen = rng.choice(block)
            other = rng.choice([op for op in block if op != chosen])
            target = [i for i, job in enumerate(os) if job == instance.job_step(other)[0]][instance.job_step(other)[1]]
            os = _move_job_occurrence(os, instance, chosen, target)
    elif operator == 7:
        job_energy = [0.0] * instance.jobs
        for r in schedule.records:
            job_energy[r.job] += (r.end - r.start) * instance.processing_rate(r.op, r.machine)
        job = max(range(instance.jobs), key=lambda j: job_energy[j])
        chosen = rng.choice([op for op in all_ops if instance.job_step(op)[0] == job])
        options = instance.alternatives[chosen]
        a = min(options, key=lambda x: x.duration * instance.processing_rate(chosen, x.machine)
                + (instance.loading[x.machine][x.tool] + instance.unloading[x.machine][x.tool]) * instance.setup_power[x.machine]
                + instance.travel[records[chosen].machine + 1][x.machine + 1] * instance.transport_power)
        ms[chosen], ts[chosen] = a.machine, a.tool
    elif operator == 8:
        chosen = rng.choice(all_ops)
        choices = [a for a in instance.alternatives[chosen]
                   if a.machine == ms[chosen] and a.tool != ts[chosen]]
        if choices:
            current = records[chosen]
            def insertion_cost(a):


                row = schedule.tool_orders[a.tool]
                candidates = []
                for position in range(len(row) + 1):
                    prev = records[row[position - 1]] if position else None
                    nxt = records[row[position]] if position < len(row) else None
                    origin = prev.machine + 1 if prev else 0
                    added = instance.travel[origin][a.machine + 1]
                    if nxt:
                        added += instance.travel[a.machine + 1][nxt.machine + 1]
                        added -= instance.travel[origin][nxt.machine + 1]
                    readiness = (prev.unload_end if prev else 0.0) + instance.travel[origin][a.machine + 1]
                    delay = max(0.0, readiness + instance.loading[a.machine][a.tool] - current.start)
                    candidates.append(added * instance.transport_power + delay * instance.idle_power[a.machine])
                return (min(candidates)
                        + (instance.loading[a.machine][a.tool] + instance.unloading[a.machine][a.tool])
                        * instance.setup_power[a.machine])
            a = min(choices, key=insertion_cost)
            ts[chosen] = a.tool
    elif operator == 9:
        machine = max(range(instance.machines), key=lambda m: schedule.workloads[m])
        candidates = list(schedule.machine_orders[machine])

        def evaluate_move(op):
            old_duration = instance.duration(op, ms[op], ts[op]) or 0.0
            options = [a for a in instance.alternatives[op] if a.machine != machine]
            if not options:
                return None

            def predicted(a):
                workload = list(schedule.workloads)
                workload[machine] -= old_duration
                workload[a.machine] += a.duration
                mean = sum(workload) / instance.machines
                return max(abs(value - mean) for value in workload)

            best = min(options, key=predicted)
            return predicted(best), best

        if directed and candidates:

            scored = []
            for op in candidates:
                move = evaluate_move(op)
                if move is not None:
                    scored.append((move[0], rng.random(), move[1], op))
            if scored:
                _, _, alternative, chosen = min(scored, key=lambda item: (item[0], item[1]))
                ms[chosen], ts[chosen] = alternative.machine, alternative.tool
        elif candidates:
            chosen = rng.choice(candidates)
            move = evaluate_move(chosen)
            if move is not None:
                ms[chosen], ts[chosen] = move[1].machine, move[1].tool
    else:
        raise ValueError(f"Unknown neighborhood N{operator}")
    return repair_pairs(instance, tuple(os), ms, ts, rng)
