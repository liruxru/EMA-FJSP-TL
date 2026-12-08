from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Alternative:
    machine: int
    tool: int
    duration: float


@dataclass(frozen=True)
class Instance:
    name: str
    counts: tuple[int, ...]
    machines: int
    tools: int
    alternatives: tuple[tuple[Alternative, ...], ...]
    travel: tuple[tuple[float, ...], ...]
    loading: tuple[tuple[float, ...], ...]
    unloading: tuple[tuple[float, ...], ...]
    life: tuple[float, ...]
    processing_power: tuple[float, ...]
    idle_power: tuple[float, ...]
    setup_power: tuple[float, ...]
    transport_power: float
    source: str = "synthetic"
    processing_power_by_op_machine: tuple[tuple[float, ...], ...] | None = None

    @property
    def jobs(self) -> int:
        return len(self.counts)

    @property
    def operations(self) -> int:
        return sum(self.counts)

    def op_id(self, job: int, step: int) -> int:
        return sum(self.counts[:job]) + step

    def job_step(self, op_id: int) -> tuple[int, int]:
        start = 0
        for j, count in enumerate(self.counts):
            if op_id < start + count:
                return j, op_id - start
            start += count
        raise IndexError(op_id)

    def duration(self, op_id: int, machine: int, tool: int) -> float | None:
        for alt in self.alternatives[op_id]:
            if alt.machine == machine and alt.tool == tool:
                return alt.duration
        return None

    def processing_rate(self, op_id: int, machine: int) -> float:
        if self.processing_power_by_op_machine is not None:
            return self.processing_power_by_op_machine[op_id][machine]
        return self.processing_power[machine]

    def validate(self) -> None:
        if not self.counts or any(x < 1 for x in self.counts):
            raise ValueError("Every job needs at least one operation")
        if self.machines < 1 or self.tools < 1 or len(self.alternatives) != self.operations:
            raise ValueError("Invalid resource or operation count")
        if len(self.travel) != self.machines + 1 or any(len(r) != self.machines + 1 for r in self.travel):
            raise ValueError("Travel matrix must include warehouse node 0")
        for label, matrix in (("loading", self.loading), ("unloading", self.unloading)):
            if len(matrix) != self.machines or any(len(r) != self.tools for r in matrix):
                raise ValueError(f"Invalid {label} matrix")
        if len(self.life) != self.tools:
            raise ValueError("Invalid tool-life vector")
        for power in (self.processing_power, self.idle_power, self.setup_power):
            if len(power) != self.machines or any(x < 0 for x in power):
                raise ValueError("Invalid machine power vector")
        if self.processing_power_by_op_machine is not None:
            matrix = self.processing_power_by_op_machine
            if len(matrix) != self.operations or any(len(row) != self.machines or any(x < 0 for x in row)
                                                    for row in matrix):
                raise ValueError("Invalid operation-machine processing power matrix")
        if self.transport_power < 0 or any(x <= 0 for x in self.life):
            raise ValueError("Invalid power or remaining life")
        for op, alternatives in enumerate(self.alternatives):
            if not alternatives:
                raise ValueError(f"Operation {op} has no machine-tool alternative")
            for a in alternatives:
                if not (0 <= a.machine < self.machines and 0 <= a.tool < self.tools and a.duration > 0):
                    raise ValueError(f"Invalid alternative on operation {op}")
            if not any(a.duration <= self.life[a.tool] for a in alternatives):
                raise ValueError(f"Operation {op} cannot fit any tool's life")

    def to_dict(self) -> dict:
        return {
            "name": self.name, "source": self.source, "counts": list(self.counts),
            "machines": self.machines, "tools": self.tools,
            "alternatives": [[a.__dict__ for a in row] for row in self.alternatives],
            "travel": self.travel, "loading": self.loading, "unloading": self.unloading,
            "life": self.life, "processing_power": self.processing_power,
            "idle_power": self.idle_power, "setup_power": self.setup_power,
            "transport_power": self.transport_power,
            "processing_power_by_op_machine": self.processing_power_by_op_machine,
        }


def load_instance(path: str | Path) -> Instance:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    obj = Instance(
        name=raw["name"], counts=tuple(raw["counts"]), machines=raw["machines"], tools=raw["tools"],
        alternatives=tuple(tuple(Alternative(**a) for a in row) for row in raw["alternatives"]),
        travel=tuple(tuple(r) for r in raw["travel"]),
        loading=tuple(tuple(r) for r in raw["loading"]),
        unloading=tuple(tuple(r) for r in raw["unloading"]),
        life=tuple(raw["life"]), processing_power=tuple(raw["processing_power"]),
        idle_power=tuple(raw["idle_power"]), setup_power=tuple(raw["setup_power"]),
        transport_power=raw["transport_power"], source=raw.get("source", "unknown"),
        processing_power_by_op_machine=(tuple(tuple(row) for row in raw["processing_power_by_op_machine"])
                                        if raw.get("processing_power_by_op_machine") is not None else None),
    )
    obj.validate()
    return obj


def save_instance(obj: Instance, path: str | Path) -> None:
    obj.validate()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(obj.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def generate_cases(folder: str | Path, count: int = 10, seed: int = 1124) -> list[Path]:
    rng = random.Random(seed)
    folder = Path(folder)
    paths: list[Path] = []
    for case in range(count):
        jobs = 3 + case // 3
        machines = 3 + (case // 4)
        tools = 4 + (case // 3)
        counts = tuple(rng.randint(2, 3 + (case >= 6)) for _ in range(jobs))
        points = [(0.0, 0.0)] + [(rng.uniform(1, 10), rng.uniform(1, 10)) for _ in range(machines)]
        travel = tuple(tuple(round(math.dist(p, q) * 0.45, 2) for q in points) for p in points)
        loading = tuple(tuple(round(rng.uniform(0.35, 1.2), 2) for _ in range(tools)) for _ in range(machines))
        unloading = tuple(tuple(round(rng.uniform(0.25, 0.95), 2) for _ in range(tools)) for _ in range(machines))
        alternatives: list[tuple[Alternative, ...]] = []
        reserve_total = 0.0
        for _ in range(sum(counts)):
            eligible_machines = rng.sample(range(machines), k=rng.randint(2, machines))
            row: list[Alternative] = []
            for machine in eligible_machines:
                tool_choices = [0] + rng.sample(range(1, tools), k=rng.randint(1, min(2, tools - 1)))
                base = rng.uniform(3.5, 12.5)
                for tool in sorted(set(tool_choices)):
                    duration = round(base * (1 + 0.07 * machine + 0.04 * tool) * rng.uniform(0.88, 1.12), 2)
                    row.append(Alternative(machine, tool, duration))
            reserve_total += max(a.duration for a in row if a.tool == 0)
            alternatives.append(tuple(row))


        life = (round(reserve_total + 1, 2),) + tuple(round(rng.uniform(11, 32), 2) for _ in range(tools - 1))
        obj = Instance(
            name=f"SYN{case + 1:02d}", counts=counts, machines=machines, tools=tools,
            alternatives=tuple(alternatives), travel=travel, loading=loading, unloading=unloading,
            life=life,
            processing_power=tuple(round(rng.uniform(3.2, 5.8), 2) for _ in range(machines)),
            idle_power=tuple(round(rng.uniform(0.4, 1.0), 2) for _ in range(machines)),
            setup_power=tuple(round(rng.uniform(1.0, 2.1), 2) for _ in range(machines)),
            transport_power=round(rng.uniform(0.45, 0.9), 2),
            source=f"synthetic_seed_{seed}; no workshop measurements",
        )
        path = folder / f"{obj.name}.json"
        save_instance(obj, path)
        paths.append(path)
    return paths
