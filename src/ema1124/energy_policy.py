from __future__ import annotations

from dataclasses import dataclass

from .instance import Instance
from .schedule import Schedule, validate_schedule


@dataclass(frozen=True)
class StandbyConfig:
    standby_power_fraction: float = 0.10
    transition_energy_idle_time: float = 6.0
    wakeup_duration: float = 1.0

    def validate(self) -> None:
        if not 0 <= self.standby_power_fraction < 1:
            raise ValueError("Standby-power fraction must be in [0, 1)")
        if self.transition_energy_idle_time < 0 or self.wakeup_duration < 0:
            raise ValueError("Transition energy and wakeup duration cannot be negative")


@dataclass(frozen=True)
class StandbyGap:
    machine: int
    start: float
    standby_end: float
    end: float
    idle_energy_without_policy: float
    standby_energy: float
    transition_energy: float
    savings: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass(frozen=True)
class StandbyResult:
    baseline_tec: float
    policy_tec: float
    energy: dict[str, float]
    gaps: tuple[StandbyGap, ...]
    config: StandbyConfig

    @property
    def savings(self) -> float:
        return self.baseline_tec - self.policy_tec

    @property
    def saving_percent(self) -> float:
        return 100 * self.savings / self.baseline_tec if self.baseline_tec else 0.0

    def to_dict(self) -> dict:
        return {"baseline_tec": self.baseline_tec, "policy_tec": self.policy_tec,
                "savings": self.savings, "saving_percent": self.saving_percent,
                "energy": self.energy, "standby_gaps": [gap.to_dict() for gap in self.gaps],
                "config": self.config.__dict__}


def apply_standby(instance: Instance, schedule: Schedule,
                  config: StandbyConfig = StandbyConfig()) -> StandbyResult:
    config.validate()
    validate_schedule(instance, schedule)
    records = {record.op: record for record in schedule.records}
    selected: list[StandbyGap] = []
    for machine, order in enumerate(schedule.machine_orders):
        for before, after in zip(order, order[1:]):
            start = records[before].unload_end
            end = records[after].load_start
            duration = end - start
            if duration <= config.wakeup_duration + 1e-9:
                continue
            idle_power = instance.idle_power[machine]
            standby_power = idle_power * config.standby_power_fraction
            without = idle_power * duration
            standby = standby_power * (duration - config.wakeup_duration)
            transition = idle_power * config.transition_energy_idle_time
            saving = without - standby - transition
            if saving > 1e-9:
                selected.append(StandbyGap(machine, start, end - config.wakeup_duration,
                                           end, without, standby, transition, saving))
    total_idle_avoided = sum(g.idle_energy_without_policy for g in selected)
    total_standby = sum(g.standby_energy for g in selected)
    total_transition = sum(g.transition_energy for g in selected)
    energy = {"processing": schedule.energy["processing"], "setup": schedule.energy["setup"],
              "idle": schedule.energy["idle"] - total_idle_avoided,
              "standby": total_standby, "transition": total_transition,
              "transport": schedule.energy["transport"]}
    if energy["idle"] < -1e-7:
        raise AssertionError("Selected gap energy exceeds the schedule idle-energy accounting")
    energy["idle"] = max(0.0, energy["idle"])
    policy_tec = sum(energy.values())
    if policy_tec > schedule.objectives[1] + 1e-7:
        raise AssertionError("Standby policy must never increase energy")
    return StandbyResult(schedule.objectives[1], policy_tec, energy, tuple(selected), config)
