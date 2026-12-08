from __future__ import annotations

from .algorithm import Config

PAPER_PRESET: dict = {
    "skip_unchanged": True,
    "hocs_target_prob": 0.5,
    "smfm_floor": 0.10,
    "smfm_weight_cap": 0.25,
    "smfm_adapt_explore": 0.50,
    "success_mode": "strict_novel",
}

BASELINE_PRESET: dict = {}

PRESETS: dict[str, dict] = {
    "paper": PAPER_PRESET,
    "baseline": BASELINE_PRESET,
}

DEFAULT_POPULATION = 100
DEFAULT_CROSSOVER = 0.9
DEFAULT_MUTATION = 0.1
DEFAULT_LP = 0.6
DEFAULT_NFES = 20_000


def build_config(max_nfes: int = DEFAULT_NFES, seed: int = 1124,
                 preset: str = "paper", ps: int = DEFAULT_POPULATION,
                 pc: float = DEFAULT_CROSSOVER, pm: float = DEFAULT_MUTATION,
                 lp: float = DEFAULT_LP) -> Config:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}")
    return Config(ps=ps, pc=pc, pm=pm, lp=lp, max_nfes=max_nfes, seed=seed,
                  **PRESETS[preset])
