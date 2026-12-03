"""Explicit, additive research rewards over the physical execution event.

Areas are physical area values from StepResult; before/after are total covered
area fractions. Milestone payments are episode state and must be saved/restored
by the caller. These coefficients describe a simulation objective, not measured
robot preferences or an established improvement in learned performance.
"""
from dataclasses import dataclass
from math import isfinite

from .physics import StepResult


def _nonnegative(value: float, label: str) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and nonnegative")


@dataclass(frozen=True)
class RewardConfig:
    time_weight: float = .02
    node_time_weight: float = .02
    first_clean_weight: float = 1.
    repeat_clean_weight: float = .5
    milestone_thresholds: tuple[float, ...] = (.25, .5, .75, .9)
    milestone_bonuses: tuple[float, ...] = (2., 4., 6., 8.)
    completion_bonus: float = 20.
    failure_penalty: float = 20.
    frontier_weight: float = 0.
    frontier_distance_cap: float = 10.

    def __post_init__(self):
        for field in ("time_weight", "node_time_weight", "first_clean_weight",
                      "repeat_clean_weight", "completion_bonus", "failure_penalty", "frontier_weight"):
            _nonnegative(getattr(self, field), field)
        if not isfinite(self.frontier_distance_cap) or self.frontier_distance_cap <= 0:
            raise ValueError("frontier_distance_cap must be finite and positive")
        thresholds = tuple(self.milestone_thresholds)
        bonuses = tuple(self.milestone_bonuses)
        if len(thresholds) != len(bonuses):
            raise ValueError("milestone thresholds and bonuses must have matching lengths")
        if (any(not isfinite(t) or not 0 < t < 1 for t in thresholds)
                or any(a >= b for a, b in zip(thresholds, thresholds[1:]))):
            raise ValueError("milestone thresholds must be finite, strictly increasing, unique and in (0, 1)")
        for bonus in bonuses:
            _nonnegative(bonus, "milestone bonus")
        object.__setattr__(self, "milestone_thresholds", thresholds)
        object.__setattr__(self, "milestone_bonuses", bonuses)


def calculate_reward(event: StepResult, before: float, after: float, success: bool,
                     truncated: bool, config: RewardConfig, paid_thresholds=frozenset(), *,
                     potential_before: float = 0., potential_after: float = 0.
                     ) -> tuple[float, dict[str, float], frozenset[float]]:
    """Return total, eight additive terms, and the cumulative milestone ledger.

    Node operations are removed from elapsed before applying travel_time, then
    charged once with node_time_weight. Success takes precedence if a completed
    final action also reaches the step cap. Only newly crossed unpaid milestones
    are awarded; the input ledger is never mutated. Frontier potentials already
    include the configured weight; their difference is added once for gamma=1.
    """
    paid = frozenset(paid_thresholds)
    crossed = {threshold for threshold in config.milestone_thresholds
               if before < threshold <= after and threshold not in paid}
    milestone = sum(bonus for threshold, bonus in zip(config.milestone_thresholds, config.milestone_bonuses)
                    if threshold in crossed)
    terms = {
        "travel_time": -config.time_weight * (event.elapsed - event.node_time),
        "first_clean": config.first_clean_weight * event.new_area,
        "repeat_clean": -config.repeat_clean_weight * event.repeated_area,
        "node_time": -config.node_time_weight * event.node_time,
        "milestone": float(milestone),
        "completion": config.completion_bonus if success else 0.,
        "failure": -config.failure_penalty if truncated and not success else 0.,
        "frontier_progress": potential_after - potential_before,
    }
    return float(sum(terms.values())), terms, paid | crossed
