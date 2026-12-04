"""Maintenance planner: which machines to service first, ranked by expected cost.

For every machine, the latest predictions give a probability that it fails
if left running. The planner turns that into money:

    expected cost of running = P(failure) x cost of an unplanned failure
    service now           if   expected cost of running > cost of a planned visit

and ranks the fleet by expected cost of running, so the first rows are where
a technician's next hour saves the most. The two costs are business inputs
(`Settings.cost_unplanned_failure`, `Settings.cost_planned_maintenance`),
overridable per request so the page can answer "what if a failure cost
twice as much?".

Where P(failure) comes from:

* **Milling** -- the failure classifier's probability, *calibrated*
  (ml/calibration.py). Raw scores are squeezed toward the middle: at the
  default 50:1 cost ratio the break-even is 2%, and raw scores of 2-5%
  belong to readings that failed 0.8% of the time. On the test split,
  acting on calibrated risk above break-even reproduces the tuned alert
  threshold's cost exactly (3,150); acting on raw risk costs 31% more.
  Averaged over the machine's last `MILLING_SMOOTHING_READINGS` readings,
  so one noisy reading neither tops nor drops a machine from the list.
* **Turbofan** -- P(true RUL <= horizon) from the hybrid's prediction and
  its fitted 80% range (`ml.rul_hybrid.failure_probability_within`). On
  the validation engines at a 30-cycle horizon it predicts 16.2% against
  16.7% observed; on test, 21.9% against 25.0% -- slightly optimistic near
  failure, in line with the models' known late bias.

The two probabilities do not mean quite the same thing -- "this machine is
in a failure state now" vs "this engine fails within N cycles" -- so the
page shows which one each row uses.
"""

from __future__ import annotations

from dataclasses import dataclass

from ml import rul_hybrid

#: Milling risk is averaged over this many most recent readings (~30 s).
MILLING_SMOOTHING_READINGS = 10
#: Below this share of the break-even risk there is nothing to watch.
MONITOR_FRACTION = 0.25


@dataclass(frozen=True)
class Costs:
    unplanned_failure: float
    planned_maintenance: float

    @property
    def break_even_probability(self) -> float:
        """Risk above which servicing now is cheaper than running on."""
        return min(self.planned_maintenance / self.unplanned_failure, 1.0)


def recommendation(probability: float | None, costs: Costs) -> str:
    """service_now | monitor | no_action | no_estimate."""
    if probability is None:
        return "no_estimate"
    if probability * costs.unplanned_failure > costs.planned_maintenance:
        return "service_now"
    if probability >= MONITOR_FRACTION * costs.break_even_probability:
        return "monitor"
    return "no_action"


def milling_failure_probability(raw_probabilities: list[float], calibration) -> float | None:
    """Mean calibrated failure probability over recent readings (newest last)."""
    recent = [p for p in raw_probabilities if p is not None][-MILLING_SMOOTHING_READINGS:]
    if not recent:
        return None
    calibrated = calibration.apply(recent) if calibration is not None else recent
    return float(sum(calibrated) / len(calibrated))


def turbofan_failure_probability(
    rul_cycles: float | None, explanation: dict | None, horizon_cycles: float
) -> float | None:
    """P(engine fails within `horizon_cycles`), or None without an estimate."""
    if rul_cycles is None:
        return None
    explanation = explanation or {}
    low, high = explanation.get("rul_low"), explanation.get("rul_high")
    if low is None or high is None:
        # No fitted range (hybrid config missing): a point estimate only.
        return 1.0 if rul_cycles <= horizon_cycles else 0.0
    coverage = explanation.get("interval_coverage") or rul_hybrid.INTERVAL_COVERAGE
    return float(
        rul_hybrid.failure_probability_within(horizon_cycles, rul_cycles, low, high, coverage)[0]
    )
