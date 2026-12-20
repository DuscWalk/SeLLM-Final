"""Score paired rewrite probes from recorded answers, without a model dependency."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class RewriteProbe:
    """One example, with separate A and B queries against each of two prefixes."""

    old_a: int  # value just before the final write, not necessarily the first value
    new_a: int
    true_b: int
    control_a: int
    control_b: int
    edited_a: int
    edited_b: int

    def __post_init__(self) -> None:
        if self.new_a == self.old_a:
            raise ValueError(
                "An unchanged key belongs in the recall baseline, not the rewrite set"
            )


def summarize(probes: Iterable[RewriteProbe]) -> dict[str, int | float | None]:
    """Aggregate a single condition and seed. Rates are fractions, not percentages."""
    n = control_a = control_b = rewritten = stale = kept = joint = harmed = 0
    for p in probes:
        n += 1
        known = p.control_b == p.true_b
        correct_a = p.edited_a == p.new_a
        correct_b = p.edited_b == p.true_b
        control_a += p.control_a == p.old_a
        control_b += known
        rewritten += correct_a
        stale += p.edited_a == p.old_a
        kept += correct_b
        joint += correct_a and correct_b
        harmed += known and not correct_b

    if not n:
        raise ValueError("No paired observations")
    return {
        "pairs": n,
        "control_a_accuracy": control_a / n,
        "control_b_accuracy": control_b / n,
        "rewrite_accuracy": rewritten / n,
        "stale_rate": stale / n,
        "other_error_rate": (n - rewritten - stale) / n,
        "retention_accuracy": kept / n,
        "joint_accuracy": joint / n,
        "harm_count": harmed,
        "harm_eligible": control_b,
        "harm_rate": harmed / control_b if control_b else None,
    }
