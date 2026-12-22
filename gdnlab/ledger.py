"""Offline admission arithmetic. Funds are local to one anonymous account.

All rates are all-in USD/hour, costs USD, clocks seconds and memory bytes.
Use exact rational arithmetic through the ceiling/floor, even at a cent edge.
"""

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import ceil, floor
from statistics import median
from threading import Lock

PLAN_CAP = {"A": Decimal("23.75"), "B": Decimal("23.95")}
HISTORY = {"A": Decimal("2.50"), "B": Decimal("4.70")}
TOTAL = {"A": Decimal("30.00"), "B": Decimal("30.00")}
TOKENS = 32768
SAFETY = Fraction(11, 10)
MAIN = {
    "gated_delta": (117000, "3.10"),
    "delta": (117000, "3.10"),
    "gated_add": (117000, "3.10"),
    "hybrid_h1": (148200, "2.45"),
    "softmax": (232200, "1.60"),
}


def _number(value, *, positive=False):
    try:
        x = Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        raise ValueError("missing or nonfinite budget/probe input") from None
    if x < 0 or (positive and not x):
        raise ValueError("negative or zero budget/probe input")
    return x


@dataclass(frozen=True)
class Probe:
    passed: bool
    reasons: tuple[str, ...]
    v: float
    median: float
    p95: float
    J: float
    M_gib: float
    v_req: float
    C_hat: Decimal
    measured_v: float


def evaluate_probe(
    step_seconds,
    memory_reserved,
    *,
    hourly,
    fixed,
    overhead,
    cap,
    arch="gated_delta",
    scale="50m",
    ablation="none",
    shape_rates=None,
    grid=None,
    oom=False,
    finite=True,
    updated=True,
    correct=True,
):
    """Evaluate one 61-update trace. `overhead` is total H including cleanup.

    P2 recall requires rates for all shorter shapes. For P3, `grid` supplies
    (call count, conservative per-call upper seconds) for every planned cell.
    Invalid/missing measurements raise; measured gate failures return reasons.
    """
    t = [_number(s, positive=True) for s in step_seconds]
    if len(t) != 61:
        raise ValueError("require all 61 optimizer steps")
    steady = sorted(t[11:])
    med, p95 = median(steady), steady[47]
    jitter = p95 / med
    if isinstance(memory_reserved, (list, tuple)):
        memory_reserved = max(map(_number, memory_reserved))
    peak = _number(memory_reserved, positive=True) / 2**30
    measured = v = 50 * TOKENS / sum(steady)
    r, f = _number(hourly, positive=True), _number(fixed)
    H, C = _number(overhead), _number(cap, positive=True)
    warmup = max(0, sum(t[:11]) - 11 * TOKENS / measured)
    reasons = []
    for bad, reason in (
        (oom, "oom"),
        (not finite, "nonfinite"),
        (not updated, "no_update"),
        (not correct, "verification"),
        (peak > 68, "memory"),
        (jitter > Fraction(5, 4), "jitter"),
        (H < warmup + 30, "overhead"),
    ):
        if bad:
            reasons.append(reason)
    if ablation != "none" and (
        scale != "50m"
        or arch != "gated_delta"
        or ablation not in ("no_conv", "no_gate", "l1_norm")
    ):
        raise ValueError("unknown probe ablation")
    if scale == "125m" and arch in ("softmax", "gated_delta", "hybrid_h1"):
        if not grid:
            raise ValueError("missing system timing bounds")
        work = 0
        for count, seconds in grid:
            if type(count) is not int or count < 1:
                raise ValueError("invalid system call count")
            work += count * _number(seconds, positive=True)
        if not work:
            raise ValueError("empty grid")
        v_req, row = 0, "3.40"
    else:
        if scale == "50m" and arch in MAIN:
            steps = 12207 if ablation == "none" else 2441
            v0, row = MAIN[arch] if ablation == "none" else (107300, "0.70")
        elif scale in ("recall_v2", "recall_v2b") and arch in (
            set(MAIN) - {"hybrid_h1"}
        ) | {"add"}:
            if shape_rates is None or not all(
                length in shape_rates or str(length) in shape_rates
                for length in (64, 128, 256, 512, 1024)
            ):
                raise ValueError("missing P2 shorter-shape timing bounds")
            v = min(v, *(_number(rate, positive=True) for rate in shape_rates.values()))
            steps, v0, row = 3072, 0, "0.25"
        else:
            raise ValueError("unknown probe configuration")
        D = 3600 * (C - f) / r - H
        if D <= 0:
            raise ValueError("nonpositive steady-state time budget")
        work = steps * TOKENS / v
        v_req = max(v0, SAFETY * steps * TOKENS / D)
        if v < v_req:
            reasons.append("throughput")
    cents = ceil(100 * (f + r * (H + SAFETY * work) / 3600))
    if C > _number(row):
        reasons.append("row_cap")
    if cents > 100 * C:
        reasons.append("cost")
    return Probe(
        not reasons,
        tuple(reasons),
        float(v),
        float(med),
        float(p95),
        float(jitter),
        float(peak),
        float(v_req),
        Decimal(cents).scaleb(-2),
        float(measured),
    )


@dataclass(frozen=True)
class Request:
    account: str
    amount: Decimal
    hourly: Decimal
    fixed: Decimal
    external_seconds: int = 0  # startup, rounding and termination outside worker


@dataclass(frozen=True)
class Reservation:
    account: str
    amount: Fraction
    T_cap: int
    platform_seconds: int
    watchdog_seconds: int


def check_reservation(
    account,
    used,
    reserved,
    request,
    *,
    row_cap,
    hourly=None,
    fixed=None,
    external_seconds=0,
):
    """Preflight one snapshot. `used` includes history, `row_cap` is row balance.

    Supply a bound Request or a scalar plus explicit hourly and fixed bounds.
    Never infer a missing rate or use another account's headroom.
    """
    if account not in PLAN_CAP:
        raise ValueError("unknown budget account")
    if isinstance(request, Request):
        if request.account != account:
            raise ValueError("cross-account borrowing is prohibited")
        if hourly is not None or fixed is not None or external_seconds:
            raise ValueError("conflicting request bounds")
        hourly, fixed, external_seconds = (
            request.hourly,
            request.fixed,
            request.external_seconds,
        )
        request = request.amount
    U = max(_number(used), _number(HISTORY[account]))
    R, C = _number(reserved), _number(request, positive=True)
    if C > _number(row_cap):
        raise ValueError("row cap exceeded")
    if U + R + C > min(PLAN_CAP[account], TOTAL[account]):
        raise ValueError("account plan cap exceeded")
    r, f = _number(hourly, positive=True), _number(fixed)
    cap = floor(3600 * (C - f) / r)
    platform = cap - ceil(_number(external_seconds))
    if platform <= 30:
        raise ValueError("insufficient watchdog and cleanup time")
    return Reservation(account, C, cap, platform, platform - 30)


class Ledger:
    """Single-scheduler lock: check and reserve are indivisible until settlement."""

    def __init__(self, used, reserved):
        self._lock = Lock()
        self._used = {a: max(_number(used[a]), _number(HISTORY[a])) for a in PLAN_CAP}
        self._reserved = {a: _number(reserved[a]) for a in PLAN_CAP}
        self._active = {}

    def reserve(self, account, request, *, row_cap):
        with self._lock:
            if account not in PLAN_CAP or account in self._active:
                raise ValueError("invalid or busy account")
            lock = check_reservation(
                account,
                self._used[account],
                self._reserved[account],
                request,
                row_cap=row_cap,
            )
            self._active[account] = lock
            return lock

    def settle(self, lock, actual):
        with self._lock:
            if self._active.get(lock.account) is not lock:
                raise ValueError("stale reservation")
            charge = _number(actual)
            if charge > lock.amount:
                raise ValueError("unreconciled overrun; account remains locked")
            self._used[lock.account] += charge
            del self._active[lock.account]
