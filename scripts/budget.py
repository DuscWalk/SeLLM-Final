"""Offline cost projection for the proposed single-GPU experiments (no Modal calls)."""

import argparse
from decimal import ROUND_CEILING, Decimal, InvalidOperation

SEEDS = (17, 29, 43)
TOKENS_PER_STEP = 32_768
SUITES = {
    "recall": (1024, ("add", "gated_add", "delta", "gated_delta", "softmax")),
    "lm": (3052, ("softmax", "delta", "gated_delta")),
}


def positive(value: str) -> Decimal:
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("expected a number") from exc
    if not number.is_finite() or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument(
        "--gpu-hour", type=positive, required=True, help="GPU price in USD/hour"
    )
    parser.add_argument(
        "--budget", type=positive, required=True, help="USD available after reserves"
    )
    parser.add_argument("--steps", type=int, help="Optimizer steps per model and seed")
    parser.add_argument(
        "--tps",
        type=positive,
        nargs="+",
        help="End-to-end tokens/s for each model, in order",
    )
    args = parser.parse_args()
    default_steps, models = SUITES[args.suite]
    steps = default_steps if args.steps is None else args.steps
    if steps <= 0:
        parser.error("--steps must be positive")
    if args.tps and len(args.tps) != len(models):
        parser.error(f"--tps expects one value per architecture: {', '.join(models)}")

    # 2 physical cores + 8 GiB, assuming actual usage stays within requests.
    hourly = args.gpu_hour + 2 * Decimal("0.0473") + 8 * Decimal("0.0080")
    per_model = TOKENS_PER_STEP * steps * len(SEEDS)
    tokens = per_model * len(models)
    seconds = args.budget * 3600 / hourly
    minimum = (tokens / seconds).to_integral_value(rounding=ROUND_CEILING)
    print(f"Order: {', '.join(models)}; seeds: {SEEDS}")
    print(
        f"{steps} steps/run, {tokens:,} tokens total; ${hourly:.4f}/h, {seconds / 3600:.3f} h"
    )
    print(f"Minimum aggregate throughput: {minimum} tokens/s")

    if args.tps:
        # Sum times: the arithmetic mean of unequal throughputs overstates capacity.
        duration = sum(per_model / rate for rate in args.tps)
        cost = duration * hourly / 3600
        print(
            f"Estimated: {duration / 3600:.3f} h, ${cost:.4f}; headroom: ${args.budget - cost:.4f}"
        )
        if cost > args.budget:
            print("OVER BUDGET")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
