"""The train, evaluate and compare command-line entry points."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from lab08_core import (
    ShopParams, compare_strategies, greedy_policy, legal_mask, run_value_iteration, score_policy,
)
from shoplearn.checkpoint import load_checkpoint, save_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, Training


def _train(args: argparse.Namespace) -> None:
    settings = {"fee": args.fee, "seed": args.seed}
    for name in ("alpha", "half_life", "epsilon"):
        value = getattr(args, name)
        if value is not None:
            settings[name] = value

    if args.resume is None:
        training = Training.start(Settings(**settings))
    else:
        training = load_checkpoint(args.resume)
        requested = replace(training.settings, **settings)
        for name in settings:
            if getattr(requested, name) != getattr(training.settings, name):
                flag = name.replace("_", "-")
                raise ValueError(f"--{flag} does not match the checkpoint")

    training.advance(args.days)
    save_checkpoint(args.out, training)


def _evaluate(args: argparse.Namespace) -> dict:
    training = load_checkpoint(args.file)
    params = training.env.params
    policy = greedy_policy(training.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    q_bytes = np.ascontiguousarray(training.q, dtype="<f8").tobytes()
    return {
        "days_trained": training.days_trained,
        "fee": training.settings.fee,
        "seed": training.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": policy.probs.argmax(axis=1).tolist(),
        "q_sha256": hashlib.sha256(q_bytes).hexdigest(),
    }


def _compare(args: argparse.Namespace) -> dict:
    result = compare_strategies(
        ShopParams(order_fixed_cost=args.fee), GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)),
    )
    fields = ("route", "runs", "regret_mean", "score_sd")
    return {
        "fee": args.fee,
        "days": args.days,
        "n_seeds": args.n_seeds,
        "optimum": result.optimum,
        "routes": [{field: row[field] for field in fields} for row in result.rows()],
    }


def _integer_at_least(minimum: int):
    def parse(value: str) -> int:
        number = int(value)
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer at least {minimum}")
        return number

    return parse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m shoplearn", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train and save a checkpoint", allow_abbrev=False)
    train.add_argument("--fee", type=_integer_at_least(0), required=True, help="delivery fee")
    train.add_argument("--days", type=_integer_at_least(1), required=True, help="days in this run")
    train.add_argument("--seed", type=_integer_at_least(0), required=True)
    train.add_argument("--out", type=Path, required=True, help="output checkpoint")
    train.add_argument("--resume", type=Path, help="checkpoint to continue")
    train.add_argument("--alpha", type=float, help="initial step size (default 0.5)")
    train.add_argument("--half-life", type=float, help="step-size half-life (default 50)")
    train.add_argument("--epsilon", type=float, help="exploration probability (default 0.2)")
    train.set_defaults(run=_train)

    evaluate = commands.add_parser("evaluate", help="score the policy in a checkpoint")
    evaluate.add_argument("file", type=Path, help="checkpoint to score")
    evaluate.set_defaults(run=_evaluate)

    compare = commands.add_parser("compare", help="compare all three Lab 07 routes",
                                  allow_abbrev=False)
    compare.add_argument("--fee", type=_integer_at_least(0), required=True)
    compare.add_argument("--days", type=_integer_at_least(1), required=True, help="days per seed")
    compare.add_argument("--n-seeds", type=_integer_at_least(2), required=True)
    compare.set_defaults(run=_compare)

    args = parser.parse_args(argv)
    try:
        result = args.run(args)
        if result is not None:
            print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, OverflowError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: error: {exc}\n")


if __name__ == "__main__":
    main()
