from __future__ import annotations

import argparse
import json
from pathlib import Path

from pm_rl_agent.env import EnvConfig
from pm_rl_agent.train import RLBacktestConfig, RLDataConfig, RLTrainConfig, backtest_saved_policy, train_rl_agent


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "train":
        summary = train_rl_agent(_build_train_config(args))
    elif args.command == "backtest":
        summary = backtest_saved_policy(_build_backtest_config(args))
    else:
        raise RuntimeError(f"Unsupported command: {args.command}")
    print(json.dumps(summary, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prediction market RL trading agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train PPO policy in Gym environment")
    _add_data_args(train)
    _add_env_args(train)
    train.add_argument("--output-dir", type=Path, default=Path("./artifacts"))
    train.add_argument("--timesteps", type=int, default=200_000)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--n-steps", type=int, default=2048)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--gamma", type=float, default=0.995)
    train.add_argument("--eval-episodes", type=int, default=5)
    train.add_argument("--eval-episode-length", type=int, default=512)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", type=str, default="auto")

    backtest = subparsers.add_parser("backtest", help="Evaluate saved policy")
    _add_data_args(backtest)
    _add_env_args(backtest)
    backtest.add_argument("--model-path", required=True, type=Path)
    backtest.add_argument("--output-dir", type=Path, default=Path("./artifacts"))
    backtest.add_argument("--eval-episodes", type=int, default=5)
    backtest.add_argument("--eval-episode-length", type=int, default=512)
    backtest.add_argument("--seed", type=int, default=42)
    backtest.add_argument("--device", type=str, default="auto")
    backtest.add_argument("--stochastic", action="store_true")
    return parser


def _build_train_config(args: argparse.Namespace) -> RLTrainConfig:
    return RLTrainConfig(
        data=_build_data_config(args),
        env=_build_env_config(args, random_start=True, episode_length=args.episode_length),
        output_dir=args.output_dir,
        total_timesteps=args.timesteps,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        eval_episodes=args.eval_episodes,
        eval_episode_length=args.eval_episode_length,
        seed=args.seed,
        device=args.device,
    )


def _build_backtest_config(args: argparse.Namespace) -> RLBacktestConfig:
    return RLBacktestConfig(
        data=_build_data_config(args),
        env=_build_env_config(args, random_start=False, episode_length=args.eval_episode_length),
        model_path=args.model_path,
        output_dir=args.output_dir,
        eval_episodes=args.eval_episodes,
        eval_episode_length=args.eval_episode_length,
        deterministic=not args.stochastic,
        seed=args.seed,
        device=args.device,
    )


def _build_data_config(args: argparse.Namespace) -> RLDataConfig:
    return RLDataConfig(
        history_csv=args.history,
        market_id=args.market_id or None,
        venue=args.venue or None,
        timestamp_col=args.timestamp_col,
        market_col=args.market_col,
        price_col=args.price_col or None,
        yes_bid_col=args.yes_bid_col,
        yes_ask_col=args.yes_ask_col,
        yes_bid_size_col=args.yes_bid_size_col,
        yes_ask_size_col=args.yes_ask_size_col,
        venue_col=args.venue_col,
    )


def _build_env_config(args: argparse.Namespace, *, random_start: bool, episode_length: int) -> EnvConfig:
    return EnvConfig(
        max_inventory=args.max_inventory,
        max_trade_size=args.max_trade_size,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        inventory_penalty=args.inventory_penalty,
        episode_length=episode_length,
        random_start=random_start,
        seed=args.seed,
    )


def _add_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--market-id", type=str, default="")
    parser.add_argument("--venue", type=str, default="")
    parser.add_argument("--timestamp-col", type=str, default="timestamp")
    parser.add_argument("--market-col", type=str, default="market_id")
    parser.add_argument("--price-col", type=str, default="")
    parser.add_argument("--yes-bid-col", type=str, default="yes_bid")
    parser.add_argument("--yes-ask-col", type=str, default="yes_ask")
    parser.add_argument("--yes-bid-size-col", type=str, default="yes_bid_size")
    parser.add_argument("--yes-ask-size-col", type=str, default="yes_ask_size")
    parser.add_argument("--venue-col", type=str, default="venue")


def _add_env_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--episode-length", type=int, default=256)
    parser.add_argument("--max-inventory", type=float, default=20.0)
    parser.add_argument("--max-trade-size", type=float, default=5.0)
    parser.add_argument("--fee-bps", type=float, default=2.0)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--inventory-penalty", type=float, default=0.0)
