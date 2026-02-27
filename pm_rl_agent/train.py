from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from pm_rl_agent.data import load_market_data
from pm_rl_agent.env import EnvConfig, PredictionMarketEnv


@dataclass(frozen=True)
class RLDataConfig:
    history_csv: Path
    market_id: str | None = None
    venue: str | None = None
    timestamp_col: str = "timestamp"
    market_col: str = "market_id"
    price_col: str | None = None
    yes_bid_col: str = "yes_bid"
    yes_ask_col: str = "yes_ask"
    yes_bid_size_col: str = "yes_bid_size"
    yes_ask_size_col: str = "yes_ask_size"
    venue_col: str = "venue"


@dataclass(frozen=True)
class RLTrainConfig:
    data: RLDataConfig
    env: EnvConfig
    output_dir: Path = Path("./logs/rl")
    total_timesteps: int = 200_000
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 256
    gamma: float = 0.995
    eval_episodes: int = 5
    eval_episode_length: int = 512
    seed: int = 42
    device: str = "auto"


@dataclass(frozen=True)
class RLBacktestConfig:
    data: RLDataConfig
    env: EnvConfig
    model_path: Path
    output_dir: Path = Path("./logs/rl")
    eval_episodes: int = 5
    eval_episode_length: int = 512
    deterministic: bool = True
    seed: int = 42
    device: str = "auto"


def train_rl_agent(config: RLTrainConfig) -> dict[str, Any]:
    ppo_cls, monitor_cls, vec_cls = _import_sb3()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_market_data(**asdict(config.data))
    train_env_config = EnvConfig(
        max_inventory=config.env.max_inventory,
        max_trade_size=config.env.max_trade_size,
        fee_bps=config.env.fee_bps,
        slippage_bps=config.env.slippage_bps,
        inventory_penalty=config.env.inventory_penalty,
        episode_length=config.env.episode_length,
        random_start=True,
        seed=config.seed,
    )

    def _make_train_env() -> Any:
        return monitor_cls(PredictionMarketEnv(data=data, config=train_env_config))

    train_env = vec_cls([_make_train_env])
    policy_kwargs = dict(net_arch=[256, 256])
    model = ppo_cls(
        "MlpPolicy",
        train_env,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        gamma=config.gamma,
        seed=config.seed,
        policy_kwargs=policy_kwargs,
        device=config.device,
        verbose=0,
    )
    model.learn(total_timesteps=config.total_timesteps, progress_bar=False)

    model_path = config.output_dir / "policy_model"
    model.save(str(model_path))
    state_dict_path = config.output_dir / "policy_state_dict.pt"
    torch = _import_torch()
    torch.save(model.policy.state_dict(), state_dict_path)

    eval_config = RLBacktestConfig(
        data=config.data,
        env=EnvConfig(
            max_inventory=config.env.max_inventory,
            max_trade_size=config.env.max_trade_size,
            fee_bps=config.env.fee_bps,
            slippage_bps=config.env.slippage_bps,
            inventory_penalty=config.env.inventory_penalty,
            episode_length=config.eval_episode_length,
            random_start=False,
            seed=config.seed,
        ),
        model_path=model_path.with_suffix(".zip"),
        output_dir=config.output_dir,
        eval_episodes=config.eval_episodes,
        eval_episode_length=config.eval_episode_length,
        deterministic=True,
        seed=config.seed + 17,
        device=config.device,
    )
    evaluation = backtest_saved_policy(eval_config, write_outputs=False)

    metadata_path = config.output_dir / "policy_metadata.json"
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "ppo",
        "model_path": str(model_path.with_suffix(".zip")),
        "policy_state_dict_path": str(state_dict_path),
        "market_id": data.market_id,
        "venue": data.venue,
        "n_rows": data.n_steps,
        "feature_names": data.feature_names,
        "train_config": {
            "total_timesteps": config.total_timesteps,
            "learning_rate": config.learning_rate,
            "n_steps": config.n_steps,
            "batch_size": config.batch_size,
            "gamma": config.gamma,
            "seed": config.seed,
            "device": config.device,
        },
        "env_config": asdict(config.env),
        "evaluation_summary": evaluation["aggregate"],
    }
    _write_json(metadata_path, metadata)

    evaluation_json_path = config.output_dir / "evaluation_metrics.json"
    evaluation_csv_path = config.output_dir / "evaluation_episodes.csv"
    _write_json(evaluation_json_path, evaluation)
    _write_episode_csv(evaluation_csv_path, evaluation["episodes"])

    return {
        "model_path": str(model_path.with_suffix(".zip")),
        "policy_state_dict_path": str(state_dict_path),
        "metadata_path": str(metadata_path),
        "evaluation_metrics_path": str(evaluation_json_path),
        "evaluation_episodes_path": str(evaluation_csv_path),
        "aggregate_metrics": evaluation["aggregate"],
    }


def backtest_saved_policy(
    config: RLBacktestConfig,
    *,
    write_outputs: bool = True,
) -> dict[str, Any]:
    ppo_cls, _, _ = _import_sb3()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_market_data(**asdict(config.data))
    model = ppo_cls.load(str(config.model_path), device=config.device)
    evaluation = _evaluate_policy(
        model=model,
        data=data,
        env_config=config.env,
        eval_episodes=config.eval_episodes,
        eval_episode_length=config.eval_episode_length,
        deterministic=config.deterministic,
        seed=config.seed,
    )

    if write_outputs:
        metrics_path = config.output_dir / "backtest_metrics.json"
        episodes_path = config.output_dir / "backtest_episodes.csv"
        _write_json(metrics_path, evaluation)
        _write_episode_csv(episodes_path, evaluation["episodes"])
        evaluation["backtest_metrics_path"] = str(metrics_path)
        evaluation["backtest_episodes_path"] = str(episodes_path)
    return evaluation


def _evaluate_policy(
    *,
    model: Any,
    data: Any,
    env_config: EnvConfig,
    eval_episodes: int,
    eval_episode_length: int,
    deterministic: bool,
    seed: int,
) -> dict[str, Any]:
    episode_len = max(16, min(eval_episode_length, data.n_steps - 1))
    starts = _build_start_indices(
        n_rows=data.n_steps,
        episode_length=episode_len,
        eval_episodes=max(eval_episodes, 1),
    )

    episodes: list[dict[str, Any]] = []
    for i, start_idx in enumerate(starts):
        eval_env = PredictionMarketEnv(
            data=data,
            config=EnvConfig(
                max_inventory=env_config.max_inventory,
                max_trade_size=env_config.max_trade_size,
                fee_bps=env_config.fee_bps,
                slippage_bps=env_config.slippage_bps,
                inventory_penalty=env_config.inventory_penalty,
                episode_length=episode_len,
                random_start=False,
                seed=seed + i,
            ),
        )
        obs, info = eval_env.reset(options={"start_index": start_idx})
        done = False
        rewards: list[float] = []
        equity_curve = [float(info["equity"])]
        turnover = 0.0
        final_info = info

        while not done:
            action, _state = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, final_info = eval_env.step(action)
            rewards.append(float(reward))
            equity_curve.append(float(final_info["equity"]))
            turnover += abs(float(final_info["step_fill_qty"]))
            done = bool(terminated or truncated)

        episodes.append(
            {
                "episode": i,
                "start_index": int(start_idx),
                "end_index": int(final_info["current_index"]),
                "total_reward": float(np.sum(rewards)),
                "final_equity": float(final_info["equity"]),
                "max_drawdown_abs": _max_drawdown(equity_curve),
                "fees_paid": float(final_info["fees_paid"]),
                "slippage_paid": float(final_info["slippage_paid"]),
                "trade_count": int(final_info["trade_count"]),
                "turnover": float(turnover),
            }
        )

    final_equities = np.array([ep["final_equity"] for ep in episodes], dtype=np.float64)
    rewards = np.array([ep["total_reward"] for ep in episodes], dtype=np.float64)
    max_drawdowns = np.array([ep["max_drawdown_abs"] for ep in episodes], dtype=np.float64)
    fees = np.array([ep["fees_paid"] for ep in episodes], dtype=np.float64)
    slippage = np.array([ep["slippage_paid"] for ep in episodes], dtype=np.float64)
    trades = np.array([ep["trade_count"] for ep in episodes], dtype=np.float64)
    turnover = np.array([ep["turnover"] for ep in episodes], dtype=np.float64)

    aggregate = {
        "episodes": int(len(episodes)),
        "mean_final_equity": float(np.mean(final_equities)),
        "std_final_equity": float(np.std(final_equities)),
        "median_final_equity": float(np.median(final_equities)),
        "win_rate": float(np.mean(final_equities > 0.0)),
        "mean_total_reward": float(np.mean(rewards)),
        "mean_max_drawdown_abs": float(np.mean(max_drawdowns)),
        "mean_fees_paid": float(np.mean(fees)),
        "mean_slippage_paid": float(np.mean(slippage)),
        "mean_trade_count": float(np.mean(trades)),
        "mean_turnover": float(np.mean(turnover)),
    }
    return {"aggregate": aggregate, "episodes": episodes}


def _build_start_indices(*, n_rows: int, episode_length: int, eval_episodes: int) -> list[int]:
    max_start = max(0, n_rows - episode_length - 1)
    if eval_episodes <= 1:
        return [0]
    if max_start == 0:
        return [0 for _ in range(eval_episodes)]
    return [int(round(val)) for val in np.linspace(0, max_start, num=eval_episodes)]


def _max_drawdown(equity_curve: list[float]) -> float:
    curve = np.asarray(equity_curve, dtype=np.float64)
    peaks = np.maximum.accumulate(curve)
    drawdowns = peaks - curve
    return float(np.max(drawdowns))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _write_episode_csv(path: Path, episodes: list[dict[str, Any]]) -> None:
    if not episodes:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(episodes[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(episodes)


def _import_sb3() -> tuple[Any, Any, Any]:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "Stable Baselines3 is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc
    return PPO, Monitor, DummyVecEnv


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("PyTorch is required. Install dependencies with: pip install -r requirements.txt") from exc
    return torch
