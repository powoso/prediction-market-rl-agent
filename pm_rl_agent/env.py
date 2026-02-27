from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pm_rl_agent.data import MarketData


@dataclass(frozen=True)
class EnvConfig:
    max_inventory: float = 20.0
    max_trade_size: float = 5.0
    fee_bps: float = 2.0
    slippage_bps: float = 5.0
    inventory_penalty: float = 0.0
    episode_length: int = 256
    random_start: bool = True
    seed: int | None = None


class PredictionMarketEnv(gym.Env[np.ndarray, np.ndarray]):
    """
    Action space:
    - action[0] in [-1, 1]: signed direction/intensity (sell to buy)
    - action[1] in [-1, 1]: absolute sizing control
    - action[2] in [-1, 1]: aggressiveness (passive to aggressive)
    """

    metadata = {"render_modes": []}

    def __init__(self, *, data: MarketData, config: EnvConfig) -> None:
        super().__init__()
        self.data = data
        self.config = config
        self.max_inventory = float(config.max_inventory)
        self.max_trade_size = float(config.max_trade_size)
        self.fee_rate = float(config.fee_bps) / 10_000.0
        self.slippage_rate = float(config.slippage_bps) / 10_000.0
        self.inventory_penalty = float(config.inventory_penalty)
        self.episode_length = max(16, int(config.episode_length))
        self.random_start = bool(config.random_start)

        obs_dim = int(data.obs_features.shape[1] + 3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

        self._notional_scale = max(self.max_inventory * float(np.mean(self.data.mid)), 1.0)
        self._rng = np.random.default_rng(config.seed)
        self._terminated = False
        self._start_idx = 0
        self._end_idx = 0
        self._idx = 0
        self._cash = 0.0
        self._inventory = 0.0
        self._equity = 0.0
        self._trade_count = 0
        self._total_fees = 0.0
        self._total_slippage = 0.0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        start_index = self._pick_start_index(options)
        self._start_idx = start_index
        self._end_idx = min(self._start_idx + self.episode_length, self.data.n_steps - 1)
        self._idx = self._start_idx
        self._cash = 0.0
        self._inventory = 0.0
        self._equity = self._mark_to_market(self._idx)
        self._trade_count = 0
        self._total_fees = 0.0
        self._total_slippage = 0.0
        self._terminated = False
        return self._get_observation(), self._info(step_fill_qty=0.0, step_fee=0.0, step_slippage=0.0)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._terminated:
            raise RuntimeError("Episode has terminated. Call reset() before step().")

        clipped = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        signal = float(clipped[0])
        size_frac = float((clipped[1] + 1.0) * 0.5)
        aggressiveness = float((clipped[2] + 1.0) * 0.5)

        requested_qty = self.max_trade_size * size_frac * abs(signal)
        side = 0.0
        if requested_qty > 1e-8 and abs(signal) > 0.05:
            side = 1.0 if signal > 0 else -1.0

        equity_before = self._equity
        step_fill_qty = 0.0
        step_fee = 0.0
        step_slippage = 0.0

        if side != 0.0:
            fill_qty, exec_price, fee, slippage_cost = self._simulate_fill(
                side=side,
                requested_qty=requested_qty,
                aggressiveness=aggressiveness,
            )
            if fill_qty > 0.0:
                self._apply_fill(
                    side=side,
                    fill_qty=fill_qty,
                    execution_price=exec_price,
                    fee=fee,
                )
                self._trade_count += 1
                step_fill_qty = fill_qty
                step_fee = fee
                step_slippage = slippage_cost

        self._idx += 1
        terminated = self._idx >= self._end_idx
        truncated = False

        equity_after = self._mark_to_market(self._idx)
        reward = equity_after - equity_before
        if self.inventory_penalty > 0.0:
            reward -= self.inventory_penalty * abs(self._inventory / max(self.max_inventory, 1e-6))

        if terminated:
            reward += self._liquidate_terminal()
            equity_after = self._mark_to_market(self._idx)

        self._equity = equity_after
        self._terminated = terminated
        info = self._info(
            step_fill_qty=step_fill_qty,
            step_fee=step_fee,
            step_slippage=step_slippage,
        )
        return self._get_observation(), float(reward), terminated, truncated, info

    def _pick_start_index(self, options: dict[str, Any] | None) -> int:
        max_start = max(0, self.data.n_steps - self.episode_length - 1)
        if options and "start_index" in options:
            requested = int(options["start_index"])
            return int(np.clip(requested, 0, max_start))
        if self.random_start and max_start > 0:
            return int(self._rng.integers(0, max_start + 1))
        return 0

    def _simulate_fill(
        self,
        *,
        side: float,
        requested_qty: float,
        aggressiveness: float,
    ) -> tuple[float, float, float, float]:
        top_size = self.data.ask_size[self._idx] if side > 0 else self.data.bid_size[self._idx]
        liquidity = min(1.0, top_size / max(self.max_trade_size, 1e-6))
        base_fill = 0.05 + 0.75 * aggressiveness + 0.20 * liquidity
        fill_fraction = float(np.clip(base_fill + self._rng.normal(0.0, 0.08), 0.0, 1.0))
        fill_qty = requested_qty * fill_fraction

        if side > 0:
            cap = self.max_inventory - self._inventory
        else:
            cap = self.max_inventory + self._inventory
        fill_qty = float(np.clip(fill_qty, 0.0, max(cap, 0.0)))
        if fill_qty <= 1e-8:
            return 0.0, 0.0, 0.0, 0.0

        execution_price, fee, slippage_cost = self._execution_price(
            side=side,
            qty=fill_qty,
            aggressiveness=aggressiveness,
        )
        return fill_qty, execution_price, fee, slippage_cost

    def _execution_price(
        self,
        *,
        side: float,
        qty: float,
        aggressiveness: float,
    ) -> tuple[float, float, float]:
        top = self.data.ask[self._idx] if side > 0 else self.data.bid[self._idx]
        slip_per_contract = (
            self.slippage_rate
            * max(top, 1e-3)
            * (0.5 + aggressiveness)
            * (1.0 + qty / max(self.max_trade_size, 1e-6))
        )
        if side > 0:
            execution_price = min(top + slip_per_contract, 0.999)
        else:
            execution_price = max(top - slip_per_contract, 0.001)
        fee = qty * execution_price * self.fee_rate
        slippage_cost = qty * slip_per_contract
        return float(execution_price), float(fee), float(slippage_cost)

    def _apply_fill(self, *, side: float, fill_qty: float, execution_price: float, fee: float) -> None:
        if side > 0:
            self._cash -= fill_qty * execution_price + fee
            self._inventory += fill_qty
        else:
            self._cash += fill_qty * execution_price - fee
            self._inventory -= fill_qty
        self._total_fees += fee

    def _liquidate_terminal(self) -> float:
        if abs(self._inventory) <= 1e-8:
            return 0.0
        before = self._mark_to_market(self._idx)
        qty = abs(self._inventory)
        side = -1.0 if self._inventory > 0 else 1.0
        execution_price, fee, slippage_cost = self._execution_price(
            side=side,
            qty=qty,
            aggressiveness=1.0,
        )
        self._apply_fill(
            side=side,
            fill_qty=qty,
            execution_price=execution_price,
            fee=fee,
        )
        self._total_slippage += slippage_cost
        self._inventory = 0.0
        after = self._mark_to_market(self._idx)
        return after - before

    def _mark_to_market(self, idx: int) -> float:
        mid = self.data.mid[idx]
        return self._cash + self._inventory * mid

    def _get_observation(self) -> np.ndarray:
        features = self.data.obs_features[self._idx]
        inv_norm = self._inventory / max(self.max_inventory, 1e-6)
        cash_norm = self._cash / self._notional_scale
        equity_norm = self._equity / self._notional_scale
        return np.concatenate(
            [
                features,
                np.array([inv_norm, cash_norm, equity_norm], dtype=np.float32),
            ]
        ).astype(np.float32, copy=False)

    def _info(self, *, step_fill_qty: float, step_fee: float, step_slippage: float) -> dict[str, Any]:
        self._total_slippage += step_slippage
        return {
            "market_id": self.data.market_id,
            "venue": self.data.venue,
            "start_index": self._start_idx,
            "current_index": self._idx,
            "equity": float(self._equity),
            "cash": float(self._cash),
            "inventory": float(self._inventory),
            "price": float(self.data.mid[self._idx]),
            "fees_paid": float(self._total_fees),
            "slippage_paid": float(self._total_slippage),
            "trade_count": int(self._trade_count),
            "step_fill_qty": float(step_fill_qty),
            "step_fee": float(step_fee),
            "step_slippage": float(step_slippage),
        }
