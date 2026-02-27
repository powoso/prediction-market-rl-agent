from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketData:
    market_id: str
    venue: str | None
    mid: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray
    obs_features: np.ndarray
    feature_names: list[str]
    timestamps: np.ndarray

    @property
    def n_steps(self) -> int:
        return int(self.mid.size)


def load_market_data(
    *,
    history_csv: str | Path,
    market_id: str | None = None,
    venue: str | None = None,
    timestamp_col: str = "timestamp",
    market_col: str = "market_id",
    price_col: str | None = None,
    yes_bid_col: str = "yes_bid",
    yes_ask_col: str = "yes_ask",
    yes_bid_size_col: str = "yes_bid_size",
    yes_ask_size_col: str = "yes_ask_size",
    venue_col: str = "venue",
) -> MarketData:
    frame = pd.read_csv(history_csv)
    if frame.empty:
        raise ValueError("Historical CSV is empty.")

    frame = _filter_market(
        frame=frame,
        market_id=market_id,
        venue=venue,
        market_col=market_col,
        venue_col=venue_col,
    )
    if frame.empty:
        raise ValueError("No rows remain after market/venue filtering.")

    bid = _maybe_numeric(frame, yes_bid_col)
    ask = _maybe_numeric(frame, yes_ask_col)
    mid = _extract_mid(frame=frame, price_col=price_col, bid=bid, ask=ask)

    if bid is None:
        bid = (mid - 0.01).clip(0.001, 0.999)
    if ask is None:
        ask = (mid + 0.01).clip(0.001, 0.999)

    ask = np.maximum(ask, bid + 1e-5)
    mid = np.clip(mid, bid, ask)

    bid_size = _extract_size(frame, yes_bid_size_col)
    ask_size = _extract_size(frame, yes_ask_size_col)

    timestamp_series = (
        pd.to_datetime(frame[timestamp_col], utc=True, errors="coerce")
        if timestamp_col in frame.columns
        else pd.Series(np.arange(frame.shape[0]))
    )
    sort_idx = np.argsort(timestamp_series.fillna(pd.Timestamp(0, tz="UTC")).to_numpy())

    bid = bid[sort_idx]
    ask = ask[sort_idx]
    mid = mid[sort_idx]
    bid_size = bid_size[sort_idx]
    ask_size = ask_size[sort_idx]
    timestamps = timestamp_series.to_numpy()[sort_idx]

    valid_mask = np.isfinite(mid) & np.isfinite(bid) & np.isfinite(ask)
    bid = bid[valid_mask]
    ask = ask[valid_mask]
    mid = mid[valid_mask]
    bid_size = bid_size[valid_mask]
    ask_size = ask_size[valid_mask]
    timestamps = timestamps[valid_mask]

    if mid.size < 64:
        raise ValueError("Need at least 64 rows of cleaned market data for RL training.")

    obs_features, feature_names = _build_features(
        mid=mid,
        bid=bid,
        ask=ask,
        bid_size=bid_size,
        ask_size=ask_size,
    )

    resolved_market_id = _resolved_value(frame, market_col, fallback=market_id or "unknown")
    resolved_venue = _resolved_value(frame, venue_col, fallback=venue) if venue_col in frame.columns else venue

    return MarketData(
        market_id=str(resolved_market_id),
        venue=str(resolved_venue) if resolved_venue is not None else None,
        mid=mid.astype(np.float64, copy=False),
        bid=bid.astype(np.float64, copy=False),
        ask=ask.astype(np.float64, copy=False),
        bid_size=bid_size.astype(np.float64, copy=False),
        ask_size=ask_size.astype(np.float64, copy=False),
        obs_features=obs_features.astype(np.float32, copy=False),
        feature_names=feature_names,
        timestamps=timestamps,
    )


def _filter_market(
    *,
    frame: pd.DataFrame,
    market_id: str | None,
    venue: str | None,
    market_col: str,
    venue_col: str,
) -> pd.DataFrame:
    filtered = frame
    if market_col in filtered.columns:
        if market_id:
            filtered = filtered.loc[filtered[market_col] == market_id]
        else:
            mode = filtered[market_col].dropna().mode()
            if not mode.empty:
                filtered = filtered.loc[filtered[market_col] == mode.iloc[0]]

    if venue and venue_col in filtered.columns:
        filtered = filtered.loc[filtered[venue_col] == venue]
    return filtered.copy()


def _extract_mid(
    *,
    frame: pd.DataFrame,
    price_col: str | None,
    bid: np.ndarray | None,
    ask: np.ndarray | None,
) -> np.ndarray:
    if price_col:
        if price_col not in frame.columns:
            raise ValueError(f"Requested price column '{price_col}' was not found.")
        mid = pd.to_numeric(frame[price_col], errors="coerce").to_numpy(dtype=np.float64)
    elif bid is not None and ask is not None:
        mid = (bid + ask) * 0.5
    else:
        raise ValueError("Need either --price-col or both yes bid/ask columns.")
    return np.clip(mid, 0.001, 0.999)


def _extract_size(frame: pd.DataFrame, col: str) -> np.ndarray:
    if col not in frame.columns:
        return np.ones(frame.shape[0], dtype=np.float64)
    values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)
    values = np.where(np.isfinite(values), values, 1.0)
    return np.clip(values, 0.0, None)


def _maybe_numeric(frame: pd.DataFrame, col: str) -> np.ndarray | None:
    if col not in frame.columns:
        return None
    values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)
    return np.clip(values, 0.001, 0.999)


def _build_features(
    *,
    mid: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    bid_size: np.ndarray,
    ask_size: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    mid_series = pd.Series(mid)
    spread = np.maximum(ask - bid, 0.0)
    ret_1 = mid_series.diff().fillna(0.0)
    mom_5 = ret_1.rolling(window=5, min_periods=1).mean()
    mom_20 = ret_1.rolling(window=20, min_periods=1).mean()
    vol_20 = ret_1.rolling(window=20, min_periods=2).std().fillna(0.0)
    imbalance = (bid_size - ask_size) / (bid_size + ask_size + 1e-6)
    size_ratio = np.log1p(bid_size) - np.log1p(ask_size)

    raw = {
        "mid_z": _zscore(mid),
        "spread_z": _zscore(spread),
        "ret_1_z": _zscore(ret_1.to_numpy()),
        "mom_5_z": _zscore(mom_5.to_numpy()),
        "mom_20_z": _zscore(mom_20.to_numpy()),
        "vol_20_z": _zscore(vol_20.to_numpy()),
        "imbalance": imbalance,
        "size_ratio_z": _zscore(size_ratio),
    }
    feature_names = list(raw.keys())
    matrix = np.column_stack([raw[name] for name in feature_names]).astype(np.float32)

    finite_mask = np.isfinite(matrix).all(axis=1)
    if not finite_mask.all():
        matrix = matrix.copy()
        matrix[~finite_mask] = 0.0
    return matrix, feature_names


def _zscore(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    mean = np.nanmean(vals)
    std = np.nanstd(vals)
    if not np.isfinite(std) or std < 1e-12:
        return np.zeros_like(vals, dtype=np.float64)
    return (vals - mean) / std


def _resolved_value(frame: pd.DataFrame, col: str, fallback: str | None) -> str | None:
    if col not in frame.columns:
        return fallback
    mode = frame[col].dropna().mode()
    if mode.empty:
        return fallback
    return str(mode.iloc[0])
