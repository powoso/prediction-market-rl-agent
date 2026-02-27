# Prediction Market RL Agent

Reinforcement learning trading agent for prediction markets using:

- PyTorch
- Stable Baselines3 (PPO)
- Gymnasium environment

The environment models market state, fills, slippage, fees, inventory, and position sizing.  
Reward is profit/loss after slippage and fees.

## macOS Install

### 1. Prerequisites

Install Xcode command line tools:

```bash
xcode-select --install
```

Install Homebrew (if needed): [https://brew.sh](https://brew.sh)

Install Python 3.11+:

```bash
brew install python
```

### 2. Clone + virtual environment

```bash
git clone <your-repo-url> prediction-market-rl-agent
cd prediction-market-rl-agent
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Quick smoke check

```bash
python -m pm_rl_agent train --help
python -m pm_rl_agent backtest --help
```

## Data Format

Expected CSV columns:

`timestamp,venue,market_id,yes_bid,yes_ask,no_bid,no_ask,yes_bid_size,yes_ask_size,no_bid_size,no_ask_size`

Sample file: `data/sample_history.csv`

## Train

```bash
python -m pm_rl_agent train \
  --history data/sample_history.csv \
  --market-id SAMPLE \
  --output-dir artifacts \
  --timesteps 200000 \
  --episode-length 256 \
  --fee-bps 2 \
  --slippage-bps 5
```

## Backtest Saved Policy

```bash
python -m pm_rl_agent backtest \
  --history data/sample_history.csv \
  --market-id SAMPLE \
  --model-path artifacts/policy_model.zip \
  --output-dir artifacts \
  --eval-episodes 8 \
  --eval-episode-length 512
```

## Artifacts

- `artifacts/policy_model.zip`
- `artifacts/policy_state_dict.pt`
- `artifacts/policy_metadata.json`
- `artifacts/evaluation_metrics.json`
- `artifacts/evaluation_episodes.csv`
- `artifacts/backtest_metrics.json`
- `artifacts/backtest_episodes.csv`
