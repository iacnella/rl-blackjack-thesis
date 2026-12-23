# Tabular Reinforcement Learning for Blackjack

Simulation and experimental evaluation of tabular **Q-Learning** (off-policy TD(0)) and **SARSA** (on-policy TD(0)) agents playing simplified Blackjack across different shoe configurations.

Developed as part of an undergraduate thesis in Computer Engineering at Università degli Studi di Napoli Federico II.

## Features

- **Custom Blackjack environment** (`environment.py`) supporting three deck modes:
  - `infinite`: sampling with replacement from a stationary suit distribution.
  - `8_decks_shoe`: 8-deck shoe reshuffled at 75% penetration (cut-card).
  - `1_deck_shoe`: single-deck shoe reshuffled at 75% penetration (cut-card).
- **Tabular Q-Learning & SARSA agents** (`agent.py`, `compare_5m.py`) with lazy `defaultdict` Q-tables, random tie-breaking, and multiplicative $\varepsilon$-greedy decay.
- **Reproducible experiment pipeline** (`experiments.py`) across 3 deck modes × 3 random seeds (`42`, `123`, `999`), running 1M training hands and 1M greedy evaluation hands ($\varepsilon = 0$) per configuration.
- **Extended 5M learning curve study** (`compare_5m.py`) comparing off-policy Q-Learning and on-policy SARSA against the reduced 8-deck S17 **Basic Strategy** over the 200 decision states.
- **Policy analysis and plotting scripts** (`analyze_policies.py`, `plot_metrics.py`, `plot_policy.py`, `plot_bs_and_5m.py`).

## Repository Structure

```text
.
├── environment.py          # Blackjack simulation environment (shoe & cut-card logic)
├── agent.py                # Tabular Q-Learning agent (TD(0))
├── train.py                # Training loop and logging
├── evaluate.py             # Greedy evaluation loop (epsilon = 0)
├── experiments.py          # Main protocol: 3 modes x 3 seeds (1M train + 1M eval)
├── analyze_policies.py     # Cross-seed and cross-mode policy comparison (200 states)
├── plot_metrics.py         # ROI, outcome distribution, TD-error, and runtime plots
├── plot_policy.py          # 10x10 greedy policy heatmaps (hard/soft hands)
├── compare_5m.py           # Q-Learning vs SARSA extended study (1k to 5M episodes)
├── plot_bs_and_5m.py       # Basic Strategy agreement heatmaps & 5M learning curves
├── requirements.txt
└── README.md