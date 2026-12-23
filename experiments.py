import json
import random
from pathlib import Path
import numpy as np

from evaluate import evaluate_agent
from train import train_agent

PROJECT_ROOT = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    """Set random and NumPy seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)


def run_experiment(
    deck_mode: str,
    seed: int,
    train_episodes: int = 1_000_000,
    eval_episodes: int = 1_000_000,
    log_interval: int = 100_000,
    output_dir: str | Path = PROJECT_ROOT / "results",
    learning_rate: float = 0.01,
    discount_factor: float = 1.0,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.99999,
) -> dict:
    """Run training and greedy evaluation for one deck mode and seed.

    Saves ''q_table.pkl'', compressed histories (''histories.npz''), and a
    summary report (''summary.json'') under ''<output_dir>/<deck_mode>/seed_<seed>''.
    """
    run_dir = Path(output_dir) / deck_mode / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    q_table_path = run_dir / "q_table.pkl"
    arrays_path = run_dir / "histories.npz"
    summary_path = run_dir / "summary.json"

    set_seed(seed)
    train_res = train_agent(
        num_episodes=train_episodes,
        deck_mode=deck_mode,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        q_table_path=q_table_path,
        log_interval=log_interval,
    )

    # Re-seed before evaluation to keep evaluation sequences reproducible.
    set_seed(seed)
    eval_res = evaluate_agent(
        q_table_path=q_table_path,
        num_episodes=eval_episodes,
        deck_mode=deck_mode,
        log_interval=log_interval,
    )

    np.savez_compressed(
        arrays_path,
        train_payout_history=np.asarray(train_res["payout_history"], dtype=np.float32),
        train_td_error_history=np.asarray(train_res["td_error_history"], dtype=np.float32),
        train_window_roi_history=np.asarray(train_res["window_roi_history"], dtype=np.float32),
        train_window_td_error_history=np.asarray(
            train_res["window_td_error_history"], dtype=np.float32
        ),
        eval_payout_history=np.asarray(eval_res["payout_history"], dtype=np.float32),
        eval_window_roi_history=np.asarray(eval_res["window_roi_history"], dtype=np.float32),
    )

    summary = {
        "deck_mode": deck_mode,
        "seed": seed,
        "hyperparameters": {
            "train_episodes": train_episodes,
            "eval_episodes": eval_episodes,
            "log_interval": log_interval,
            "learning_rate": learning_rate,
            "discount_factor": discount_factor,
            "epsilon_start": epsilon_start,
            "epsilon_min": epsilon_min,
            "epsilon_decay": epsilon_decay,
        },
        "train": {
            "roi_percent": train_res["roi_percent"],
            "final_window_roi_percent": (
                train_res["window_roi_history"][-1]
                if train_res["window_roi_history"]
                else None
            ),
            "final_td_error": train_res["final_td_error"],
            "wins": train_res["wins"],
            "losses": train_res["losses"],
            "pushes": train_res["pushes"],
            "natural_hands": train_res["natural_hands"],
            "elapsed_seconds": train_res["elapsed_seconds"],
        },
        "eval_greedy": {
            "roi_percent": eval_res["roi_percent"],
            "wins": eval_res["wins"],
            "losses": eval_res["losses"],
            "pushes": eval_res["pushes"],
            "natural_hands": eval_res["natural_hands"],
            "elapsed_seconds": eval_res["elapsed_seconds"],
        },
        "artifacts": {
            "q_table_pkl": str(q_table_path),
            "histories_npz": str(arrays_path),
        },
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    modes = ("infinite", "8_decks_shoe", "1_deck_shoe")
    seeds = (42, 123, 999)

    for mode in modes:
        for s in seeds:
            print(f"\n=== Starting experiment: {mode} | seed={s} ===")
            run_experiment(deck_mode=mode, seed=s)