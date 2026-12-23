import time
from pathlib import Path
import numpy as np

from agent import QLearningAgent
from environment import BlackjackEnv
from train import run_episode


def evaluate_agent(
    q_table_path: str | Path = "q_table_8_decks_shoe.pkl",
    num_episodes: int = 1_000_000,
    deck_mode: str = "8_decks_shoe",
    log_interval: int = 100_000,
) -> dict:
    """Evaluate a saved Q-table greedily (epsilon = 0) without updating Q."""
    resolved_path = Path(q_table_path)
    agent = QLearningAgent(epsilon_start=0.0, epsilon_min=0.0, epsilon_decay=1.0)
    agent.load_q_table(resolved_path)

    env = BlackjackEnv(deck_mode=deck_mode)

    total_payout = 0.0
    wins = 0
    losses = 0
    pushes = 0
    natural_hands = 0

    payout_history: list[float] = []
    window_roi_history: list[float] = []

    start_time = time.perf_counter()

    for episode in range(1, num_episodes + 1):
        payout, _, is_nat = run_episode(env, agent, training=False)

        total_payout += payout
        payout_history.append(payout)
        if is_nat:
            natural_hands += 1

        if payout > 0:
            wins += 1
        elif payout < 0:
            losses += 1
        else:
            pushes += 1

        if log_interval > 0 and episode % log_interval == 0:
            total_roi = (total_payout / episode) * 100.0
            window_roi = float(np.mean(payout_history[-log_interval:])) * 100.0
            window_roi_history.append(window_roi)

            print(
                f"Evaluation: {episode}/{num_episodes} | "
                f"ROI Tot: {total_roi:+.3f}% | "
                f"ROI Win: {window_roi:+.3f}% | "
                f"States in Q-table: {len(agent.q_table)}"
            )

    elapsed = time.perf_counter() - start_time
    final_roi = (total_payout / num_episodes) * 100.0

    print(
        f"\nEvaluation finished in {elapsed:.2f}s | "
        f"Final ROI (epsilon=0): {final_roi:+.3f}%"
    )
    print(
        f"Wins: {wins} | Losses: {losses} | "
        f"Pushes: {pushes} | Natural blackjacks: {natural_hands}"
    )

    return {
        "deck_mode": deck_mode,
        "num_episodes": num_episodes,
        "total_payout": total_payout,
        "roi_percent": final_roi,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "natural_hands": natural_hands,
        "payout_history": payout_history,
        "window_roi_history": window_roi_history,
        "elapsed_seconds": elapsed,
        "q_table_path": str(resolved_path),
    }


if __name__ == "__main__":
    evaluate_agent(
        q_table_path="q_table_8_decks_shoe.pkl",
        num_episodes=1_000_000,
        deck_mode="8_decks_shoe",
    )