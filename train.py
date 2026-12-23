import time
from pathlib import Path
import numpy as np

from agent import QLearningAgent
from environment import BlackjackEnv


def run_episode(
    env: BlackjackEnv,
    agent: QLearningAgent,
    training: bool = True,
) -> tuple[float, float, bool]:
    """Execute a single Blackjack episode.

    Returns ''(payout, mean_td_error, is_natural_blackjack)''. Natural
    blackjacks settle immediately before decision-making and do not update Q.
    """
    state = env.reset()

    is_nat, nat_reward = env.is_natural_blackjack()
    if is_nat:
        return nat_reward, 0.0, True

    done = False
    td_errors: list[float] = []
    final_reward = 0.0

    while not done:
        action = agent.get_action(state, training=training)
        next_state, reward, done = env.step(action)

        if training:
            error = agent.update(state, action, reward, next_state, done)
            td_errors.append(error)

        state = next_state
        final_reward = reward

    if training:
        agent.decay_epsilon()

    mean_td_error = float(np.mean(td_errors)) if td_errors else 0.0
    return final_reward, mean_td_error, False


def train_agent(
    num_episodes: int = 1_000_000,
    deck_mode: str = "8_decks_shoe",
    learning_rate: float = 0.01,
    discount_factor: float = 1.0,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.99999,
    q_table_path: str | Path = "q_table_8_decks_shoe.pkl",
    log_interval: int = 100_000,
) -> dict:
    """Train a Q-Learning agent over ''num_episodes'' hands and save the Q-table."""
    env = BlackjackEnv(deck_mode=deck_mode)
    agent = QLearningAgent(
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
    )

    total_payout = 0.0
    wins = 0
    losses = 0
    pushes = 0
    natural_hands = 0

    payout_history: list[float] = []
    td_error_history: list[float] = []
    window_roi_history: list[float] = []
    window_td_error_history: list[float] = []

    last_td_idx = 0
    start_time = time.perf_counter()

    for episode in range(1, num_episodes + 1):
        payout, mean_td_err, is_nat = run_episode(env, agent, training=True)

        total_payout += payout
        payout_history.append(payout)
        if not is_nat:
            td_error_history.append(mean_td_err)
        else:
            natural_hands += 1

        if payout > 0:
            wins += 1
        elif payout < 0:
            losses += 1
        else:
            pushes += 1

        if episode % log_interval == 0:
            total_roi = (total_payout / episode) * 100.0
            window_roi = float(np.mean(payout_history[-log_interval:])) * 100.0

            total_td_error = float(np.mean(td_error_history)) if td_error_history else 0.0
            window_td_slice = td_error_history[last_td_idx:]
            window_td_error = float(np.mean(window_td_slice)) if window_td_slice else 0.0
            last_td_idx = len(td_error_history)

            window_roi_history.append(window_roi)
            window_td_error_history.append(window_td_error)

            print(
                f"Hands: {episode}/{num_episodes} | "
                f"ROI Tot: {total_roi:+.3f}% | "
                f"ROI Win: {window_roi:+.3f}% | "
                f"TD Tot: {total_td_error:.4f} | "
                f"TD Win: {window_td_error:.4f} | "
                f"Epsilon: {agent.epsilon:.4f} | "
                f"States: {len(agent.q_table)}"
            )

    elapsed = time.perf_counter() - start_time
    q_table_path = Path(q_table_path)
    q_table_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save_q_table(q_table_path)

    final_roi = (total_payout / num_episodes) * 100.0
    final_td_error = float(np.mean(td_error_history)) if td_error_history else 0.0
    print(
        f"\nTraining finished in {elapsed:.2f}s | "
        f"Final ROI: {final_roi:+.3f}% | "
        f"Mean TD-Error: {final_td_error:.4f}"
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
        "final_td_error": final_td_error,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "natural_hands": natural_hands,
        "payout_history": payout_history,
        "td_error_history": td_error_history,
        "window_roi_history": window_roi_history,
        "window_td_error_history": window_td_error_history,
        "elapsed_seconds": elapsed,
        "q_table_path": str(q_table_path),
    }


if __name__ == "__main__":
    train_agent(
        num_episodes=1_000_000,
        deck_mode="8_decks_shoe",
        q_table_path="q_table_8_decks_shoe.pkl",
    )