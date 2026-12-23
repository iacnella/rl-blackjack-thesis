import json
import random
import time
from pathlib import Path
import numpy as np

from agent import QLearningAgent
from environment import BlackjackEnv

PROJECT_ROOT = Path(__file__).resolve().parent

# 200 decision states: (player_total, dealer_upcard, usable_ace)
ALL_STATES: list[tuple[int, int, bool]] = [
    (p_tot, d_card, usable_ace)
    for p_tot in range(12, 22)
    for d_card in range(1, 11)
    for usable_ace in (False, True)
]


def basic_strategy_action(state: tuple[int, int, bool]) -> int:
    """Return reduced Basic Strategy action (1=HIT, 0=STAY) for 8-deck S17."""
    p_tot, dealer_up, usable_ace = state

    if usable_ace:
        if p_tot <= 17:
            return 1
        if p_tot == 18:
            return 1 if dealer_up in (9, 10, 1) else 0
        return 0

    if p_tot <= 11:
        return 1
    if p_tot == 12:
        return 0 if dealer_up in (4, 5, 6) else 1
    if 13 <= p_tot <= 16:
        return 0 if dealer_up in (2, 3, 4, 5, 6) else 1
    return 0


BS_POLICY: dict[tuple[int, int, bool], int] = {
    st: basic_strategy_action(st) for st in ALL_STATES
}


class SarsaAgent(QLearningAgent):
    """On-policy TD(0) SARSA variant extending ''QLearningAgent''."""

    def update_on_policy(
        self,
        state: tuple[int, int, bool],
        action: int,
        reward: float,
        next_state: tuple[int, int, bool],
        next_action: int | None,
        done: bool,
    ) -> float:
        """Apply the SARSA TD(0) update and return ''|TD-error|''."""
        current_q = self.q_table[state][action]
        future_q = (
            0.0
            if (done or next_action is None)
            else float(self.q_table[next_state][next_action])
        )

        target = reward + (self.gamma * future_q)
        td_error = target - current_q
        self.q_table[state][action] = current_q + (self.lr * td_error)
        return abs(td_error)


def set_seed(seed: int) -> None:
    """Set random and NumPy seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)


def run_single_episode(
    env: BlackjackEnv,
    agent: QLearningAgent,
    training: bool = True,
    is_sarsa: bool = False,
) -> tuple[float, float, bool]:
    """Execute one episode for either Q-Learning or SARSA."""
    state = env.reset()

    is_nat, nat_reward = env.is_natural_blackjack()
    if is_nat:
        return nat_reward, 0.0, True

    done = False
    final_reward = 0.0
    td_errors: list[float] = []
    action = agent.get_action(state, training=training)

    while not done:
        next_state, reward, done = env.step(action)

        if done:
            if training:
                if is_sarsa and isinstance(agent, SarsaAgent):
                    err = agent.update_on_policy(
                        state, action, reward, next_state, None, done=True
                    )
                else:
                    err = agent.update(state, action, reward, next_state, done=True)
                td_errors.append(err)
            final_reward = reward
        else:
            next_action = agent.get_action(next_state, training=training)
            if training:
                if is_sarsa and isinstance(agent, SarsaAgent):
                    err = agent.update_on_policy(
                        state, action, reward, next_state, next_action, done=False
                    )
                else:
                    err = agent.update(state, action, reward, next_state, done=False)
                td_errors.append(err)
            state = next_state
            action = next_action

    if training:
        agent.decay_epsilon()

    mean_td = float(np.mean(td_errors)) if td_errors else 0.0
    return final_reward, mean_td, False


def evaluate_checkpoint(
    agent: QLearningAgent,
    deck_mode: str = "8_decks_shoe",
    eval_episodes: int = 250_000,
    eval_seed: int = 777,
) -> tuple[float, float, list[str]]:
    """Evaluate greedy ROI and Basic Strategy agreement across all 200 states."""
    set_seed(eval_seed)
    eval_env = BlackjackEnv(deck_mode=deck_mode)

    total_payout = sum(
        run_single_episode(eval_env, agent, training=False, is_sarsa=False)[0]
        for _ in range(eval_episodes)
    )
    eval_roi = (total_payout / eval_episodes) * 100.0

    mismatches: list[str] = []
    for st in ALL_STATES:
        greedy_act = int(np.argmax(agent.q_table[st]))
        if greedy_act != BS_POLICY[st]:
            p_tot, d_card, ace = st
            d_label = "A" if d_card == 1 else str(d_card)
            ace_label = "Soft" if ace else "Hard"
            ag_str = "H" if greedy_act == 1 else "S"
            bs_str = "H" if BS_POLICY[st] == 1 else "S"
            mismatches.append(
                f"{ace_label} {p_tot} vs {d_label} (agent={ag_str}, BS={bs_str})"
            )

    match_pct = ((len(ALL_STATES) - len(mismatches)) / len(ALL_STATES)) * 100.0
    return eval_roi, match_pct, mismatches


def run_learning_curve(
    algorithm: str,
    seed: int,
    checkpoints: tuple[int, ...],
    deck_mode: str = "8_decks_shoe",
    eval_episodes: int = 250_000,
) -> dict[str, dict]:
    """Train up to the max checkpoint and log window + greedy evaluation metrics."""
    set_seed(seed)
    env = BlackjackEnv(deck_mode=deck_mode)

    is_sarsa = algorithm == "SARSA"
    agent: QLearningAgent = SarsaAgent() if is_sarsa else QLearningAgent()

    checkpoint_set = set(checkpoints)
    max_episodes = max(checkpoints)

    window_payout = 0.0
    window_count = 0
    window_td_sum = 0.0
    window_non_nat_count = 0
    history: dict[str, dict] = {}

    for episode in range(1, max_episodes + 1):
        payout, mean_td, is_nat = run_single_episode(
            env, agent, training=True, is_sarsa=is_sarsa
        )
        window_payout += payout
        window_count += 1
        if not is_nat:
            window_td_sum += mean_td
            window_non_nat_count += 1

        if episode in checkpoint_set:
            window_train_roi = (window_payout / window_count) * 100.0
            window_mean_td = (
                window_td_sum / window_non_nat_count
                if window_non_nat_count > 0
                else 0.0
            )
            eval_roi, bs_match_pct, mismatches = evaluate_checkpoint(
                agent=agent,
                deck_mode=deck_mode,
                eval_episodes=eval_episodes,
            )

            history[str(episode)] = {
                "epsilon": round(agent.epsilon, 5),
                "window_train_roi_percent": round(window_train_roi, 3),
                "window_mean_td_error": round(window_mean_td, 5),
                "greedy_eval_roi_percent": round(eval_roi, 3),
                "bs_agreement_percent": round(bs_match_pct, 2),
                "num_mismatches": len(mismatches),
                "mismatches": mismatches if episode in (1_000_000, 5_000_000) else [],
            }

            window_payout = 0.0
            window_count = 0
            window_td_sum = 0.0
            window_non_nat_count = 0

    return history


def main() -> None:
    checkpoints = (
        1_000,
        5_000,
        10_000,
        25_000,
        50_000,
        100_000,
        250_000,
        500_000,
        1_000_000,
        2_500_000,
        5_000_000,
    )
    seeds = (42, 123, 999)
    deck_mode = "8_decks_shoe"

    out_dir = PROJECT_ROOT / "results" / "learning_curve_5m"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_5m.json"

    results: dict[str, object] = {
        "deck_mode": deck_mode,
        "checkpoints": list(checkpoints),
        "seeds": list(seeds),
        "Q_Learning": {},
        "SARSA": {},
    }

    start_time = time.perf_counter()

    for seed in seeds:
        print(f"\n=== 5M study ({deck_mode}) | seed={seed} ===")
        results["Q_Learning"][f"seed_{seed}"] = run_learning_curve(
            "Q_Learning", seed, checkpoints, deck_mode
        )
        results["SARSA"][f"seed_{seed}"] = run_learning_curve(
            "SARSA", seed, checkpoints, deck_mode
        )

        for cp in (1_000, 10_000, 50_000, 100_000, 1_000_000, 5_000_000):
            q_info = results["Q_Learning"][f"seed_{seed}"][str(cp)]
            s_info = results["SARSA"][f"seed_{seed}"][str(cp)]
            print(
                f"  @{cp:>9,d} | Q-L: BS={q_info['bs_agreement_percent']:5.1f}% "
                f"(EvalROI={q_info['greedy_eval_roi_percent']:+.2f}%, "
                f"TD={q_info['window_mean_td_error']:.4f}) | "
                f"SARSA: BS={s_info['bs_agreement_percent']:5.1f}% "
                f"(EvalROI={s_info['greedy_eval_roi_percent']:+.2f}%, "
                f"TD={s_info['window_mean_td_error']:.4f})"
            )

    results["elapsed_seconds"] = round(time.perf_counter() - start_time, 2)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSummary saved to: {summary_path} ({results['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()