import pickle
import random
from collections import defaultdict
from pathlib import Path
import numpy as np


class QLearningAgent:
    """Tabular off-policy TD(0) Q-Learning agent for discrete Blackjack states.

    Maps each state tuple ''(player_total, dealer_upcard, usable_ace)'' to a
    2-element NumPy array ''[Q(s, STAY), Q(s, HIT)]'' using lazy initialization.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        discount_factor: float = 1.0,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.99999,
    ) -> None:
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table: defaultdict[tuple[int, int, bool], np.ndarray] = defaultdict(
            self._init_q_values
        )

    @staticmethod
    def _init_q_values() -> np.ndarray:
        return np.zeros(2, dtype=float)

    def get_action(self, state: tuple[int, int, bool], training: bool = True) -> int:
        """Select an action using epsilon-greedy exploration or greedy exploitation."""
        if training and random.random() < self.epsilon:
            return random.choice([0, 1])

        q_values = self.q_table[state]

        # Break ties uniformly at random to avoid index-order bias.
        if q_values[0] == q_values[1]:
            return random.choice([0, 1])

        return int(np.argmax(q_values))

    def update(
        self,
        state: tuple[int, int, bool],
        action: int,
        reward: float,
        next_state: tuple[int, int, bool],
        done: bool,
    ) -> float:
        """Apply the Q-Learning TD(0) update and return ''|TD-error|''."""
        current_q = self.q_table[state][action]
        max_future_q = 0.0 if done else float(np.max(self.q_table[next_state]))

        target = reward + (self.gamma * max_future_q)
        td_error = target - current_q

        self.q_table[state][action] = current_q + (self.lr * td_error)
        return abs(td_error)

    def decay_epsilon(self) -> None:
        """Decay exploration rate multiplicatively down to ''epsilon_min''."""
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save_q_table(self, filepath: str | Path = "q_table.pkl") -> None:
        """Serialize the Q-table to disk as a plain dictionary."""
        with open(filepath, "wb") as f:
            pickle.dump(dict(self.q_table), f)

    def load_q_table(self, filepath: str | Path = "q_table.pkl") -> None:
        """Load a serialized Q-table from disk into a lazy defaultdict."""
        with open(filepath, "rb") as f:
            loaded_dict = pickle.load(f)
            self.q_table = defaultdict(self._init_q_values, loaded_dict)


if __name__ == "__main__":
    agent = QLearningAgent(learning_rate=0.1, discount_factor=1.0)

    s_16_10 = (16, 10, False)
    s_20_10 = (20, 10, False)

    agent.update(state=s_16_10, action=1, reward=-1.0, next_state=(26, 10, False), done=True)
    print(f"Test 1 (Bust from 16)       -> Q[(16, 10), HIT]  = {agent.q_table[s_16_10][1]:+.2f} (expected: -0.10)")

    agent.update(state=s_20_10, action=0, reward=1.0, next_state=s_20_10, done=True)
    print(f"Test 2 (Win on 20)          -> Q[(20, 10), STAY] = {agent.q_table[s_20_10][0]:+.2f} (expected: +0.10)")

    agent.update(state=s_16_10, action=1, reward=0.0, next_state=s_20_10, done=False)
    print(f"Test 3 (Transition to 20)   -> Q[(16, 10), HIT]  = {agent.q_table[s_16_10][1]:+.2f} (expected: -0.08)")