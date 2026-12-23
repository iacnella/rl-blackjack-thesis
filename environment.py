import random

ACTION_STAY = 0
ACTION_HIT = 1

# Card values per single suit (1 = Ace, 2-9 = face value, 10 = 10/J/Q/K)
SINGLE_SUIT = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]
SINGLE_DECK = SINGLE_SUIT * 4


class BlackjackEnv:
    """Episodic Blackjack simulation environment with finite-shoe cut-card support.

    Supported deck modes:
    - ''infinite'': sampling with replacement from a stationary suit distribution.
    - ''8_decks_shoe'': 8-deck shoe reshuffled at the configured penetration threshold.
    - ''1_deck_shoe'': single-deck shoe reshuffled at the configured penetration threshold.
    """

    def __init__(
        self,
        deck_mode: str = "8_decks_shoe",
        num_decks: int = 8,
        penetration: float = 0.75,
    ) -> None:
        if deck_mode not in ("infinite", "8_decks_shoe", "1_deck_shoe"):
            raise ValueError(f"Invalid deck mode: {deck_mode}")

        self.deck_mode = deck_mode
        self.num_decks = 1 if deck_mode == "1_deck_shoe" else num_decks
        self.total_cards = 52 * self.num_decks
        self.cut_card_threshold = int(self.total_cards * (1.0 - penetration))

        self.shoe: list[int] = []
        self.player_hand: list[int] = []
        self.dealer_hand: list[int] = []

        if self.deck_mode != "infinite":
            self._shuffle_shoe()

    def _shuffle_shoe(self) -> None:
        self.shoe = SINGLE_DECK * self.num_decks
        random.shuffle(self.shoe)

    def _draw_card(self) -> int:
        if self.deck_mode == "infinite":
            return random.choice(SINGLE_SUIT)
        return self.shoe.pop()

    def _draw_hand(self) -> list[int]:
        return [self._draw_card(), self._draw_card()]

    @staticmethod
    def _usable_ace(hand: list[int]) -> bool:
        return (1 in hand) and (sum(hand) + 10 <= 21)

    @classmethod
    def _sum_hand(cls, hand: list[int]) -> int:
        if cls._usable_ace(hand):
            return sum(hand) + 10
        return sum(hand)

    @classmethod
    def _is_bust(cls, hand: list[int]) -> bool:
        return cls._sum_hand(hand) > 21

    @classmethod
    def _is_natural(cls, hand: list[int]) -> bool:
        return len(hand) == 2 and cls._sum_hand(hand) == 21

    def _get_obs(self) -> tuple[int, int, bool]:
        return (
            self._sum_hand(self.player_hand),
            self.dealer_hand[0],
            self._usable_ace(self.player_hand),
        )

    def reset(self) -> tuple[int, int, bool]:
        """Reset the environment for a new hand and auto-draw totals below 12."""
        if (
            self.deck_mode in ("8_decks_shoe", "1_deck_shoe")
            and len(self.shoe) <= self.cut_card_threshold
        ):
            self._shuffle_shoe()

        self.dealer_hand = self._draw_hand()
        self.player_hand = self._draw_hand()

        # Restrict decision states to totals in [12, 21] where hitting carries bust risk.
        while self._sum_hand(self.player_hand) < 12:
            self.player_hand.append(self._draw_card())

        return self._get_obs()

    def is_natural_blackjack(self) -> tuple[bool, float]:
        """Check for initial natural Blackjack before entering the decision loop."""
        p_nat = self._is_natural(self.player_hand)
        d_nat = self._is_natural(self.dealer_hand)

        if p_nat and d_nat:
            return True, 0.0
        if p_nat:
            return True, 1.5
        if d_nat:
            return True, -1.0
        return False, 0.0

    def step(self, action: int) -> tuple[tuple[int, int, bool], float, bool]:
        """Advance the episode given a player action (STAY or HIT)."""
        if action not in (ACTION_STAY, ACTION_HIT):
            raise ValueError(f"Invalid action: {action}")

        if action == ACTION_HIT:
            self.player_hand.append(self._draw_card())
            if self._is_bust(self.player_hand):
                return self._get_obs(), -1.0, True
            return self._get_obs(), 0.0, False

        # Dealer stands on all 17s, including soft 17.
        while self._sum_hand(self.dealer_hand) < 17:
            self.dealer_hand.append(self._draw_card())

        player_score = self._sum_hand(self.player_hand)
        dealer_score = self._sum_hand(self.dealer_hand)

        if self._is_bust(self.dealer_hand) or player_score > dealer_score:
            reward = 1.0
        elif player_score < dealer_score:
            reward = -1.0
        else:
            reward = 0.0

        return self._get_obs(), reward, True


if __name__ == "__main__":
    env = BlackjackEnv(deck_mode="8_decks_shoe")
    print(f"Environment test - Mode: {env.deck_mode} ({len(env.shoe)} cards)")

    for i in range(1, 4):
        prev_len = len(env.shoe)
        state = env.reset()
        if env.deck_mode != "infinite" and len(env.shoe) > prev_len:
            print("[Shoe reshuffled: cut-card threshold reached]")

        print(f"\n--- Hand {i} (Cards remaining in shoe: {len(env.shoe)}) ---")
        print(f"Player hand: {env.player_hand} -> State S = {state}")
        print(f"Dealer upcard: [{env.dealer_hand[0]}, ?]")

        is_nat, nat_reward = env.is_natural_blackjack()
        if is_nat:
            print(f"Natural Blackjack! Dealer hand: {env.dealer_hand}")
            print(f"Outcome: R = {nat_reward:+.1f}")
            continue

        done = False
        reward = 0.0
        while not done:
            choice = input("Choose action (0 = Stay, 1 = Hit): ").strip()
            if choice not in ("0", "1"):
                print("Invalid input: please enter 0 or 1.")
                continue

            act = int(choice)
            state, reward, done = env.step(act)

            if act == ACTION_HIT:
                last_card = env.player_hand[-1]
                player_total = env._sum_hand(env.player_hand)
                print(
                    f"Drew [{last_card}] -> Hand: {env.player_hand} "
                    f"(Total: {player_total})"
                )
                if env._is_bust(env.player_hand):
                    print(f"Bust! (Total {player_total} > 21)")
                else:
                    print(f"Next state S' = {state}")

        print(
            f"End of hand.\n"
            f"Dealer hand: {env.dealer_hand} (Total: {env._sum_hand(env.dealer_hand)})\n"
            f"Player hand: {env.player_hand} (Total: {env._sum_hand(env.player_hand)})\n"
            f"Reward R = {reward:+.1f}"
        )