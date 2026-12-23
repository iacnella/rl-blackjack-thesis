import pickle
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent

MODES = ("infinite", "8_decks_shoe", "1_deck_shoe")
SEEDS = (42, 123, 999)

# 200 decision states: (player_total, dealer_upcard, usable_ace)
STATES: list[tuple[int, int, bool]] = [
    (p_tot, d_card, usable_ace)
    for p_tot in range(12, 22)
    for d_card in range(1, 11)
    for usable_ace in (False, True)
]


def load_policy(qt_path: Path) -> dict[tuple[int, int, bool], int]:
    """Load a serialized Q-table and map each state to its greedy action."""
    with open(qt_path, "rb") as f:
        qt = pickle.load(f)

    return {
        st: int(np.argmax(qt.get(st, np.zeros(2, dtype=float))))
        for st in STATES
    }


def format_state(state: tuple[int, int, bool]) -> str:
    """Format a state tuple into a human-readable label."""
    p_tot, d_card, ace = state
    d_label = "A" if d_card == 1 else str(d_card)
    ace_label = "usable_ace" if ace else "no_ace"
    return f"Total={p_tot}, Dealer={d_label}, {ace_label}"


def compare_seeds_within_modes(base_dir: Path) -> None:
    """Compare greedy policies across seeds within each deck mode."""
    print("\n=== 1. POLICY COMPARISON ACROSS SEEDS WITHIN EACH MODE (200 STATES) ===")

    for mode in MODES:
        seed_pols: dict[int, dict[tuple[int, int, bool], int]] = {}
        for seed in SEEDS:
            qt_path = base_dir / mode / f"seed_{seed}" / "q_table.pkl"
            if qt_path.exists():
                seed_pols[seed] = load_policy(qt_path)

        if len(seed_pols) < 2:
            print(f"\nMode {mode}: insufficient data for seed comparison.")
            continue

        avail_seeds = list(seed_pols.keys())
        same_all = [
            st for st in STATES
            if len({seed_pols[s][st] for s in avail_seeds}) == 1
        ]
        diffs = [st for st in STATES if st not in same_all]

        pct = len(same_all) / len(STATES) * 100.0
        print(
            f"\nMode {mode} (seeds {avail_seeds}): "
            f"{len(same_all)}/{len(STATES)} states with identical action ({pct:.1f}%)"
        )

        if diffs:
            print(f"  States with differing actions ({len(diffs)}):")
            for st in diffs:
                choices = {
                    s: ("HIT" if seed_pols[s][st] == 1 else "STAY")
                    for s in avail_seeds
                }
                print(f"    - {format_state(st)} -> {choices}")


def compare_modes_by_seed(base_dir: Path) -> None:
    """Compare greedy policies across deck modes for each fixed seed."""
    print("\n=== 2. POLICY COMPARISON ACROSS MODES FOR EACH SEED (200 STATES) ===")

    for seed in SEEDS:
        mode_pols: dict[str, dict[tuple[int, int, bool], int]] = {}
        for mode in MODES:
            qt_path = base_dir / mode / f"seed_{seed}" / "q_table.pkl"
            if qt_path.exists():
                mode_pols[mode] = load_policy(qt_path)

        if len(mode_pols) < 2:
            print(f"\nSeed {seed}: insufficient data for mode comparison.")
            continue

        avail_modes = list(mode_pols.keys())
        all_same = [
            st for st in STATES
            if len({mode_pols[m][st] for m in avail_modes}) == 1
        ]
        diffs = [st for st in STATES if st not in all_same]

        pct = len(all_same) / len(STATES) * 100.0
        print(
            f"\nSeed {seed}: {len(all_same)}/{len(STATES)} states with identical action "
            f"across all modes ({pct:.1f}%)"
        )

        if diffs:
            print(f"  States with at least one differing action ({len(diffs)}):")
            for st in diffs:
                row = {
                    m: ("HIT" if mode_pols[m][st] == 1 else "STAY")
                    for m in avail_modes
                }
                print(f"    * {format_state(st)} -> {row}")


def main() -> None:
    base_dir = PROJECT_ROOT / "results"
    if not base_dir.exists():
        print("Directory 'results/' not found.")
        return

    compare_seeds_within_modes(base_dir)
    compare_modes_by_seed(base_dir)


if __name__ == "__main__":
    main()