import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent


def plot_policy_heatmap(
    q_table_path: Path,
    out_path: Path,
    title_prefix: str = "Learned Policy (8_decks_shoe, seed_999)",
) -> None:
    """Plot 10x10 greedy policy heatmaps for hard and soft hands."""
    if not q_table_path.exists():
        print(f"Q-table file not found: {q_table_path}")
        return

    with open(q_table_path, "rb") as f:
        q_table = pickle.load(f)

    player_totals = list(range(12, 22))
    dealer_cards = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    fig.suptitle(
        f"{title_prefix} — 1 = HIT, 0 = STAY",
        fontsize=12.5,
        fontweight="bold",
    )

    configs = [
        (axes[0], False, "No usable ace"),
        (axes[1], True, "Usable ace"),
    ]
    im = None

    for ax, usable_ace, subtitle in configs:
        grid = np.zeros((len(player_totals), len(dealer_cards)), dtype=int)
        for i, p_tot in enumerate(player_totals):
            for j, d_card in enumerate(dealer_cards):
                vals = q_table.get((p_tot, d_card, usable_ace))
                if vals is not None:
                    grid[i, j] = int(np.argmax(vals))

        im = ax.imshow(grid, cmap="coolwarm", vmin=0, vmax=1, aspect="auto")
        ax.set_title(subtitle, fontsize=11, fontweight="bold")
        ax.set_xlabel("Dealer upcard (1 = A, 2-10)")
        ax.set_ylabel("Player total")
        ax.set_xticks(np.arange(len(dealer_cards)))
        ax.set_xticklabels(["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"])
        ax.set_yticks(np.arange(len(player_totals)))
        ax.set_yticklabels(["12", "13", "14", "15", "16", "17", "18", "19", "20", "21"])

        for i in range(len(player_totals)):
            for j in range(len(dealer_cards)):
                label = "H" if grid[i, j] == 1 else "S"
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=9,
                    fontweight="bold",
                )

    if im is not None:
        fig.colorbar(
            im,
            ax=axes,
            fraction=0.025,
            pad=0.04,
            ticks=[0, 1],
            label="Action (0=STAY, 1=HIT)",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def main() -> None:
    results_dir = PROJECT_ROOT / "results"
    out_dir = results_dir / "plots"
    q_table_path = results_dir / "8_decks_shoe" / "seed_999" / "q_table.pkl"
    out_path = out_dir / "policy_heatmap_shoe_seed999.png"

    plot_policy_heatmap(
        q_table_path,
        out_path,
        title_prefix="Learned Policy (8_decks_shoe, seed_999)",
    )
    print(f"Policy heatmap saved to: {out_path}")


if __name__ == "__main__":
    main()