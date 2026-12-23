import json
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from compare_5m import ALL_STATES, BS_POLICY

PROJECT_ROOT = Path(__file__).resolve().parent

MODES = ("infinite", "8_decks_shoe", "1_deck_shoe")
SEEDS = (42, 123, 999)


def analyze_basic_strategy_across_modes(results_dir: Path, plots_dir: Path) -> None:
    """Compare 1M Q-tables against reduced Basic Strategy and save heatmaps."""
    player_totals = list(range(12, 22))
    dealer_cards = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    bs_grid_no_ace = np.zeros((10, 10), dtype=int)
    bs_grid_ace = np.zeros((10, 10), dtype=int)
    for i, p_tot in enumerate(player_totals):
        for j, d_card in enumerate(dealer_cards):
            bs_grid_no_ace[i, j] = BS_POLICY[(p_tot, d_card, False)]
            bs_grid_ace[i, j] = BS_POLICY[(p_tot, d_card, True)]

    bs_summary: dict[str, dict] = {}

    for mode in MODES:
        seed_agreements: list[float] = []
        per_seed_dict: dict[str, float] = {}

        matches_no_ace = np.zeros((10, 10), dtype=int)
        matches_ace = np.zeros((10, 10), dtype=int)

        for seed in SEEDS:
            qt_path = results_dir / mode / f"seed_{seed}" / "q_table.pkl"
            if not qt_path.exists():
                continue

            with open(qt_path, "rb") as f:
                qt = pickle.load(f)

            correct_states = 0
            for i, p_tot in enumerate(player_totals):
                for j, d_card in enumerate(dealer_cards):
                    act_no = int(np.argmax(qt.get((p_tot, d_card, False), np.zeros(2))))
                    if act_no == bs_grid_no_ace[i, j]:
                        matches_no_ace[i, j] += 1
                        correct_states += 1

                    act_yes = int(np.argmax(qt.get((p_tot, d_card, True), np.zeros(2))))
                    if act_yes == bs_grid_ace[i, j]:
                        matches_ace[i, j] += 1
                        correct_states += 1

            pct = (correct_states / len(ALL_STATES)) * 100.0
            seed_agreements.append(pct)
            per_seed_dict[f"seed_{seed}"] = round(pct, 2)

        if not seed_agreements:
            continue

        mean_pct = float(np.mean(seed_agreements))
        std_pct = float(np.std(seed_agreements))
        bs_summary[mode] = {
            "per_seed_percent": per_seed_dict,
            "mean_percent": round(mean_pct, 2),
            "std_percent": round(std_pct, 2),
        }

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)
        fig.suptitle(
            f"Learned Policy vs Basic Strategy ({mode}) — "
            f"Mean Agreement: {mean_pct:.1f}%",
            fontsize=12.5,
            fontweight="bold",
        )

        configs = [
            (axes[0], matches_no_ace, bs_grid_no_ace, "No usable ace"),
            (axes[1], matches_ace, bs_grid_ace, "Usable ace"),
        ]
        im = None

        for ax, count_grid, ref_grid, subtitle in configs:
            im = ax.imshow(
                count_grid,
                cmap="YlGn",
                vmin=0,
                vmax=len(seed_agreements),
                aspect="auto",
            )
            ax.set_title(subtitle, fontsize=11, fontweight="bold")
            ax.set_xlabel("Dealer upcard (1 = A, 2-10)")
            ax.set_ylabel("Player total")
            ax.set_xticks(np.arange(10))
            ax.set_xticklabels(["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"])
            ax.set_yticks(np.arange(10))
            ax.set_yticklabels([str(p) for p in player_totals])

            for i in range(10):
                for j in range(10):
                    bs_letter = "H" if ref_grid[i, j] == 1 else "S"
                    ax.text(
                        j,
                        i,
                        f"{bs_letter}\n({count_grid[i, j]}/{len(seed_agreements)})",
                        ha="center",
                        va="center",
                        color="black",
                        fontsize=8.5,
                        fontweight="bold",
                    )

        if im is not None:
            fig.colorbar(
                im,
                ax=axes,
                fraction=0.025,
                pad=0.04,
                ticks=list(range(len(seed_agreements) + 1)),
                label="Seeds agreeing with Basic Strategy",
            )

        out_plot = plots_dir / f"bs_comparison_{mode}.png"
        plt.savefig(out_plot, dpi=220)
        plt.close()

    bs_out_dir = results_dir / "basic_strategy_comparison"
    bs_out_dir.mkdir(parents=True, exist_ok=True)
    summary_out = bs_out_dir / "bs_agreement_summary.json"
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(bs_summary, f, indent=2)

    print(f"Basic Strategy agreement summary saved to: {summary_out}")


def plot_learning_curve_5m(results_dir: Path, plots_dir: Path) -> None:
    """Plot the 4-panel Q-Learning vs SARSA comparison up to 5M episodes."""
    summary_path = results_dir / "learning_curve_5m" / "summary_5m.json"
    if not summary_path.exists():
        print(f"File not found: {summary_path} (run compare_5m.py first)")
        return

    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    checkpoints = data["checkpoints"]
    seed_keys = [f"seed_{s}" for s in data["seeds"]]

    def compute_stats(algo: str, field: str) -> tuple[np.ndarray, np.ndarray]:
        means = []
        stds = []
        for cp in checkpoints:
            vals = [data[algo][sk][str(cp)][field] for sk in seed_keys]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)))
        return np.array(means), np.array(stds)

    q_bs_m, q_bs_s = compute_stats("Q_Learning", "bs_agreement_percent")
    s_bs_m, s_bs_s = compute_stats("SARSA", "bs_agreement_percent")

    q_roi_m, q_roi_s = compute_stats("Q_Learning", "greedy_eval_roi_percent")
    s_roi_m, s_roi_s = compute_stats("SARSA", "greedy_eval_roi_percent")

    q_troi_m, q_troi_s = compute_stats("Q_Learning", "window_train_roi_percent")
    s_troi_m, s_troi_s = compute_stats("SARSA", "window_train_roi_percent")

    q_td_m, q_td_s = compute_stats("Q_Learning", "window_mean_td_error")
    s_td_m, s_td_s = compute_stats("SARSA", "window_mean_td_error")

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), constrained_layout=True)
    fig.suptitle(
        "Q-Learning (off-policy) vs SARSA (on-policy) "
        "from 1k to 5M Episodes (8_decks_shoe)",
        fontsize=13,
        fontweight="bold",
    )

    panels = [
        (
            axes[0, 0],
            (q_bs_m, q_bs_s),
            (s_bs_m, s_bs_s),
            "Basic Strategy Agreement (% over 200 states)",
            "Basic Strategy Agreement (%)",
            (55, 100),
        ),
        (
            axes[0, 1],
            (q_roi_m, q_roi_s),
            (s_roi_m, s_roi_s),
            "Mean Greedy Evaluation ROI (epsilon = 0)",
            "Eval ROI (%)",
            None,
        ),
        (
            axes[1, 0],
            (q_troi_m, q_troi_s),
            (s_troi_m, s_troi_s),
            "Mean Training Window ROI (epsilon-greedy)",
            "Train Window ROI (%)",
            None,
        ),
        (
            axes[1, 1],
            (q_td_m, q_td_s),
            (s_td_m, s_td_s),
            "Mean Training Window |TD-Error|",
            "Mean |TD-Error|",
            None,
        ),
    ]

    for ax, (q_m, q_s), (s_m, s_s), title, ylabel, ylim in panels:
        ax.plot(
            checkpoints,
            q_m,
            marker="o",
            linewidth=2,
            color="#1f77b4",
            label="Q-Learning (off-policy)",
        )
        ax.fill_between(
            checkpoints, q_m - q_s, q_m + q_s, color="#1f77b4", alpha=0.16
        )
        ax.plot(
            checkpoints,
            s_m,
            marker="s",
            linewidth=2,
            color="#d95f02",
            label="SARSA (on-policy)",
        )
        ax.fill_between(
            checkpoints, s_m - s_s, s_m + s_s, color="#d95f02", alpha=0.16
        )
        ax.axvline(
            1_000_000,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label="Main budget (1M)",
        )
        ax.set_xscale("log")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training episodes (log scale)")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)

    out_plot = plots_dir / "learning_curve_q_vs_sarsa_5m.png"
    plt.savefig(out_plot, dpi=220)
    plt.close()
    print(f"5M learning curve plot saved to: {out_plot}")


def main() -> None:
    results_dir = PROJECT_ROOT / "results"
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    analyze_basic_strategy_across_modes(results_dir, plots_dir)
    plot_learning_curve_5m(results_dir, plots_dir)


if __name__ == "__main__":
    main()