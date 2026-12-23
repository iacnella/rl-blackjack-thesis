import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent

MODES = ("infinite", "8_decks_shoe", "1_deck_shoe")
SEEDS = (42, 123, 999)

PALETTE = {
    "infinite": "#1f77b4",
    "8_decks_shoe": "#2ca02c",
    "1_deck_shoe": "#ff7f0e",
}


def load_all_runs(results_dir: str | Path = "results") -> list[dict]:
    """Load ''summary.json'' and ''histories.npz'' for all available runs."""
    runs: list[dict] = []
    base = Path(results_dir)
    for mode in MODES:
        for seed in SEEDS:
            run_dir = base / mode / f"seed_{seed}"
            summary_path = run_dir / "summary.json"
            hist_path = run_dir / "histories.npz"
            if not summary_path.exists() or not hist_path.exists():
                continue

            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)

            with np.load(hist_path) as data:
                histories = {k: data[k] for k in data.files}

            runs.append({"summary": summary, "histories": histories})
    return runs


def plot_eval_roi_windows(runs: list[dict], out_path: Path) -> None:
    """Plot mean cumulative evaluation ROI every 100k hands per deck mode."""
    plt.figure(figsize=(9.5, 5.2))

    for mode in MODES:
        cum_curves = []
        for r in runs:
            if (
                r["summary"]["deck_mode"] == mode
                and "eval_payout_history" in r["histories"]
            ):
                payouts = r["histories"]["eval_payout_history"]
                checkpoints = np.arange(100_000, len(payouts) + 1, 100_000)
                cum_sums = np.cumsum(payouts)[checkpoints - 1]
                cum_curves.append((cum_sums / checkpoints) * 100.0)

        if not cum_curves:
            continue

        mean_curve = np.mean(cum_curves, axis=0)
        x_vals = np.arange(1, len(mean_curve) + 1) * 100_000
        plt.plot(
            x_vals,
            mean_curve,
            marker="o",
            linewidth=2,
            color=PALETTE.get(mode),
            label=mode,
        )

    plt.title(
        "Cumulative Evaluation ROI Trajectory (epsilon=0)",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Evaluated hands")
    plt.ylabel("Cumulative ROI (%)")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(frameon=True, facecolor="white", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_train_vs_eval_bars(runs: list[dict], out_path: Path) -> None:
    """Compare mean training and greedy evaluation ROI across seeds."""
    train_means: list[float] = []
    train_stds: list[float] = []
    eval_means: list[float] = []
    eval_stds: list[float] = []
    valid_modes: list[str] = []

    for mode in MODES:
        mode_runs = [r for r in runs if r["summary"]["deck_mode"] == mode]
        if not mode_runs:
            continue

        t_vals = [r["summary"]["train"]["roi_percent"] for r in mode_runs]
        e_vals = [r["summary"]["eval_greedy"]["roi_percent"] for r in mode_runs]

        valid_modes.append(mode)
        train_means.append(float(np.mean(t_vals)))
        train_stds.append(float(np.std(t_vals)))
        eval_means.append(float(np.mean(e_vals)))
        eval_stds.append(float(np.std(e_vals)))

    x = np.arange(len(valid_modes))
    width = 0.35

    plt.figure(figsize=(8.8, 5.2))
    plt.bar(
        x - width / 2,
        train_means,
        width,
        yerr=train_stds,
        capsize=4,
        color="#4c78a8",
        edgecolor="white",
        label="Training",
    )
    plt.bar(
        x + width / 2,
        eval_means,
        width,
        yerr=eval_stds,
        capsize=4,
        color="#f58518",
        edgecolor="white",
        label="Evaluation (epsilon=0)",
    )

    plt.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    plt.title(
        "Mean ROI Comparison: Training vs Evaluation (mean ± std across seeds)",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Shoe mode")
    plt.ylabel("ROI (%)")
    plt.xticks(x, valid_modes)
    plt.grid(True, axis="y", linestyle="--", alpha=0.35)
    plt.legend(frameon=True, facecolor="white", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_outcomes_pie_grid(runs: list[dict], out_path: Path) -> None:
    """Plot a pie-chart grid of evaluation outcomes per deck mode."""
    colors = ["#2e8b57", "#d95f02", "#7570b3"]
    labels = ["Wins", "Losses", "Pushes"]

    fig, axes = plt.subplots(1, len(MODES), figsize=(15, 5))
    fig.suptitle(
        "Evaluation Outcome Distribution (epsilon=0) by Mode",
        fontsize=13,
        fontweight="bold",
    )

    for ax, mode in zip(axes, MODES):
        mode_runs = [r for r in runs if r["summary"]["deck_mode"] == mode]
        if not mode_runs:
            ax.set_visible(False)
            continue

        wins = sum(r["summary"]["eval_greedy"]["wins"] for r in mode_runs)
        losses = sum(r["summary"]["eval_greedy"]["losses"] for r in mode_runs)
        pushes = sum(r["summary"]["eval_greedy"]["pushes"] for r in mode_runs)

        ax.pie(
            [wins, losses, pushes],
            labels=labels,
            colors=colors,
            autopct="%1.2f%%",
            startangle=140,
            wedgeprops={"edgecolor": "white", "linewidth": 1.2},
            textprops={"fontsize": 10},
        )
        ax.set_title(mode, fontsize=11, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_td_error_and_zoom(
    runs: list[dict], out_path: Path, zoom_hands: int = 100_000
) -> None:
    """Plot full-training TD-error windows and a smoothed zoom on early hands."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "TD-Error Dynamics During Training", fontsize=13, fontweight="bold"
    )

    for mode in MODES:
        mode_runs = [r for r in runs if r["summary"]["deck_mode"] == mode]
        if not mode_runs:
            continue

        td_windows = [
            r["histories"]["train_window_td_error_history"]
            for r in mode_runs
            if "train_window_td_error_history" in r["histories"]
        ]
        td_raw_list = [
            r["histories"]["train_td_error_history"][:zoom_hands]
            for r in mode_runs
            if "train_td_error_history" in r["histories"]
        ]

        if td_windows:
            mean_win = np.mean(td_windows, axis=0)
            x_win = np.arange(1, len(mean_win) + 1) * 100_000
            ax1.plot(
                x_win,
                mean_win,
                marker="o",
                linewidth=2,
                color=PALETTE.get(mode),
                label=mode,
            )

        if td_raw_list:
            min_len = min(len(arr) for arr in td_raw_list)
            mean_raw = np.mean([arr[:min_len] for arr in td_raw_list], axis=0)
            win_size = 2000
            kernel = np.ones(win_size) / win_size
            smoothed = np.convolve(mean_raw, kernel, mode="valid")
            x_raw = np.arange(win_size, len(mean_raw) + 1)
            ax2.plot(
                x_raw, smoothed, linewidth=1.8, color=PALETTE.get(mode), label=mode
            )

    ax1.axvline(
        zoom_hands, color="gray", linestyle=":", linewidth=1.3, label="Zoom end (100k)"
    )
    ax1.set_title("100k-hand windows (full training)")
    ax1.set_xlabel("Episodes")
    ax1.set_ylabel("Mean TD-Error")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    ax2.set_title("First 100,000 hands detail (2k moving average)")
    ax2.set_xlabel("Episode (non-natural hands)")
    ax2.set_ylabel("|TD-Error|")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_execution_times(runs: list[dict], out_path: Path) -> None:
    """Plot mean training and evaluation wall-clock times per deck mode."""
    valid_modes: list[str] = []
    train_means: list[float] = []
    train_stds: list[float] = []
    eval_means: list[float] = []
    eval_stds: list[float] = []

    for mode in MODES:
        mode_runs = [r for r in runs if r["summary"]["deck_mode"] == mode]
        if not mode_runs:
            continue

        t_vals = [r["summary"]["train"]["elapsed_seconds"] for r in mode_runs]
        e_vals = [r["summary"]["eval_greedy"]["elapsed_seconds"] for r in mode_runs]

        valid_modes.append(mode)
        train_means.append(float(np.mean(t_vals)))
        train_stds.append(float(np.std(t_vals)))
        eval_means.append(float(np.mean(e_vals)))
        eval_stds.append(float(np.std(e_vals)))

    x = np.arange(len(valid_modes))
    width = 0.35

    plt.figure(figsize=(8.8, 5.2))
    plt.bar(
        x - width / 2,
        train_means,
        width,
        yerr=train_stds,
        capsize=4,
        label="Training (1M hands)",
    )
    plt.bar(
        x + width / 2,
        eval_means,
        width,
        yerr=eval_stds,
        capsize=4,
        label="Evaluation (1M hands)",
    )

    plt.title(
        "Mean Execution Time by Mode (mean ± std across seeds)",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Shoe mode")
    plt.ylabel("Time (seconds)")
    plt.xticks(x, valid_modes)
    plt.grid(True, axis="y", linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def main() -> None:
    results_dir = PROJECT_ROOT / "results"
    runs = load_all_runs(results_dir)
    if not runs:
        print("No results found in 'results/'.")
        return

    out_dir = results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_eval_roi_windows(runs, out_dir / "eval_roi_finestre.png")
    plot_train_vs_eval_bars(runs, out_dir / "train_vs_eval_roi.png")
    plot_outcomes_pie_grid(runs, out_dir / "esiti_torte_confronto.png")
    plot_td_error_and_zoom(runs, out_dir / "td_error_andamento_e_zoom.png")
    plot_execution_times(runs, out_dir / "tempi_esecuzione.png")
    print(f"Metric plots saved to: {out_dir}")


if __name__ == "__main__":
    main()