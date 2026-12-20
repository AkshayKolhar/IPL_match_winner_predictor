"""Visualization helpers for canonicalized IPL match analysis."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing import DATASET_PATH, build_point_in_time_dataset, clean_dataset

PLOTS_DIR = ROOT_DIR / "plots"


def compute_team_win_rates(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Compute true win percentage (wins / matches_played * 100) for every team."""
    played = pd.concat([cleaned_df["team1"], cleaned_df["team2"]]).value_counts()
    wins = cleaned_df["winner"].value_counts()
    stats = pd.DataFrame({"played": played, "wins": wins}).fillna(0)
    stats["played"] = stats["played"].astype(int)
    stats["wins"] = stats["wins"].astype(int)
    stats["win_pct"] = (stats["wins"] / stats["played"].clip(lower=1)) * 100.0
    return stats.sort_values(["win_pct", "wins"], ascending=False)


def create_visualizations(df: pd.DataFrame, output_dir: Path | str = PLOTS_DIR) -> list[Path]:
    """Create and save accurate exploratory charts from cleaned IPL match data."""
    cleaned_df = clean_dataset(df)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[Path] = []

    plt.style.use("seaborn-v0_8-darkgrid")

    # 1. Matches per season
    season_counts = cleaned_df["season"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    season_counts.plot(kind="bar", color="steelblue", ax=ax)
    ax.set_title("Matches per Season")
    ax.set_xlabel("Season")
    ax.set_ylabel("Number of Matches")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path = output_dir / "matches_per_season.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    saved_files.append(path)

    # 2. Matches won by team (canonicalized franchise names)
    winner_counts = cleaned_df["winner"].value_counts().head(12)
    fig, ax = plt.subplots(figsize=(10, 5))
    winner_counts.sort_values().plot(kind="barh", color="tomato", ax=ax)
    ax.set_title("Matches Won by Team (Canonicalized)")
    ax.set_xlabel("Wins")
    ax.set_ylabel("")
    fig.tight_layout()
    path = output_dir / "matches_won_by_team.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    saved_files.append(path)

    # 3. True win percentage (wins / matches played)
    team_rates = compute_team_win_rates(cleaned_df).sort_values("win_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(team_rates.index, team_rates["win_pct"], color="goldenrod")
    for bar, (_, row) in zip(bars, team_rates.iterrows()):
        ax.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{row['win_pct']:.1f}% ({row['wins']}/{row['played']})",
            va="center",
            fontsize=8,
        )
    ax.set_xlim(0, 115)
    ax.set_title("Team Win Percentage (Wins / Matches Played)")
    ax.set_xlabel("Win Percentage (%)")
    ax.set_ylabel("")
    fig.tight_layout()
    path = output_dir / "win_percentage.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    saved_files.append(path)

    # 4. Toss outcome vs match winner (more informative than raw toss counts)
    toss_won_match = (cleaned_df["toss_winner"] == cleaned_df["winner"])
    summary = pd.DataFrame(
        {
            "Toss winner won match": [
                toss_won_match[cleaned_df["toss_decision"] == "field"].mean() * 100.0
                if (cleaned_df["toss_decision"] == "field").any()
                else 0.0,
                toss_won_match[cleaned_df["toss_decision"] == "bat"].mean() * 100.0
                if (cleaned_df["toss_decision"] == "bat").any()
                else 0.0,
                toss_won_match.mean() * 100.0,
            ]
        },
        index=["Chose field", "Chose bat", "Overall"],
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    summary["Toss winner won match"].plot(kind="bar", color=["#1f6feb", "#8250df", "#1a7f37"], ax=ax)
    ax.axhline(50, color="#cf222e", linestyle="--", linewidth=1.2, label="50% baseline")
    ax.set_ylim(0, 100)
    ax.set_title("How Often Toss Winner Wins the Match")
    ax.set_ylabel("Win Rate (%)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "toss_winner_distribution.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    saved_files.append(path)

    # 5. Venue distribution (canonicalized venues)
    venue_counts = cleaned_df["venue"].value_counts().head(12).sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    venue_counts.plot(kind="barh", color="mediumseagreen", ax=ax)
    ax.set_title("Matches by Venue (Canonicalized)")
    ax.set_xlabel("Matches")
    ax.set_ylabel("")
    fig.tight_layout()
    path = output_dir / "venue_distribution.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    saved_files.append(path)

    # 6. Correlation heatmap of zero-leakage point-in-time features and target
    X, y, _, _ = build_point_in_time_dataset(cleaned_df)
    corr_df = X.copy()
    corr_df["team1_won"] = y
    corr = corr_df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_title("Feature & Target Correlation Heatmap (Point-in-Time)")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns, fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    path = output_dir / "correlation_heatmap.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    saved_files.append(path)

    return saved_files


if __name__ == "__main__":
    raw_df = pd.read_csv(DATASET_PATH)
    files = create_visualizations(raw_df)
    print(f"Generated {len(files)} charts in {PLOTS_DIR}")
    for file_path in files:
        print(f"  - {file_path.name}")
