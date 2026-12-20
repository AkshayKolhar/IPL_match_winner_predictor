"""Data loading, canonicalization, and zero-leakage feature engineering for IPL prediction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "dataset" / "matches.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "ipl_model.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoders.joblib"  # Legacy path kept for reference

# Canonical team, city, and venue mappings so renamed franchises/cities unify cleanly.
TEAM_NAME_MAP: dict[str, str] = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Royal Challengers Bengaluru": "Royal Challengers Bangalore",
    "Pune Warriors India": "Pune Warriors",
}

CITY_NAME_MAP: dict[str, str] = {
    "Bangalore": "Bengaluru",
    "Navi Mumbai": "Mumbai",
}

VENUE_NAME_MAP: dict[str, str] = {
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "M Chinnaswamy Stadium, Bengaluru": "M Chinnaswamy Stadium",
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Feroz Shah Kotla Ground": "Arun Jaitley Stadium",
    "Arun Jaitley Stadium, Delhi": "Arun Jaitley Stadium",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium",
    "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium",
    "Wankhede Stadium, Mumbai": "Wankhede Stadium",
    "Eden Gardens, Kolkata": "Eden Gardens",
    "Sawai Mansingh Stadium, Jaipur": "Sawai Mansingh Stadium",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium",
    "Rajiv Gandhi International Stadium, Uppal, Hyderabad": "Rajiv Gandhi International Stadium",
    "Punjab Cricket Association Stadium, Mohali": "PCA Stadium",
    "Punjab Cricket Association IS Bindra Stadium": "PCA Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali": "PCA Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "PCA Stadium",
    "Maharashtra Cricket Association Stadium, Pune": "Maharashtra Cricket Association Stadium",
    "Narendra Modi Stadium, Ahmedabad": "Narendra Modi Stadium",
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium",
    "Dr DY Patil Sports Academy, Mumbai": "Dr DY Patil Sports Academy",
    "Brabourne Stadium, Mumbai": "Brabourne Stadium",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow": "Ekana Cricket Stadium",
    "Himachal Pradesh Cricket Association Stadium, Dharamsala": "HPCA Stadium",
}

# Fallback venue -> city lookup for Kaggle/Cricsheet rows where city is missing.
DEFAULT_VENUE_CITY_MAP: dict[str, str] = {
    "Wankhede Stadium": "Mumbai",
    "Brabourne Stadium": "Mumbai",
    "Dr DY Patil Sports Academy": "Mumbai",
    "MA Chidambaram Stadium": "Chennai",
    "M Chinnaswamy Stadium": "Bengaluru",
    "Eden Gardens": "Kolkata",
    "Arun Jaitley Stadium": "Delhi",
    "Sawai Mansingh Stadium": "Jaipur",
    "Rajiv Gandhi International Stadium": "Hyderabad",
    "PCA Stadium": "Mohali",
    "Maharashtra Cricket Association Stadium": "Pune",
    "Narendra Modi Stadium": "Ahmedabad",
    "Ekana Cricket Stadium": "Lucknow",
    "HPCA Stadium": "Dharamsala",
    "Dubai International Cricket Stadium": "Dubai",
    "Sheikh Zayed Stadium": "Abu Dhabi",
    "Sharjah Cricket Stadium": "Sharjah",
    "Kingsmead": "Durban",
}

HOME_VENUE_MAP: dict[str, set[str]] = {
    "Mumbai Indians": {"Wankhede Stadium", "Brabourne Stadium", "Dr DY Patil Sports Academy"},
    "Chennai Super Kings": {"MA Chidambaram Stadium"},
    "Royal Challengers Bangalore": {"M Chinnaswamy Stadium"},
    "Kolkata Knight Riders": {"Eden Gardens"},
    "Sunrisers Hyderabad": {"Rajiv Gandhi International Stadium"},
    "Deccan Chargers": {"Rajiv Gandhi International Stadium"},
    "Delhi Capitals": {"Arun Jaitley Stadium"},
    "Rajasthan Royals": {"Sawai Mansingh Stadium"},
    "Punjab Kings": {"PCA Stadium", "HPCA Stadium", "Maharaja Yadavindra Singh International Cricket Stadium"},
    "Gujarat Titans": {"Narendra Modi Stadium"},
    "Lucknow Super Giants": {"Ekana Cricket Stadium"},
    "Rising Pune Supergiant": {"Maharashtra Cricket Association Stadium"},
    "Pune Warriors": {"Maharashtra Cricket Association Stadium"},
    "Gujarat Lions": {"Saurashtra Cricket Association Stadium"},
}

FEATURE_COLUMNS: list[str] = [
    "elo_diff",
    "win_rate_diff",
    "recent_form_diff",
    "h2h_advantage",
    "venue_wr_diff",
    "home_adv_diff",
    "toss_adv_diff",
    "t1_chasing_sign",
    "chasing_adv_diff",
    "experience_diff",
]

FEATURE_LABELS: dict[str, str] = {
    "elo_diff": "Elo rating edge",
    "win_rate_diff": "Historical win rate edge",
    "recent_form_diff": "Recent form edge (last 5)",
    "h2h_advantage": "Head-to-head edge",
    "venue_wr_diff": "Venue win rate edge",
    "home_adv_diff": "Home ground advantage",
    "toss_adv_diff": "Toss advantage",
    "t1_chasing_sign": "Chasing vs defending indicator",
    "chasing_adv_diff": "Venue chasing advantage",
    "experience_diff": "Match experience edge",
}


def canonicalize_team(name: Any) -> str:
    """Strip whitespace and unify renamed IPL franchises."""
    cleaned = str(name).strip()
    return TEAM_NAME_MAP.get(cleaned, cleaned)


def canonicalize_city(name: Any) -> str:
    """Strip whitespace and unify renamed cities."""
    cleaned = str(name).strip()
    return CITY_NAME_MAP.get(cleaned, cleaned)


def canonicalize_venue(name: Any) -> str:
    """Strip whitespace and unify renamed stadiums/suffixes."""
    cleaned = str(name).strip()
    if cleaned in VENUE_NAME_MAP:
        return VENUE_NAME_MAP[cleaned]
    # Handle Cricsheet-style "Venue Name, City" suffixes when base name matches.
    if "," in cleaned:
        base = cleaned.split(",", 1)[0].strip()
        if base in VENUE_NAME_MAP:
            return VENUE_NAME_MAP[base]
        return base
    return cleaned


def parse_season(value: Any) -> int:
    """Parse season values such as 2020, '2020', or Cricsheet '2007/08'."""
    text = str(value).strip()
    if "/" in text:
        parts = text.split("/")
        start_year = int(parts[0])
        suffix = parts[1]
        if len(suffix) == 2:
            return (start_year // 100) * 100 + int(suffix)
        return int(suffix)
    return int(float(text))


def is_home_venue(team: str, venue: str) -> float:
    """Return 1.0 if venue is a known home ground for team, else 0.0."""
    return 1.0 if canonicalize_venue(venue) in HOME_VENUE_MAP.get(canonicalize_team(team), set()) else 0.0


def load_dataset(path: Path | str = DATASET_PATH, verbose: bool = True) -> pd.DataFrame:
    """Load the IPL dataset and optionally print summary statistics."""
    df = pd.read_csv(Path(path))
    if verbose:
        print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
        print("Columns:", list(df.columns))
        print("Missing values:\n", df.isnull().sum())
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, strip whitespace, canonicalize names, and sort matches chronologically."""
    cleaned_df = df.copy()
    cleaned_df.columns = [str(col).strip() for col in cleaned_df.columns]

    # Strip whitespace from string/object columns before any filtering or mapping.
    for col in cleaned_df.select_dtypes(include=["object", "string"]).columns:
        cleaned_df[col] = cleaned_df[col].where(cleaned_df[col].notna(), None)
        cleaned_df[col] = cleaned_df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)

    required_cols = {"season", "team1", "team2", "toss_winner", "toss_decision", "venue", "winner"}
    missing = required_cols - set(cleaned_df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    # Drop no-result / abandoned matches if a result column is present.
    if "result" in cleaned_df.columns:
        cleaned_df = cleaned_df[cleaned_df["result"].fillna("").str.lower() != "no result"]

    cleaned_df = cleaned_df.dropna(subset=["winner", "team1", "team2", "toss_winner", "toss_decision", "venue"])
    cleaned_df = cleaned_df[cleaned_df["winner"].astype(str).str.strip() != ""]

    cleaned_df["season"] = cleaned_df["season"].apply(parse_season)
    cleaned_df["team1"] = cleaned_df["team1"].apply(canonicalize_team)
    cleaned_df["team2"] = cleaned_df["team2"].apply(canonicalize_team)
    cleaned_df["toss_winner"] = cleaned_df["toss_winner"].apply(canonicalize_team)
    cleaned_df["winner"] = cleaned_df["winner"].apply(canonicalize_team)
    cleaned_df["toss_decision"] = cleaned_df["toss_decision"].astype(str).str.lower().str.strip()
    cleaned_df = cleaned_df[cleaned_df["toss_decision"].isin(["bat", "field"])]
    cleaned_df["venue"] = cleaned_df["venue"].apply(canonicalize_venue)

    if "city" not in cleaned_df.columns:
        cleaned_df["city"] = cleaned_df["venue"].map(DEFAULT_VENUE_CITY_MAP).fillna("Unknown")
    else:
        cleaned_df["city"] = cleaned_df["city"].apply(
            lambda c: canonicalize_city(c) if isinstance(c, str) and c not in {"", "nan", "None"} else None
        )
        cleaned_df["city"] = cleaned_df["city"].fillna(cleaned_df["venue"].map(DEFAULT_VENUE_CITY_MAP)).fillna("Unknown")

    # Keep only valid matches where winner and toss winner are one of the two teams.
    valid_winner = (cleaned_df["winner"] == cleaned_df["team1"]) | (cleaned_df["winner"] == cleaned_df["team2"])
    valid_toss = (cleaned_df["toss_winner"] == cleaned_df["team1"]) | (cleaned_df["toss_winner"] == cleaned_df["team2"])
    valid_teams = cleaned_df["team1"] != cleaned_df["team2"]
    cleaned_df = cleaned_df[valid_winner & valid_toss & valid_teams]

    cleaned_df = cleaned_df.drop_duplicates()

    # Preserve strict chronological order for point-in-time feature generation.
    if "date" in cleaned_df.columns:
        cleaned_df["date"] = pd.to_datetime(cleaned_df["date"], errors="coerce")
        sort_cols = ["date", "season"]
        if "id" in cleaned_df.columns:
            sort_cols.append("id")
        cleaned_df = cleaned_df.sort_values(sort_cols, kind="mergesort")
    else:
        sort_cols = ["season"]
        if "id" in cleaned_df.columns:
            sort_cols.append("id")
        cleaned_df = cleaned_df.sort_values(sort_cols, kind="mergesort")

    return cleaned_df.reset_index(drop=True)


def compute_elo_win_prob(elo_diff: float) -> float:
    """Analytical Elo probability that team1 beats team2."""
    return 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))


@dataclass
class MatchState:
    """Rolling point-in-time state updated strictly AFTER each match."""

    base_elo: float = 1500.0
    k_factor: float = 24.0
    season_regression: float = 0.25
    recent_window: int = 5
    current_season: int | None = None
    elos: dict[str, float] = field(default_factory=dict)
    wins: dict[str, int] = field(default_factory=dict)
    played: dict[str, int] = field(default_factory=dict)
    recent_results: dict[str, deque[int]] = field(default_factory=dict)
    h2h_wins: dict[tuple[str, str], dict[str, int]] = field(default_factory=dict)
    venue_played: dict[str, int] = field(default_factory=dict)
    venue_chasing_wins: dict[str, int] = field(default_factory=dict)
    team_venue_wins: dict[tuple[str, str], int] = field(default_factory=dict)
    team_venue_played: dict[tuple[str, str], int] = field(default_factory=dict)
    venue_city_map: dict[str, str] = field(default_factory=dict)
    elo_history: list[dict[str, Any]] = field(default_factory=list)

    def _ensure_season(self, season: int) -> None:
        """Regress team Elo ratings partially toward mean at the start of a new season."""
        if self.current_season is None:
            self.current_season = season
            return
        if season > self.current_season:
            for team in list(self.elos.keys()):
                self.elos[team] = (1.0 - self.season_regression) * self.elos[team] + self.season_regression * self.base_elo
            self.current_season = season

    def get_elo(self, team: str) -> float:
        return self.elos.get(team, self.base_elo)

    def get_smoothed_win_rate(self, team: str, prior_strength: float = 4.0) -> float:
        w = self.wins.get(team, 0)
        p = self.played.get(team, 0)
        return (w + prior_strength * 0.5) / (p + prior_strength)

    def get_recent_form(self, team: str, prior_strength: float = 2.0) -> float:
        history = self.recent_results.get(team)
        if not history:
            return 0.5
        return (sum(history) + prior_strength * 0.5) / (len(history) + prior_strength)

    def get_h2h_stats(self, team1: str, team2: str) -> tuple[int, int, float]:
        pair = tuple(sorted((team1, team2)))
        counts = self.h2h_wins.get(pair, {})
        w1 = counts.get(team1, 0)
        w2 = counts.get(team2, 0)
        total = w1 + w2
        smoothed_wr1 = (w1 + 1.0) / (total + 2.0)
        return w1, w2, smoothed_wr1

    def get_venue_chase_rate(self, venue: str, prior_strength: float = 4.0) -> float:
        p = self.venue_played.get(venue, 0)
        cw = self.venue_chasing_wins.get(venue, 0)
        return (cw + prior_strength * 0.5) / (p + prior_strength)

    def get_team_venue_wr(self, team: str, venue: str, prior_strength: float = 3.0) -> float:
        p = self.team_venue_played.get((team, venue), 0)
        w = self.team_venue_wins.get((team, venue), 0)
        return (w + prior_strength * 0.5) / (p + prior_strength)

    def extract_features(
        self,
        season: int,
        team1: str,
        team2: str,
        toss_winner: str,
        toss_decision: str,
        venue: str,
    ) -> dict[str, float]:
        """Compute strictly anti-symmetric pre-match features from current state only."""
        t1 = canonicalize_team(team1)
        t2 = canonicalize_team(team2)
        tw = canonicalize_team(toss_winner)
        dec = str(toss_decision).strip().lower()
        ven = canonicalize_venue(venue)

        # Apply seasonal regression on a preview basis without mutating live state.
        elo1 = self.get_elo(t1)
        elo2 = self.get_elo(t2)
        if self.current_season is not None and season > self.current_season:
            elo1 = (1.0 - self.season_regression) * elo1 + self.season_regression * self.base_elo
            elo2 = (1.0 - self.season_regression) * elo2 + self.season_regression * self.base_elo

        elo_diff = elo1 - elo2
        win_rate_diff = self.get_smoothed_win_rate(t1) - self.get_smoothed_win_rate(t2)
        recent_form_diff = self.get_recent_form(t1) - self.get_recent_form(t2)
        _, _, h2h_wr1 = self.get_h2h_stats(t1, t2)
        h2h_advantage = h2h_wr1 - 0.5
        venue_wr_diff = self.get_team_venue_wr(t1, ven) - self.get_team_venue_wr(t2, ven)
        home_adv_diff = is_home_venue(t1, ven) - is_home_venue(t2, ven)

        toss_adv_diff = 1.0 if tw == t1 else -1.0
        team1_chasing = (tw == t1 and dec == "field") or (tw == t2 and dec == "bat")
        t1_chasing_sign = 1.0 if team1_chasing else -1.0
        venue_chase_rate = self.get_venue_chase_rate(ven)
        chasing_adv_diff = t1_chasing_sign * (venue_chase_rate - 0.5)

        experience_diff = math.log1p(self.played.get(t1, 0)) - math.log1p(self.played.get(t2, 0))

        return {
            "elo_diff": float(elo_diff),
            "win_rate_diff": float(win_rate_diff),
            "recent_form_diff": float(recent_form_diff),
            "h2h_advantage": float(h2h_advantage),
            "venue_wr_diff": float(venue_wr_diff),
            "home_adv_diff": float(home_adv_diff),
            "toss_adv_diff": float(toss_adv_diff),
            "t1_chasing_sign": float(t1_chasing_sign),
            "chasing_adv_diff": float(chasing_adv_diff),
            "experience_diff": float(experience_diff),
        }

    def update(
        self,
        season: int,
        team1: str,
        team2: str,
        toss_winner: str,
        toss_decision: str,
        venue: str,
        city: str,
        winner: str,
    ) -> None:
        """Update rolling state with the completed match outcome."""
        self._ensure_season(season)
        t1 = canonicalize_team(team1)
        t2 = canonicalize_team(team2)
        tw = canonicalize_team(toss_winner)
        dec = str(toss_decision).strip().lower()
        ven = canonicalize_venue(venue)
        cty = canonicalize_city(city)
        win = canonicalize_team(winner)

        if cty and cty != "Unknown":
            self.venue_city_map[ven] = cty

        team1_won = 1 if win == t1 else 0
        team2_won = 1 - team1_won

        elo1 = self.get_elo(t1)
        elo2 = self.get_elo(t2)
        expected1 = compute_elo_win_prob(elo1 - elo2)
        self.elos[t1] = elo1 + self.k_factor * (team1_won - expected1)
        self.elos[t2] = elo2 + self.k_factor * (team2_won - (1.0 - expected1))

        self.played[t1] = self.played.get(t1, 0) + 1
        self.played[t2] = self.played.get(t2, 0) + 1
        self.wins[t1] = self.wins.get(t1, 0) + team1_won
        self.wins[t2] = self.wins.get(t2, 0) + team2_won

        self.recent_results.setdefault(t1, deque(maxlen=self.recent_window)).append(team1_won)
        self.recent_results.setdefault(t2, deque(maxlen=self.recent_window)).append(team2_won)

        pair = tuple(sorted((t1, t2)))
        counts = self.h2h_wins.setdefault(pair, {})
        counts[win] = counts.get(win, 0) + 1

        team1_chasing = (tw == t1 and dec == "field") or (tw == t2 and dec == "bat")
        chasing_won = 1 if ((team1_chasing and team1_won == 1) or (not team1_chasing and team2_won == 1)) else 0
        self.venue_played[ven] = self.venue_played.get(ven, 0) + 1
        self.venue_chasing_wins[ven] = self.venue_chasing_wins.get(ven, 0) + chasing_won

        self.team_venue_played[(t1, ven)] = self.team_venue_played.get((t1, ven), 0) + 1
        self.team_venue_played[(t2, ven)] = self.team_venue_played.get((t2, ven), 0) + 1
        self.team_venue_wins[(t1, ven)] = self.team_venue_wins.get((t1, ven), 0) + team1_won
        self.team_venue_wins[(t2, ven)] = self.team_venue_wins.get((t2, ven), 0) + team2_won

        self.elo_history.append(
            {
                "season": int(season),
                "team1": t1,
                "team2": t2,
                "winner": win,
                t1: round(self.elos[t1], 1),
                t2: round(self.elos[t2], 1),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize state to plain Python structures safe for joblib/pickle."""
        return {
            "base_elo": self.base_elo,
            "k_factor": self.k_factor,
            "season_regression": self.season_regression,
            "recent_window": self.recent_window,
            "current_season": self.current_season,
            "elos": dict(self.elos),
            "wins": dict(self.wins),
            "played": dict(self.played),
            "recent_results": {k: list(v) for k, v in self.recent_results.items()},
            "h2h_wins": {k: dict(v) for k, v in self.h2h_wins.items()},
            "venue_played": dict(self.venue_played),
            "venue_chasing_wins": dict(self.venue_chasing_wins),
            "team_venue_wins": dict(self.team_venue_wins),
            "team_venue_played": dict(self.team_venue_played),
            "venue_city_map": dict(self.venue_city_map),
            "elo_history": list(self.elo_history),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MatchState":
        state = cls(
            base_elo=data.get("base_elo", 1500.0),
            k_factor=data.get("k_factor", 24.0),
            season_regression=data.get("season_regression", 0.25),
            recent_window=data.get("recent_window", 5),
            current_season=data.get("current_season"),
        )
        state.elos = dict(data.get("elos", {}))
        state.wins = dict(data.get("wins", {}))
        state.played = dict(data.get("played", {}))
        state.recent_results = {
            k: deque(v, maxlen=state.recent_window) for k, v in data.get("recent_results", {}).items()
        }
        state.h2h_wins = {k: dict(v) for k, v in data.get("h2h_wins", {}).items()}
        state.venue_played = dict(data.get("venue_played", {}))
        state.venue_chasing_wins = dict(data.get("venue_chasing_wins", {}))
        state.team_venue_wins = dict(data.get("team_venue_wins", {}))
        state.team_venue_played = dict(data.get("team_venue_played", {}))
        state.venue_city_map = dict(data.get("venue_city_map", {}))
        state.elo_history = list(data.get("elo_history", []))
        return state


def build_point_in_time_dataset(
    cleaned_df: pd.DataFrame,
    base_elo: float = 1500.0,
    k_factor: float = 24.0,
    season_regression: float = 0.25,
    recent_window: int = 5,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, MatchState]:
    """Generate zero-leakage pre-match features sequentially across historical matches.

    Returns:
        X: Feature DataFrame (one row per match, ordered chronologically)
        y: Binary Series (1 if team1 won, 0 if team2 won)
        meta: Match metadata DataFrame (season, team1, team2, venue, winner)
        state: Final MatchState snapshot after processing all matches
    """
    state = MatchState(
        base_elo=base_elo,
        k_factor=k_factor,
        season_regression=season_regression,
        recent_window=recent_window,
    )
    feature_rows: list[dict[str, float]] = []
    targets: list[int] = []
    meta_rows: list[dict[str, Any]] = []

    for _, row in cleaned_df.iterrows():
        season = int(row["season"])
        t1 = row["team1"]
        t2 = row["team2"]
        tw = row["toss_winner"]
        dec = row["toss_decision"]
        ven = row["venue"]
        cty = row["city"]
        win = row["winner"]

        state._ensure_season(season)
        # Extract BEFORE seeing the winner.
        feats = state.extract_features(season, t1, t2, tw, dec, ven)
        feature_rows.append(feats)
        targets.append(1 if win == t1 else 0)
        meta_rows.append(
            {
                "season": season,
                "team1": t1,
                "team2": t2,
                "toss_winner": tw,
                "toss_decision": dec,
                "venue": ven,
                "city": cty,
                "winner": win,
            }
        )
        # Update AFTER extracting features.
        state.update(season, t1, t2, tw, dec, ven, cty, win)

    X = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
    y = pd.Series(targets, name="team1_won", dtype=int)
    meta = pd.DataFrame(meta_rows)
    return X, y, meta, state


def mirror_training_data(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Augment binary matchup data with swapped (team2, team1) rows.

    Because all features in FEATURE_COLUMNS are strictly anti-symmetric under
    team1 <-> team2, negating X and flipping y removes positional team1 bias
    and enforces symmetry between team ordering.
    """
    X_pos = X.reset_index(drop=True)
    y_pos = y.reset_index(drop=True)
    X_neg = -X_pos.copy()
    y_neg = 1 - y_pos
    return pd.concat([X_pos, X_neg], ignore_index=True), pd.concat([y_pos, y_neg], ignore_index=True)


def prepare_data(path: Path | str = DATASET_PATH, verbose: bool = False):
    """Load, clean, and compute zero-leakage point-in-time binary training data."""
    raw = load_dataset(path, verbose=verbose)
    cleaned = clean_dataset(raw)
    X, y, meta, state = build_point_in_time_dataset(cleaned)
    return cleaned, X, y, meta, state


# Canonicalized matchup/prior lookup helpers retained for EDA and unit tests.
def build_matchup_lookup(df: pd.DataFrame) -> dict[tuple[str, str], dict[str, int]]:
    """Build a canonical head-to-head win count lookup keyed by sorted team pair."""
    lookup: dict[tuple[str, str], dict[str, int]] = {}
    for _, row in df.iterrows():
        t1 = canonicalize_team(row.get("team1", ""))
        t2 = canonicalize_team(row.get("team2", ""))
        winner = canonicalize_team(row.get("winner", ""))
        if not t1 or not t2 or not winner:
            continue
        key = tuple(sorted((t1, t2)))
        counts = lookup.setdefault(key, {t1: 0, t2: 0})
        counts[winner] = counts.get(winner, 0) + 1
    return lookup


def get_matchup_prediction(sample: dict[str, Any], matchup_lookup: dict[tuple[str, str], dict[str, int]]) -> str | None:
    """Return the historical H2H leader for a matchup (or None on tie/no history)."""
    t1 = canonicalize_team(sample.get("team1", ""))
    t2 = canonicalize_team(sample.get("team2", ""))
    if not t1 or not t2:
        return None
    counts = matchup_lookup.get(tuple(sorted((t1, t2))))
    if not counts:
        return None
    if counts.get(t1, 0) > counts.get(t2, 0):
        return t1
    if counts.get(t2, 0) > counts.get(t1, 0):
        return t2
    return None


def build_team_prior_lookup(df: pd.DataFrame) -> dict[str, int]:
    """Build a canonical historical win count lookup."""
    lookup: dict[str, int] = {}
    for _, row in df.iterrows():
        winner = canonicalize_team(row.get("winner", ""))
        if not winner:
            continue
        lookup[winner] = lookup.get(winner, 0) + 1
    return lookup


def get_team_prior_prediction(sample: dict[str, Any], prior_lookup: dict[str, int]) -> str | None:
    """Return the team with more historical wins (or None on tie)."""
    t1 = canonicalize_team(sample.get("team1", ""))
    t2 = canonicalize_team(sample.get("team2", ""))
    if not t1 or not t2:
        return None
    w1 = prior_lookup.get(t1, 0)
    w2 = prior_lookup.get(t2, 0)
    if w1 > w2:
        return t1
    if w2 > w1:
        return t2
    return None
