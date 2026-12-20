"""Predict IPL match win probabilities using the trained binary model bundle."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models import predict_symmetric_proba
from src.preprocessing import (
    FEATURE_COLUMNS,
    MODEL_PATH,
    MatchState,
    canonicalize_team,
    canonicalize_venue,
    is_home_venue,
    parse_season,
)


def load_model_bundle(model_path: Path | str = MODEL_PATH) -> dict[str, Any]:
    """Load the self-contained model bundle saved by src/train_model.py."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model bundle not found at {path}. Run `python src/train_model.py` first."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle or "state" not in bundle:
        raise ValueError(
            "Saved model artifact uses a legacy format. Re-run `python src/train_model.py` to rebuild it."
        )
    return bundle


def validate_match_sample(sample: dict[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize match input fields before inference."""
    required = ["season", "team1", "team2", "toss_winner", "toss_decision", "venue"]
    missing = [key for key in required if sample.get(key) in (None, "")]
    if missing:
        raise ValueError(f"Missing required match fields: {missing}")

    season = parse_season(sample["season"])
    team1 = canonicalize_team(sample["team1"])
    team2 = canonicalize_team(sample["team2"])
    toss_winner = canonicalize_team(sample["toss_winner"])
    toss_decision = str(sample["toss_decision"]).strip().lower()
    venue = canonicalize_venue(sample["venue"])

    if team1 == team2:
        raise ValueError("Team 1 and Team 2 must be different teams.")
    if toss_winner not in {team1, team2}:
        raise ValueError(f"Toss winner ({toss_winner}) must be either {team1} or {team2}.")
    if toss_decision not in {"bat", "field"}:
        raise ValueError("Toss decision must be either 'bat' or 'field'.")

    return {
        "season": season,
        "team1": team1,
        "team2": team2,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "venue": venue,
    }


def predict_match(sample: dict[str, Any], bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Predict symmetric win probabilities and explain the matchup context."""
    clean = validate_match_sample(sample)
    if bundle is None:
        bundle = load_model_bundle()

    model = bundle["model"]
    feature_columns = bundle.get("feature_columns", FEATURE_COLUMNS)
    state = MatchState.from_dict(bundle["state"])

    t1 = clean["team1"]
    t2 = clean["team2"]
    ven = clean["venue"]
    season = clean["season"]

    features = state.extract_features(
        season=season,
        team1=t1,
        team2=t2,
        toss_winner=clean["toss_winner"],
        toss_decision=clean["toss_decision"],
        venue=ven,
    )
    X_sample = pd.DataFrame([features], columns=feature_columns)
    prob_team1 = float(predict_symmetric_proba(model, X_sample)[0])
    prob_team2 = float(1.0 - prob_team1)

    if prob_team1 >= prob_team2:
        winner = t1
        confidence_pct = prob_team1 * 100.0
    else:
        winner = t2
        confidence_pct = prob_team2 * 100.0

    # Context metrics for UI / CLI inspection (strictly derived from final MatchState).
    elo1 = state.get_elo(t1)
    elo2 = state.get_elo(t2)
    if state.current_season is not None and season > state.current_season:
        elo1 = (1.0 - state.season_regression) * elo1 + state.season_regression * state.base_elo
        elo2 = (1.0 - state.season_regression) * elo2 + state.season_regression * state.base_elo

    h2h_w1, h2h_w2, _ = state.get_h2h_stats(t1, t2)
    venue_games = state.venue_played.get(ven, 0)
    venue_chasing_wins = state.venue_chasing_wins.get(ven, 0)

    return {
        "winner": winner,
        "confidence_pct": confidence_pct,
        "team1": t1,
        "team2": t2,
        "team1_prob_pct": prob_team1 * 100.0,
        "team2_prob_pct": prob_team2 * 100.0,
        "model_name": bundle.get("model_name", "unknown"),
        "features": features,
        "context": {
            "team1_elo": round(elo1, 1),
            "team2_elo": round(elo2, 1),
            "team1_record": f"{state.wins.get(t1, 0)}-{state.played.get(t1, 0) - state.wins.get(t1, 0)}",
            "team2_record": f"{state.wins.get(t2, 0)}-{state.played.get(t2, 0) - state.wins.get(t2, 0)}",
            "team1_recent": list(state.recent_results.get(t1, [])),
            "team2_recent": list(state.recent_results.get(t2, [])),
            "h2h": {t1: h2h_w1, t2: h2h_w2},
            "venue": ven,
            "venue_games": venue_games,
            "venue_chase_pct": (venue_chasing_wins / venue_games * 100.0) if venue_games > 0 else 50.0,
            "team1_home": bool(is_home_venue(t1, ven)),
            "team2_home": bool(is_home_venue(t2, ven)),
            "chasing_team": t1
            if ((clean["toss_winner"] == t1 and clean["toss_decision"] == "field") or (clean["toss_winner"] == t2 and clean["toss_decision"] == "bat"))
            else t2,
        },
    }


def predict_winner(sample: dict[str, Any], bundle: dict[str, Any] | None = None) -> tuple[str, float]:
    """Return (predicted_winner, winning_probability_pct) for backward compatibility."""
    result = predict_match(sample, bundle=bundle)
    return result["winner"], result["confidence_pct"]


def collect_user_input(bundle: dict[str, Any]) -> dict[str, Any]:
    """Collect validated match details interactively from the console."""
    meta = bundle["metadata"]
    print(f"Available teams: {', '.join(meta['teams'])}")
    print(f"Available venues: {', '.join(meta['venues'])}")

    while True:
        try:
            season = int(input(f"Enter season (e.g. {meta['max_season'] + 1}): ").strip())
            break
        except ValueError:
            print("Please enter a valid numeric year.")

    team1 = input("Enter Team 1: ").strip()
    team2 = input("Enter Team 2: ").strip()
    toss_winner = input(f"Enter toss winner ({team1} / {team2}): ").strip()
    toss_decision = input("Enter toss decision (bat/field): ").strip().lower()
    venue = input("Enter venue: ").strip()

    return {
        "season": season,
        "team1": team1,
        "team2": team2,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "venue": venue,
    }


if __name__ == "__main__":
    loaded_bundle = load_model_bundle()
    user_sample = collect_user_input(loaded_bundle)
    output = predict_match(user_sample, bundle=loaded_bundle)
    print(f"\nModel: {output['model_name']}")
    print(f"Predicted Winner: {output['winner']} ({output['confidence_pct']:.1f}%)")
    print(f"  {output['team1']}: {output['team1_prob_pct']:.1f}% (Elo {output['context']['team1_elo']})")
    print(f"  {output['team2']}: {output['team2_prob_pct']:.1f}% (Elo {output['context']['team2_elo']})")
    print(
        f"  H2H: {output['team1']} {output['context']['h2h'][output['team1']]} - "
        f"{output['context']['h2h'][output['team2']]} {output['team2']}"
    )
