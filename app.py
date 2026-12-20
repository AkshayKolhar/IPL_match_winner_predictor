"""Streamlit web interface for leak-free IPL match win-probability prediction."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.predict import load_model_bundle, predict_match
from src.preprocessing import FEATURE_LABELS, MODEL_PATH, MatchState

st.set_page_config(
    page_title="IPL match winner predictor",
    page_icon=":material/sports_cricket:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading trained model bundle...")
def get_bundle() -> dict:
    return load_model_bundle(MODEL_PATH)


def format_form(results: list[int]) -> str:
    if not results:
        return "No recent matches"
    return " ".join("W" if r == 1 else "L" for r in results)


st.title("IPL match winner predictor", anchor=False)
st.caption(
    "Symmetric binary win-probability model built with point-in-time Elo ratings, "
    "rolling form, venue chasing rates, and chronological walk-forward validation."
)

try:
    bundle = get_bundle()
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

meta = bundle["metadata"]
metrics = bundle["metrics"]
teams = meta["teams"]
venues = meta["venues"]
venue_city_map = meta.get("venue_city_map", {})
state = MatchState.from_dict(bundle["state"])

if meta["n_matches"] < 200:
    st.warning(
        f"Currently trained on a small sample ({meta['n_matches']} matches across "
        f"{meta['min_season']}-{meta['max_season']}). Drop a full Kaggle/Cricsheet "
        "`dataset/matches.csv` (1,100+ matches) and re-run `python src/train_model.py` "
        "for competitive real-world accuracy.",
        icon=":material/warning:",
    )

with st.sidebar:
    st.header("Match setup")
    default_season = min(int(meta["max_season"]) + 1, 2030)
    season = st.number_input(
        "Season",
        min_value=2008,
        max_value=2030,
        value=default_season,
        step=1,
        key="input_season",
    )

    default_t1 = teams.index("Mumbai Indians") if "Mumbai Indians" in teams else 0
    team1 = st.selectbox("Team 1", teams, index=default_t1, key="input_team1")

    team2_options = [t for t in teams if t != team1]
    default_t2 = team2_options.index("Chennai Super Kings") if "Chennai Super Kings" in team2_options else 0
    team2 = st.selectbox("Team 2", team2_options, index=default_t2, key="input_team2")

    toss_winner = st.segmented_control(
        "Toss winner",
        options=[team1, team2],
        default=team1,
        key="input_toss_winner",
    )
    if toss_winner not in {team1, team2}:
        toss_winner = team1

    toss_decision = st.segmented_control(
        "Toss decision",
        options=["field", "bat"],
        default="field",
        key="input_toss_decision",
    )
    if toss_decision not in {"bat", "field"}:
        toss_decision = "field"

    default_venue = venues.index("Wankhede Stadium") if "Wankhede Stadium" in venues else 0
    venue = st.selectbox("Venue", venues, index=default_venue, key="input_venue")
    city = venue_city_map.get(venue, "Unknown")
    st.caption(f"City: {city}")

tab_predict, tab_performance, tab_elo = st.tabs(
    [
        "Match prediction",
        "Model performance",
        "Team Elo ratings",
    ],
)

with tab_predict:
    sample = {
        "season": int(season),
        "team1": team1,
        "team2": team2,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "venue": venue,
    }
    result = predict_match(sample, bundle=bundle)
    ctx = result["context"]

    with st.container(border=True):
        st.subheader(f"{team1} vs {team2}", anchor=False)
        st.badge(
            f"Model: {result['model_name']}",
            icon=":material/model_training:",
            color="blue",
        )

        st.markdown(f"**Predicted winner:** {result['winner']} ({result['confidence_pct']:.1f}% chance)")
        st.progress(result["team1_prob_pct"] / 100.0)

        with st.container(horizontal=True):
            st.metric(
                f"{team1} win chance",
                f"{result['team1_prob_pct']:.1f}%",
                delta=f"Elo {ctx['team1_elo']:.0f}",
                border=True,
            )
            st.metric(
                f"{team2} win chance",
                f"{result['team2_prob_pct']:.1f}%",
                delta=f"Elo {ctx['team2_elo']:.0f}",
                border=True,
            )
            st.metric(
                "Head-to-head",
                f"{ctx['h2h'][team1]} - {ctx['h2h'][team2]}",
                delta=f"{team1[:3].upper()} vs {team2[:3].upper()}",
                border=True,
            )
            st.metric(
                "Venue chase win rate",
                f"{ctx['venue_chase_pct']:.0f}%",
                delta=f"{ctx['venue_games']} matches",
                border=True,
            )

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.subheader("Matchup context", anchor=False)
            context_df = pd.DataFrame(
                [
                    {
                        "Team": team1,
                        "Elo": ctx["team1_elo"],
                        "Record (W-L)": ctx["team1_record"],
                        "Recent form": format_form(ctx["team1_recent"]),
                        "Home ground": "Yes" if ctx["team1_home"] else "No",
                        "Innings": "Chasing" if ctx["chasing_team"] == team1 else "Defending",
                    },
                    {
                        "Team": team2,
                        "Elo": ctx["team2_elo"],
                        "Record (W-L)": ctx["team2_record"],
                        "Recent form": format_form(ctx["team2_recent"]),
                        "Home ground": "Yes" if ctx["team2_home"] else "No",
                        "Innings": "Chasing" if ctx["chasing_team"] == team2 else "Defending",
                    },
                ]
            )
            st.dataframe(context_df, hide_index=True, width="stretch")

    with col_right:
        with st.container(border=True):
            st.subheader("Feature differentials (Team 1 minus Team 2)", anchor=False)
            feat_rows = [
                {
                    "Feature": FEATURE_LABELS.get(k, k),
                    "Value": round(v, 3),
                }
                for k, v in result["features"].items()
            ]
            st.dataframe(pd.DataFrame(feat_rows), hide_index=True, width="stretch")

with tab_performance:
    cv = metrics["cv"]
    holdout = metrics["holdout"]

    with st.container(horizontal=True):
        st.metric("Selected model", bundle["model_name"], border=True)
        st.metric("Walk-forward CV log loss", f"{cv['log_loss']:.3f}", border=True)
        st.metric("Walk-forward CV accuracy", f"{cv['accuracy'] * 100:.1f}%", border=True)
        st.metric("Holdout log loss", f"{holdout['log_loss']:.3f}", border=True)
        st.metric("Holdout accuracy", f"{holdout['accuracy'] * 100:.1f}%", border=True)

    comp_df = pd.DataFrame(metrics["comparison"])
    with st.container(border=True):
        st.subheader("Model comparison (walk-forward season CV and chronological holdout)", anchor=False)
        st.caption(
            f"CV evaluated on {cv['n_samples']} out-of-sample matches; "
            f"holdout covers seasons {meta['holdout_seasons']} ({meta['holdout_samples']} matches). "
            "Coin-flip log loss baseline is 0.693."
        )
        st.dataframe(
            comp_df.style.format(
                {
                    "CV Log Loss": "{:.4f}",
                    "CV Brier": "{:.4f}",
                    "CV ROC-AUC": "{:.4f}",
                    "CV Accuracy": "{:.3f}",
                    "Holdout Log Loss": "{:.4f}",
                    "Holdout Brier": "{:.4f}",
                    "Holdout ROC-AUC": "{:.4f}",
                    "Holdout Accuracy": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )

    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        with st.container(border=True):
            st.subheader("CV log loss by model (lower is better)", anchor=False)
            chart_df = comp_df.set_index("Model")[["CV Log Loss"]].sort_values("CV Log Loss")
            st.bar_chart(chart_df)

    with col_chart2:
        with st.container(border=True):
            st.subheader("Feature influence in deployed model", anchor=False)
            fi_df = pd.DataFrame(
                [
                    {"Feature": FEATURE_LABELS.get(k, k), "Weight": v}
                    for k, v in metrics["feature_weights"].items()
                ]
            ).sort_values("Weight", ascending=False)
            st.bar_chart(fi_df.set_index("Feature")[["Weight"]])

with tab_elo:
    elo_rows = []
    for team in teams:
        w = state.wins.get(team, 0)
        p = state.played.get(team, 0)
        elo_rows.append(
            {
                "Team": team,
                "Elo": round(state.get_elo(team), 1),
                "Played": p,
                "Wins": w,
                "Losses": p - w,
                "Win %": round((w / p * 100.0) if p > 0 else 0.0, 1),
                "Recent form": format_form(list(state.recent_results.get(team, []))),
            }
        )
    elo_df = pd.DataFrame(elo_rows).sort_values("Elo", ascending=False).reset_index(drop=True)

    with st.container(border=True):
        st.subheader("Current Elo power rankings", anchor=False)
        st.caption(
            f"Computed strictly chronologically through season {meta['max_season']} "
            f"with seasonal regression toward 1500."
        )
        st.bar_chart(elo_df.set_index("Team")[["Elo"]])
        st.dataframe(elo_df, hide_index=True, width="stretch")
