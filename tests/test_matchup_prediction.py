import unittest

import numpy as np
import pandas as pd

from src.predict import predict_match, validate_match_sample
from src.preprocessing import (
    DATASET_PATH,
    MatchState,
    build_matchup_lookup,
    build_point_in_time_dataset,
    build_team_prior_lookup,
    clean_dataset,
    get_matchup_prediction,
    get_team_prior_prediction,
    mirror_training_data,
)
from src.train_model import train_and_evaluate


class MatchupPredictionTests(unittest.TestCase):
    def test_clean_dataset_strips_whitespace_and_canonicalizes_entities(self):
        raw = pd.DataFrame(
            [
                {
                    "season": " 2015 ",
                    "city": " Bangalore ",
                    "team1": " Delhi Daredevils ",
                    "team2": " Kings XI Punjab ",
                    "toss_winner": " Delhi Daredevils ",
                    "toss_decision": " FIELD ",
                    "venue": " Feroz Shah Kotla ",
                    "winner": " Delhi Daredevils ",
                }
            ]
        )
        cleaned = clean_dataset(raw)
        self.assertEqual(cleaned.loc[0, "city"], "Bengaluru")
        self.assertEqual(cleaned.loc[0, "team1"], "Delhi Capitals")
        self.assertEqual(cleaned.loc[0, "team2"], "Punjab Kings")
        self.assertEqual(cleaned.loc[0, "venue"], "Arun Jaitley Stadium")
        self.assertEqual(cleaned.loc[0, "toss_decision"], "field")

    def test_point_in_time_features_have_zero_future_leakage(self):
        df_a = pd.DataFrame(
            [
                {
                    "season": 2020,
                    "city": "Mumbai",
                    "team1": "Mumbai Indians",
                    "team2": "Chennai Super Kings",
                    "toss_winner": "Mumbai Indians",
                    "toss_decision": "field",
                    "venue": "Wankhede Stadium",
                    "winner": "Mumbai Indians",
                },
                {
                    "season": 2021,
                    "city": "Chennai",
                    "team1": "Chennai Super Kings",
                    "team2": "Mumbai Indians",
                    "toss_winner": "Chennai Super Kings",
                    "toss_decision": "bat",
                    "venue": "MA Chidambaram Stadium",
                    "winner": "Chennai Super Kings",
                },
            ]
        )
        df_b = df_a.copy()
        # Flip the future match winner; earlier match features MUST remain identical.
        df_b.loc[1, "winner"] = "Mumbai Indians"

        X_a, _, _, _ = build_point_in_time_dataset(clean_dataset(df_a))
        X_b, _, _, _ = build_point_in_time_dataset(clean_dataset(df_b))
        pd.testing.assert_series_equal(X_a.iloc[0], X_b.iloc[0])

    def test_features_are_strictly_antisymmetric(self):
        state = MatchState()
        state.update(
            2020,
            "Mumbai Indians",
            "Chennai Super Kings",
            "Mumbai Indians",
            "field",
            "Wankhede Stadium",
            "Mumbai",
            "Mumbai Indians",
        )
        f_ab = state.extract_features(
            2021, "Mumbai Indians", "Chennai Super Kings", "Mumbai Indians", "field", "Wankhede Stadium"
        )
        f_ba = state.extract_features(
            2021, "Chennai Super Kings", "Mumbai Indians", "Mumbai Indians", "field", "Wankhede Stadium"
        )
        for key in f_ab:
            self.assertAlmostEqual(f_ab[key], -f_ba[key], places=10, msg=f"Feature {key} not anti-symmetric")

    def test_mirror_training_data_doubles_and_balances_target(self):
        cleaned = clean_dataset(pd.read_csv(DATASET_PATH))
        X, y, _, _ = build_point_in_time_dataset(cleaned)
        X_mir, y_mir = mirror_training_data(X, y)
        self.assertEqual(len(X_mir), 2 * len(X))
        self.assertAlmostEqual(y_mir.mean(), 0.5, places=10)

    def test_validate_match_sample_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            validate_match_sample(
                {
                    "season": 2024,
                    "team1": "Mumbai Indians",
                    "team2": "Mumbai Indians",
                    "toss_winner": "Mumbai Indians",
                    "toss_decision": "field",
                    "venue": "Wankhede Stadium",
                }
            )
        with self.assertRaises(ValueError):
            validate_match_sample(
                {
                    "season": 2024,
                    "team1": "Mumbai Indians",
                    "team2": "Chennai Super Kings",
                    "toss_winner": "Rajasthan Royals",
                    "toss_decision": "field",
                    "venue": "Wankhede Stadium",
                }
            )

    def test_end_to_end_prediction_is_symmetric_and_valid(self):
        bundle = train_and_evaluate(DATASET_PATH, save_artifacts=False)
        sample_ab = {
            "season": bundle["metadata"]["max_season"] + 1,
            "team1": "Mumbai Indians",
            "team2": "Chennai Super Kings",
            "toss_winner": "Mumbai Indians",
            "toss_decision": "field",
            "venue": "Wankhede Stadium",
        }
        sample_ba = dict(sample_ab, team1="Chennai Super Kings", team2="Mumbai Indians")
        res_ab = predict_match(sample_ab, bundle=bundle)
        res_ba = predict_match(sample_ba, bundle=bundle)

        self.assertIn(res_ab["winner"], {"Mumbai Indians", "Chennai Super Kings"})
        self.assertAlmostEqual(res_ab["team1_prob_pct"] + res_ab["team2_prob_pct"], 100.0, places=5)
        self.assertAlmostEqual(res_ab["team1_prob_pct"] + res_ba["team1_prob_pct"], 100.0, places=5)
        self.assertTrue(np.isfinite(bundle["metrics"]["cv"]["log_loss"]))

    def test_matchup_lookup_returns_team_with_more_history(self):
        df = pd.DataFrame(
            [
                {"team1": "Mumbai Indians", "team2": "Chennai Super Kings", "winner": "Mumbai Indians"},
                {"team1": "Mumbai Indians", "team2": "Chennai Super Kings", "winner": "Mumbai Indians"},
                {"team1": "Mumbai Indians", "team2": "Chennai Super Kings", "winner": "Chennai Super Kings"},
            ]
        )
        lookup = build_matchup_lookup(df)
        prediction = get_matchup_prediction(
            {"team1": "Mumbai Indians", "team2": "Chennai Super Kings"},
            lookup,
        )
        self.assertEqual(prediction, "Mumbai Indians")

    def test_matchup_lookup_handles_reversed_team_order(self):
        df = pd.DataFrame(
            [
                {"team1": "Chennai Super Kings", "team2": "Mumbai Indians", "winner": "Mumbai Indians"},
                {"team1": "Chennai Super Kings", "team2": "Mumbai Indians", "winner": "Mumbai Indians"},
                {"team1": "Chennai Super Kings", "team2": "Mumbai Indians", "winner": "Chennai Super Kings"},
            ]
        )
        lookup = build_matchup_lookup(df)
        prediction = get_matchup_prediction(
            {"team1": "Mumbai Indians", "team2": "Chennai Super Kings"},
            lookup,
        )
        self.assertEqual(prediction, "Mumbai Indians")

    def test_team_prior_lookup_prefers_team_with_more_history(self):
        df = pd.DataFrame(
            [
                {"team1": "Mumbai Indians", "team2": "Chennai Super Kings", "winner": "Mumbai Indians"},
                {"team1": "Mumbai Indians", "team2": "Chennai Super Kings", "winner": "Mumbai Indians"},
                {"team1": "Mumbai Indians", "team2": "Chennai Super Kings", "winner": "Chennai Super Kings"},
            ]
        )
        lookup = build_team_prior_lookup(df)
        prediction = get_team_prior_prediction(
            {"team1": "Mumbai Indians", "team2": "Chennai Super Kings"},
            lookup,
        )
        self.assertEqual(prediction, "Mumbai Indians")


if __name__ == "__main__":
    unittest.main()
