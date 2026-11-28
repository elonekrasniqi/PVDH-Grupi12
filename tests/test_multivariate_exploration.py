import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "multivariate_exploration",
    ROOT / "src" / "phase_2" / "5_1_multivariate_data_exploration.py")
exploration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exploration)


def make_data(n=400):
    """Small 3A-like data."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({feature: rng.integers(1, 100, n).astype(float)
                       for feature in exploration.NUMERIC})
    df["customer_id"] = rng.integers(0, 50, n)
    df["is_fraud"] = rng.integers(0, 2, n)
    df["distance_from_home"] = rng.integers(0, 2, n).astype(float)
    df["card_present"] = rng.integers(0, 2, n)
    df["high_risk_merchant"] = rng.integers(0, 2, n)
    df["country"] = rng.choice(["USA", "Japan", "Brazil"], n)
    df["currency"] = df["country"].map({"USA": "USD", "Japan": "JPY", "Brazil": "BRL"})
    df["channel"] = rng.choice(["web", "pos"], n)
    df["merchant_category"] = rng.choice(["Gas", "Travel"], n)
    df["transaction_hour"] = rng.integers(0, 24, n)
    df["transaction_amount_category"] = rng.choice(["Low", "High"], n)
    df["amount_usd_capped"] = df["amount_usd"].clip(upper=50)
    return df


class TestMultivariateExploration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = exploration.prepare(make_data())

    def test_capped_values_are_used(self):
        self.assertEqual(exploration.numeric_frame(self.data)["amount_usd"].max(), 50)
        self.assertGreater(
            exploration.numeric_frame(self.data, capped=False)["amount_usd"].max(), 50)

    def test_constant_column_is_left_out(self):
        data = self.data.assign(high_risk_merchant=0)
        self.assertNotIn("high_risk_merchant", exploration.numeric_frame(data))

    def test_covariance_matrix(self):
        frame = exploration.numeric_frame(self.data)
        matrix = exploration.covariance_matrix(frame)
        np.testing.assert_allclose(matrix, matrix.T)
        np.testing.assert_allclose(np.diag(matrix), frame.var())

    def test_every_pair_once(self):
        result = exploration.correlation_pairs(self.data)
        n = exploration.numeric_frame(self.data).shape[1]
        self.assertEqual(len(result), n * (n - 1) // 2)
        self.assertTrue(result[["pearson", "spearman"]].abs().max().max() <= 1)

    def test_monotonic_relationship(self):
        data = self.data.copy()
        data["customer_txn_count"] = np.exp(data["customer_away_share"] / 5)
        result = exploration.correlation_pairs(data)
        pair = result[(result["feature_a"] == "customer_txn_count")
                      & (result["feature_b"] == "customer_away_share")].iloc[0]
        self.assertAlmostEqual(pair["spearman"], 1.0)
        self.assertLess(pair["pearson"], 0.8)
        self.assertIn("monotonic", pair["note"])

    def test_cramers_v(self):
        a = pd.Series(["x", "y"] * 50)
        self.assertAlmostEqual(exploration.cramers_v(a, a), 1.0)
        b = pd.Series(["p", "p", "q", "q"] * 25)
        self.assertAlmostEqual(exploration.cramers_v(a, b), 0.0)

    def test_correlation_ratio(self):
        groups = ["a", "a", "b", "b"]
        self.assertAlmostEqual(exploration.correlation_ratio(groups, [1, 1, 5, 5]), 1.0)
        self.assertAlmostEqual(exploration.correlation_ratio(groups, [1, 5, 1, 5]), 0.0)

    def test_cube_roll_ups_add_up(self):
        cube = exploration.data_cube(self.data)
        for _, view in cube.groupby(["dimension_1", "dimension_2"]):
            total = view[(view["value_1"] == "ALL") & (view["value_2"] == "ALL")]
            cells = view[(view["value_1"] != "ALL") & (view["value_2"] != "ALL")]
            self.assertEqual(total["count"].iloc[0], len(self.data))
            self.assertEqual(cells["count"].sum(), len(self.data))
            self.assertEqual(cells["fraud_count"].sum(), self.data["is_fraud"].sum())

    def test_case_variants_are_merged(self):
        data = make_data(4)
        data["country"] = ["Brazil", "Brazil", "BRAZIL", " brazil "]
        self.assertEqual(set(exploration.prepare(data)["country"]), {"Brazil"})

    def test_pca_variance(self):
        table, points = exploration.pca_exploration(self.data)
        table = table.set_index("row")
        self.assertAlmostEqual(table.loc["explained_variance_ratio"].sum(), 1.0, places=2)
        self.assertEqual(points.shape, (len(self.data), 2))
        self.assertNotIn("is_fraud", table.index)

    def test_missing_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "3A.csv"
            self.data.drop(columns="is_fraud").to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "is_fraud"):
                exploration.main(path, folder)

    def test_outputs_are_written(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "3A.csv"
            make_data().to_csv(path, index=False)
            exploration.main(path, folder)
            self.assertEqual(len(list(Path(folder).glob("5?_*"))), 11)


if __name__ == "__main__":
    unittest.main()
