import unittest

from app.engine import DenseNetwork, make_dataset, train_experiment


class EngineTests(unittest.TestCase):
    def test_supported_datasets_have_expected_shapes(self):
        for name in ("xor", "and", "or"):
            x, y = make_dataset(name)
            self.assertEqual(x.shape, (4, 2))
            self.assertEqual(y.shape, (4, 1))

    def test_network_forward_returns_probabilities(self):
        model = DenseNetwork(2, 6, 1)
        x, _ = make_dataset("xor")
        predictions = model.predict(x)
        self.assertEqual(predictions.shape, (4, 1))
        self.assertTrue(((predictions >= 0) & (predictions <= 1)).all())

    def test_xor_experiment_learns(self):
        result = train_experiment("xor", epochs=3000, learning_rate=0.8, hidden_size=8)
        self.assertGreaterEqual(result["accuracy"], 0.75)
        self.assertEqual(len(result["predictions"]), 4)
        self.assertGreater(result["parameter_count"], 0)

    def test_export_round_trip_preserves_predictions(self):
        model = DenseNetwork(2, 5, 1)
        x, _ = make_dataset("and")
        restored = DenseNetwork.from_export(model.export())
        self.assertTrue((abs(model.predict(x) - restored.predict(x)) < 1e-10).all())


if __name__ == "__main__":
    unittest.main()
