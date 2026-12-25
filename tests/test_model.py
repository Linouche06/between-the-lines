"""Run with python -m unittest discover -s tests."""
from importlib.util import find_spec
import unittest
from pathlib import Path

import joblib
import numpy as np

from models.advanced import select
from models.utils import pair_features
from src.evaluation import f1, pair_score, paired_interval
from src.inference import predict
from src.preprocessing import Example, load, parse, tokens


class ModelTests(unittest.TestCase):
    """Cover data validation, leakage, model output and evaluation."""

    def test_input(self) -> None:
        """Reject missing speakers, empty messages and empty histories."""
        for bad in ("", "Hi", "A: ", ": Hi", "A: hi\n\nB: hello"):
            with self.assertRaises(ValueError):
                parse(bad)
        self.assertEqual(parse("A: It's 4:30."), [("A", "It's 4:30.")])

    def test_tokens(self) -> None:
        """Offsets preserve punctuation and contractions."""
        self.assertEqual([m.group() for m in tokens("I'm here!")], ["I'm", "here", "!"])

    def test_links(self) -> None:
        """Allow shared causes, suppress neutral predictions and test ablation."""
        probs = np.array([0.6, 0.1, 0.5])
        self.assertEqual(select("anger", probs, 0.5, "pipeline")[1], {0, 2})
        self.assertFalse(select("neutral", probs, 0.5, "pipeline")[1])
        e = Example("x", parse("A: What?"))
        self.assertNotIn("gap", pair_features(e, 0, "distance"))

    def test_metrics(self) -> None:
        """A correct link with the wrong emotion earns zero pair credit."""
        e = Example("x", parse("A: Oh!"), "surprise", {0: {0}})
        self.assertEqual(pair_score([e], [("anger", {0})]), 0)
        self.assertEqual(pair_score([e], [("surprise", {0})]), 1)
        self.assertAlmostEqual(f1(1, 2, 1), 2/3)
        matrix = np.array([[1, 2, 2], [0, 1, 1]])
        self.assertEqual(paired_interval(matrix, matrix, 20, 42), [0, 0])

    def test_annotations(self) -> None:
        """Check split sizes and ensure all evidence is available at prediction time."""
        examples = load("valid")
        self.assertEqual(len(examples), 493)
        self.assertEqual(sum(len(e.evidence) for e in examples), 328)
        for e in examples:
            self.assertTrue(all(0 <= i < len(e.turns) for i in e.evidence))

    def test_forward(self) -> None:
        """Run all three fitted estimators on an unseen dialogue."""
        model = joblib.load(Path("models/pipeline.joblib"))
        turns = parse("A: My dog died yesterday.\nB: I'm so sorry to hear that.")
        output = predict(model, turns)
        self.assertEqual(len(output["links"]), 2)
        self.assertTrue(0 <= output["confidence"] <= 1)
        self.assertIn(output["emotion"], model["emotion"].classes_)
        self.assertIn(0, output["spans"])

    @unittest.skipUnless(find_spec("streamlit"), "Install Streamlit")
    def test_app(self) -> None:
        """Exercise every sample, an invalid input, and a reduced context window."""
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        for option in app.selectbox[0].options:
            app.selectbox[0].select(option).run()
            self.assertFalse(app.exception)
        app.radio[0].set_value("Reaction only").run()
        self.assertFalse(app.exception)
        app.text_area[0].set_value("missing speaker").run()
        self.assertTrue(app.warning)
