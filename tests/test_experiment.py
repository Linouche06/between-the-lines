"""Hand-calculated examples protect aggregation, split isolation and demo behavior."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np

from models.advanced import select
from models.baseline import gated_two, last_two
from models.context import candidates, choose
from models.utils import word_features
from src.evaluation import evaluate
from src.inference import compare
from src.preprocessing import Example, load, parse
from src.splits import conversations, decontaminate, overlaps, unique
from src.training import fold_one


class ExperimentTests(unittest.TestCase):
    """Cover the model-independent rules and the complete evaluator."""

    def test_local_rule(self) -> None:
        """Handle missing predecessors, neutral reactions and multiple sources."""
        e = Example("a", parse("X: Hi"))
        self.assertEqual(last_two(e, "fear"), {0})
        e.turns = parse("X: Hi\nY: No\nX: Oh")
        self.assertEqual(last_two(e, "anger"), {1, 2})
        self.assertEqual(last_two(e, "neutral"), set())

    def test_evaluate(self) -> None:
        """Hand count a distant hit, a false positive and a wrong-emotion source."""
        a = Example("a", parse("A: Yes\nB: Why\nA: Happy"), "happiness", {0: {0}, 2: {0}})
        b = Example("b", parse("A: No"), "anger", {0: {0}})
        pairs = [("happiness", {0, 1}), ("fear", {0})]
        with patch("src.evaluation.extract", side_effect=[{0: {0}, 1: {0}}, {0: {0}}]):
            m, counts, errors = evaluate([a, b], pairs, None)
        self.assertEqual(counts.tolist(), [[1, 2, 2], [0, 1, 1]])
        self.assertAlmostEqual(m["pair_f1"], 1/3)
        self.assertAlmostEqual(m["cause_f1"], 2/3)
        self.assertAlmostEqual(m["token_f1"], 2/3)
        self.assertAlmostEqual(m["distance_weighted_f1"], 8/11)
        self.assertEqual(m["far_pair_recall"], 1)
        self.assertEqual(m["gap_counts"][2], [1, 1, 1])
        self.assertEqual([e["category"] for e in errors], ["misplaced evidence", "wrong emotion"])

    def test_same_transcript(self) -> None:
        """Two distinct IDs with matching transcripts form one bootstrap unit."""
        turns = parse("A: Oh!")
        a = Example("x", turns, "surprise", {0: {0}})
        b = Example("y", turns, "surprise", {0: {0}})
        with patch("src.evaluation.extract", return_value={0: {0}}):
            _, counts, _ = evaluate([a, b], [("surprise", {0}), ("fear", {0})], None)
        self.assertEqual(counts.tolist(), [[1, 2, 2]])
        with self.assertRaises(ValueError):
            evaluate([a, b], [("neutral", set())], None)

    def test_reused_source(self) -> None:
        """A fitted tagger can select different evidence for the same source."""
        from src.inference import extract
        model = joblib.load("models/pipeline.joblib")
        rows = [e for e in load("test") if e.dialogue == "te_935" and len(e.turns) in (5, 7)]
        self.assertEqual(len(rows), 2)
        for name, same in [("spans", True), ("conditioned", False)]:
            a, b = [extract(model[name], e, {2}) for e in rows]
            self.assertEqual(a == b, same)

    def test_short_filter(self) -> None:
        """On the lexical model, cropping preserves every surviving local link score."""
        from src.robustness import link_predictions
        from src.inference import predict
        model = joblib.load("models/pipeline.joblib")
        turns = parse("A: I got in!\nB: Where?\nA: I'm so happy!")
        full = predict(model, turns)
        short = predict(model, turns[-2:])
        np.testing.assert_allclose(full["links"][-2:], short["links"])
        output = link_predictions([Example("id", turns)], [(full["emotion"], full["links"])],
                                  "short", model["threshold"])
        self.assertEqual(output[0][1], {i + 1 for i in short["spans"]})

    def test_empty_evidence(self) -> None:
        """A correct emotional abstention has no false positive and no pair reward."""
        e = Example("a", parse("A: Hmm"), "sadness", latent=True)
        m, _, errors = evaluate([e], [("sadness", set())], None)
        self.assertEqual(m["pair_f1"], 0)
        self.assertEqual(m["detail"]["implicit_right"], 1)
        self.assertFalse(errors)

    def test_duplicate_bootstrap_unit(self) -> None:
        """Identical conversations resample together under different IDs."""
        rows = [Example(k, [("A", "Hello")], "neutral") for k in ("x", "y")]
        _, counts, _ = evaluate(rows, [("neutral", set())]*2, None)
        self.assertEqual(len(counts), 1)
        self.assertEqual(len(unique(rows)), 1)

    def test_alignment(self) -> None:
        """Keep mixed latent/explicit labels, merge spans and skip future evidence."""
        row = dict(speaker="A", utterance="Yes, yes now", emotion="happy")
        row["expanded emotion cause evidence"] = [1, 1, "b", 2]
        row["expanded emotion cause span"] = ["yes", "now", "", "missing"]
        with patch.object(Path, "read_text", return_value=json.dumps({"d": [[row]]})):
            e = load("test")[0]
        self.assertEqual(e.evidence, {0: {0, 3}})
        self.assertEqual(e.offsets, [(0, 0, 3), (0, 9, 12)])
        self.assertTrue(e.latent)

    def test_clean_split(self) -> None:
        """Verify all pairwise overlap checks and unchanged official test support."""
        parts = tuple(load(k) for k in ["train", "valid", "test"])
        self.assertEqual(len(overlaps(parts[0], parts[2])[0]), 27)
        tr, va, te = decontaminate(*parts)
        self.assertEqual([len(conversations(s)) for s in [tr, va, te]], [751, 46, 225])
        for a, b in [(tr, va), (tr, te), (va, te)]:
            self.assertFalse(overlaps(a, b)[0])

    def test_fold_one(self) -> None:
        """Prevent accidental substitution of the end-to-end gold-label diagnostic."""
        m = fold_one()
        self.assertEqual(m["rows"], 7224)
        self.assertAlmostEqual(m["positive_f1"], 0.641157714, places=7)

    def test_shared_gate(self) -> None:
        """The gate can withhold all links without changing the predicted emotion."""
        from models.context import LABELS
        from src.training import matched_rule
        example = Example("demo", parse("A: Offer\nB: When?\nA: Yay!"))
        for score, expected in [(.549, set()), (.55, {1, 2}), (.551, {1, 2})]:
            probs = np.zeros((1, len(LABELS)))
            probs[0, LABELS.index("happiness")] = score
            probs[0, LABELS.index("neutral")] = 1 - score
            self.assertEqual(matched_rule([example], probs, .55), [("happiness", expected)])
        self.assertFalse(gated_two(example, "neutral", .99, .55))
        self.assertEqual(gated_two(Example("x", parse("A: Yes!")), "anger", .8, .55), {0})

    def test_policy(self) -> None:
        """A neutral decision or a weak emotion score suppresses every link."""
        values = np.array([.4, .4, .7])
        self.assertEqual(choose("fear", .8, values, (.4, .5, .5)), {1, 2})
        self.assertFalse(choose("fear", .2, values, (.4, .5, .5)))
        self.assertFalse(choose("neutral", .9, values, (.4, .5, .5)))
        self.assertEqual(select("fear", values, .8, "joint"), ("neutral", set()))

    def test_intervening_text(self) -> None:
        """Changing a middle turn must be able to alter features of an older link."""
        x, y = np.eye(2, 391)
        vectors = {"a": x, "b": y, "c": x}
        a = Example("a", parse("A: a\nB: b\nA: c"))
        b = Example("b", parse("A: a\nB: c\nA: c"))
        self.assertNotEqual(candidates(a, vectors)[0], candidates(b, vectors)[0])

    def test_conditioned_words(self) -> None:
        """The same source need not have identical highlights across reactions."""
        self.assertNotEqual(word_features("late again", False, "late"),
                            word_features("late again", False, "again"))

    def test_emotion_probes(self) -> None:
        """Guard against the original anger and negation failures on the fitted demo."""
        model = joblib.load("models/pipeline.joblib")
        turns = parse("A: The venue canceled our booking.\nB: The caterer sent us the menu.\nA: I am so angry!")
        output = compare(model, turns)
        self.assertEqual(output["Context"]["emotion"], "anger")
        self.assertGreater(output["Tone check"]["links"][0], output["Tone check"]["links"][1])
        negation = compare(model, parse("A: I'm not happy at all"))
        self.assertNotEqual(negation["Context"]["emotion"], "happiness")

    def test_explanation_panel(self) -> None:
        """Show the actual reasons for each source decision, also on cropped input."""
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file("app.py", default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value["Turn"].tolist(), [1, 2, 3])
        app.radio[0].set_value("Previous + reaction").run()
        self.assertEqual(app.dataframe[0].value["Turn"].tolist(), [2, 3])
        app.selectbox[0].select("Divorce · annotated").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.selectbox[1].options), 4)
        app.radio[1].set_value("Gated rule").run()
        self.assertFalse(app.exception)
        self.assertIn("Same emotion and", " ".join(c.value for c in app.caption))

    def test_interaction(self) -> None:
        """Exercise the slider, alternative window, annotation display and live edit."""
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file("app.py", default_timeout=45).run()
        app.slider[0].set_value(.1).run()
        app.radio[0].set_value("Previous + reaction").run()
        app.text_input[0].set_value("They just withdrew that offer.").run()
        self.assertFalse(app.exception)
        app.selectbox[0].select("Watch · annotated").run()
        self.assertIn("Human annotation", " ".join(x.value for x in app.subheader))
        app.text_area[0].set_value("A: <test>").run()
        self.assertFalse(app.exception)
        self.assertNotIn("Human annotation", " ".join(x.value for x in app.subheader))
