"""Run after a full training job. Compare structural invariants and numeric tolerances."""
import json
from pathlib import Path


def verify() -> None:
    """Fail loudly on changed counts, absent comparisons or excessive score drift."""
    actual = json.loads(Path("data/processed/results.json").read_text())
    expected = json.loads(Path("results/reference.json").read_text())
    assert actual["fold_one"] == expected["fold_one"]
    assert actual["official"]["overlap_ids"] == expected["official"]["overlap_ids"]
    for tag in ["clean", "official"]:
        run = actual[tag]
        assert run["sizes"] == expected[tag]["sizes"]
        assert run["models"].keys() == expected[tag]["models"].keys()
        for name, row in run["models"].items():
            assert row["pair_counts"][2] == 1767
            assert row["gap_counts"][2][2] == 535
            assert sum(map(sum, row["confusion"])) == 2405
            for metric in ["pair_f1", "token_f1", "emotion_macro_f1"]:
                ref = expected[tag]["models"][name][metric]
                tolerance = .003 if name in ("last_two_rule", "pipeline", "last_two") else .035
                assert abs(row[metric] - ref) < tolerance, (tag, name, metric, row[metric], ref)
        assert run["models"]["last_two_rule"]["far_pair_recall"] == 0
        assert run["models"]["best_reach"]["far_pair_recall"] > 0
        gated = run["models"]["gated_rule"]
        learned = run["models"]["best_reach"]
        assert gated["confusion"] == learned["confusion"] == run["models"]["best_rule"]["confusion"]
        assert gated["gap_counts"][2] == [0, 0, 535]
        assert learned["detail"]["neutral_alarms"] <= gated["detail"]["neutral_alarms"]
        assert gated["detail"]["neutral_alarms"] <= run["models"]["best_rule"]["detail"]["neutral_alarms"]
        assert "best_reach minus gated_rule" in run["paired_95ci"]
        print(tag, "verified", len(run["models"]), "rows")


def verify_folds() -> None:
    """Check matched decisions in each fold without assuming a preferred winner."""
    rows = json.loads(Path("data/processed/robustness.json").read_text())["folds"]
    assert len(rows) == 3 and sum(row["turns"] for row in rows) == 7341
    for row in rows:
        alarms = row["neutral_alarms"]
        assert alarms["context"] <= alarms["gated_rule"] <= alarms["both"]
        assert 0 <= row["gated_rule"] <= 1
        if row["policy"][2] == 0:
            assert row["gated_rule"] == row["both"]
    print("Three matched folds verified")


if __name__ == "__main__":
    verify()
    verify_folds()
