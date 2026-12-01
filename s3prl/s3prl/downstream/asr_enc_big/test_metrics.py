"""Focused tests for mixed-dataset ASR token and metric policy."""

from .create_shared_dict import (
    classify_recording_metric,
    compute_corpus_metrics,
    normalize_transcript,
)


def test_normalization_uses_boundaries_and_trailing_boundary():
    assert normalize_transcript(" a\t b ") == ["A", "|", "B", "|"]
    assert normalize_transcript("") == []


def test_recording_classification():
    assert classify_recording_metric("R001") == "uer"
    assert classify_recording_metric("train_42") == "wer"
    assert classify_recording_metric("train_42", uer_prefixes=("R", "train_")) == "uer"
    assert classify_recording_metric("OTUS_42") == "wer"
    assert classify_recording_metric("") is None


def test_metrics_are_corpus_aggregated_and_missing_is_not_100():
    native, meeteval = compute_corpus_metrics(
        ["A X |", "A B"],
        [["AX"], ["A", "B"]],
        ["A B |", "A B"],
        [["AB"], ["A", "B"]],
        ["R001", "OTUS_1"],
    )
    assert native == {"uer": 33.333333333333336, "wer": 0.0}
    # MeetEval is optional in lightweight environments.
    if meeteval["uer"] is not None:
        assert meeteval["uer"] == native["uer"]
        assert meeteval["wer"] == native["wer"]

    native, _ = compute_corpus_metrics(["A"], [["A"]], ["A"], [["A"]], [None])
    assert native == {"uer": None, "wer": None}
