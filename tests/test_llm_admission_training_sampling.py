import pytest

from scripts.train_llm_admission_lora import (
    gate_state_reference_map,
    oversample_gate_states,
)


class _FakeDataset:
    def __init__(self, rows):
        self.rows = list(rows)

    def __getitem__(self, key):
        if key == "meta":
            return [row["meta"] for row in self.rows]
        raise KeyError(key)

    def select(self, indices):
        return _FakeDataset([self.rows[index] for index in indices])

    def shuffle(self, seed):
        assert seed == 42
        return self


def _row(day, trace, marker):
    return {
        "marker": marker,
        "meta": {
            "date": day,
            "sector": "auto",
            "ticker": "516110.SH",
            "base": "MR",
            "teacher_gate_trace": trace,
        },
    }


def test_state_sampling_can_be_locked_to_full_teacher_reference():
    ablated = _FakeDataset(
        [
            _row("2023-01-03", {"persistent_state": "inactive"}, "a"),
            _row("2023-01-04", {"persistent_state": "inactive"}, "b"),
            _row("2023-01-05", {"persistent_state": "inactive"}, "c"),
        ]
    )
    reference = _FakeDataset(
        [
            _row("2023-01-03", {"persistent_state": "written"}, "ref-a"),
            _row("2023-01-04", {"persistent_state": "active"}, "ref-b"),
            _row(
                "2023-01-05",
                {"persistent_state": "inactive", "price_confirmation": "pass"},
                "ref-c",
            ),
        ]
    )

    sampled = oversample_gate_states(
        ablated,
        {"written": 4, "active": 2, "price_pass": 4},
        reference_traces=gate_state_reference_map(reference),
    )

    assert [row["marker"] for row in sampled.rows] == [
        "a",
        "a",
        "a",
        "a",
        "b",
        "b",
        "c",
        "c",
        "c",
        "c",
    ]


def test_state_sampling_reference_rejects_missing_identity():
    ablated = _FakeDataset([_row("2023-01-03", {}, "a")])
    reference = _FakeDataset([_row("2023-01-04", {}, "ref")])

    with pytest.raises(ValueError, match="missing 1 train identities"):
        oversample_gate_states(
            ablated,
            {"written": 4},
            reference_traces=gate_state_reference_map(reference),
        )
