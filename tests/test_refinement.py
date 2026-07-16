"""GDR refinement module + eval metric helpers."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from eval_gdr import _edited_ranges, _norm, _overlaps

from indic_phi.generation import mock_client
from indic_phi.refinement import GDR_PROMPTS, refine_text
from indic_phi.refinement.gdr import APPLY_MARKER


def test_prompts_contain_marker_and_text_slot():
    for name, prompt in GDR_PROMPTS.items():
        assert APPLY_MARKER in prompt, name
        assert prompt.rstrip().endswith("{text}"), name


def test_mock_refiner_masks_numeric_pii_keeps_names():
    text = "रोगी अमित तिवारी, आधार 3847 2910 4756, मोबाइल 9876543210, ईमेल a.t@mail.in"
    refined = refine_text(mock_client("refiner"), text)
    assert "3847 2910 4756" not in refined
    assert "9876543210" not in refined
    assert "a.t@mail.in" not in refined
    assert "अमित तिवारी" in refined          # digit-blind mock misses names
    assert len(refined) == len(text)         # same-length masking


def test_edited_ranges_localize_the_change():
    original = "abc 1234 def"
    refined = "abc 9999 def"
    ranges = _edited_ranges(original, refined)
    assert ranges and all(4 <= i1 and i2 <= 8 for i1, i2 in ranges)
    assert _overlaps(ranges, 4, 8)
    assert not _overlaps(ranges, 0, 3)
    assert not _overlaps(ranges, 9, 12)


def test_edited_ranges_empty_when_unchanged():
    assert _edited_ranges("same text", "same text") == []


def test_norm_collapses_whitespace():
    assert _norm("3847  2910\n4756") == "3847 2910 4756"
