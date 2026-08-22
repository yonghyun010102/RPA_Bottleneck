"""Condition-label safeguards for FACD ablation analysis."""

from benchmarks.coser.run import _facd_condition


def test_alternate_alpha_is_not_labeled_as_final_full_facd() -> None:
    """Only the paper's all-component alpha=1 configuration enters full rows."""

    assert (
        _facd_condition(
            {
                "components": ["filter", "padding", "contrast"],
                "alpha": 1.0,
            }
        )
        == "full"
    )
    alternate = _facd_condition(
        {
            "components": ["filter", "padding", "contrast"],
            "alpha": 2.0,
        }
    )
    assert alternate == "filter+padding+contrast@alpha=2"
    assert alternate != "full"


def test_nonpaper_padding_or_classifier_is_not_labeled_full() -> None:
    """Paper-full statistics exclude otherwise all-component ablations."""

    custom_padding = _facd_condition(
        {
            "components": ["filter", "padding", "contrast"],
            "alpha": 1.0,
            "minimum_non_pa_fields": 5,
        }
    )
    assert custom_padding == "filter+padding+contrast@min_fields=5"
    assert custom_padding != "full"

    custom_classifier = _facd_condition(
        {
            "components": "full",
            "alpha": 1.0,
            "classifier_model": "example/nonpaper-classifier",
        }
    )
    assert custom_classifier == "full@classifier=example/nonpaper-classifier"
    assert custom_classifier != "full"
