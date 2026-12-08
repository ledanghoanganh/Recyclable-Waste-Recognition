"""Unit tests for app/bin_rules.py."""

from __future__ import annotations

import bin_rules


def test_class_names_match_contract() -> None:
    assert bin_rules.CLASS_NAMES == ("paper", "plastic", "glass", "metal", "organic")


def test_all_classes_have_valid_bin_info() -> None:
    expected_keys = {"name", "color", "icon", "instruction"}
    for label in bin_rules.CLASS_NAMES:
        info = bin_rules.get_bin_info(label)
        assert set(info.keys()) == expected_keys
        assert all(isinstance(val, str) and val for val in info.values())
        assert info["color"].startswith("#")
        assert info["icon"].startswith(":material/") and info["icon"].endswith(":")


def test_label_normalization() -> None:
    assert bin_rules.get_bin_info(" Paper ") == bin_rules.get_bin_info("paper")
    assert bin_rules.get_bin_info("ORGANIC") == bin_rules.get_bin_info("organic")


def test_unknown_label_returns_fallback() -> None:
    assert bin_rules.get_bin_info("unknown") == bin_rules.DEFAULT_BIN_INFO


def test_returned_dict_is_copy() -> None:
    info = bin_rules.get_bin_info("paper")
    info["name"] = "mutated"
    assert bin_rules.BIN_INFO["paper"]["name"] != "mutated"
