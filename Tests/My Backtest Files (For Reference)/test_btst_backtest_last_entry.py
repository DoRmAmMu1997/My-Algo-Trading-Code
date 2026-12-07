"""Tests for the BTST backtest's ``--last-entry`` flag.

The live BTST worker stops opening new legs at 15:15, but the backtest engine
defaults to 15:29. The flag lets the backtest measure the live cutoff while
the default (and so the published numbers) stays untouched.
"""

from __future__ import annotations

import btst_option_buying_backtest as backtest


def test_last_entry_flag_sets_engine_cutoff():
    """15:15 becomes minute 915 in the engine config; no flag keeps 929."""
    parser = backtest.build_parser()

    custom = backtest.build_config(parser.parse_args(["--last-entry", "15:15"]))
    default = backtest.build_config(parser.parse_args([]))

    assert custom.last_entry_minute == 915
    assert default.last_entry_minute == 929


def test_output_prefix_only_changes_for_a_non_default_cutoff():
    """The default run keeps its file names; a custom cutoff gets its own."""
    assert backtest.output_prefix("15:29").name == "nifty_btst_option_buying"
    assert backtest.output_prefix("15:15").name == "nifty_btst_option_buying_last1515"
