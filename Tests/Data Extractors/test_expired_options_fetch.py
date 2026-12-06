"""Tests for the expired-options download engine.

Nothing here touches the network: the DhanHQ client is a `SimpleNamespace` duck,
matching the style already used in `test_index_fetch_construction.py`.

The cases worth their weight are the ones encoding something the API taught us
the hard way -- expiryCode being 1-based, a `str` vs `dict` `remarks` meaning
completely different things, and the parallel-array response shape.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

# Tests/Data Extractors/<this file> -> the repository root is two levels up.
_REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = _REPO_ROOT / "Data Extractors" / "expired_options_fetch_dhan_common.py"
spec = importlib.util.spec_from_file_location("expired_options_fetch_dhan_common", MODULE_PATH)
engine = importlib.util.module_from_spec(spec)
sys.modules["expired_options_fetch_dhan_common"] = engine
spec.loader.exec_module(engine)


DEFAULTS = engine.ExpiredOptionsDefaults(
    display_name="NIFTY",
    security_id=13,
    default_output_dir="out",
)


def make_args(**overrides):
    """Parse a realistic argv, then apply overrides."""
    argv = ["--client-id", "CLIENT123", *overrides.pop("argv", [])]
    args = engine.parse_args(DEFAULTS, argv)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def epoch(text: str) -> int:
    """IST wall-clock string -> the epoch seconds the API would send."""
    return int(pd.Timestamp(text, tz="Asia/Kolkata").timestamp())


def payload_for(side: str, stamps: list[int], **fields):
    """Build a response block in the API's column-per-field shape."""
    block = {"timestamp": stamps}
    for name in engine.REQUIRED_DATA_FIELDS:
        block[name] = fields.get(name, [1.0] * len(stamps))
    other = "pe" if side == "ce" else "ce"
    return {side: block, other: None}


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


def test_strike_labels_are_symmetric_around_atm():
    assert engine.strike_labels(2) == ["ATM-2", "ATM-1", "ATM", "ATM+1", "ATM+2"]
    assert engine.strike_labels(0) == ["ATM"]
    assert len(engine.strike_labels(10)) == 21


def test_series_plan_pairs_every_label_with_every_option_type():
    plan = engine.series_plan(1, ["CALL", "PUT"])
    assert len(plan) == 6
    assert ("ATM", "CALL") in plan and ("ATM+1", "PUT") in plan


def test_chunk_ranges_tile_the_span_inclusively_without_gaps_or_overlap():
    windows = engine.chunk_ranges(date(2025, 1, 1), date(2025, 3, 31), 29)

    # Both ends inclusive: the API serves toDate, whatever the docs say.
    assert windows[0][0] == date(2025, 1, 1)
    assert windows[-1][1] == date(2025, 3, 31)
    for earlier, later in itertools.pairwise(windows):
        assert later[0] == earlier[1] + timedelta(days=1), "windows must abut, not overlap"
    # An inclusive 29-day window spans 29 days, a day under Dhan's 30-day cap.
    assert all((end - start).days + 1 <= 29 for start, end in windows)


def test_chunk_ranges_do_not_overlap_on_a_trading_day():
    """The bug this pins cost a live run.

    Half-open windows made chunk N end on the same date chunk N+1 began. Because
    toDate is inclusive, that boundary day came back in BOTH chunks, and the
    trailing bars tripped the out-of-window guard:

        ATM_CALL: 375 candle(s) outside the requested window
        2025-01-06 -> 2025-01-17, first 2025-01-17 09:15:00

    A five-day smoke run missed it only because its boundary fell on a Saturday.
    """
    windows = engine.chunk_ranges(date(2025, 1, 6), date(2025, 2, 28), 10)
    covered = [d for start, end in windows for d in pd.date_range(start, end).date]

    assert len(covered) == len(set(covered)), "no date may appear in two windows"
    assert covered == sorted(covered)
    assert covered[0] == date(2025, 1, 6) and covered[-1] == date(2025, 2, 28)


def test_default_window_respects_the_two_session_cap_measured_2026_12_06():
    """Dhan now refuses any call whose toDate is more than 1 day after fromDate.

    Measured live on 2026-12-06: 02-Nov -> 03-Nov returned 770 one-minute rows,
    02-Nov -> 04-Nov answered DH-905. The old 29-day default failed every call.
    """
    args = make_args()
    assert args.chunk_days == engine.DEFAULT_CHUNK_DAYS == 2
    assert all((end - start).days <= 1 for start, end in engine.chunk_ranges(
        date(2025, 1, 1), date(2025, 1, 31), args.chunk_days))
    problems = engine.validate_args(make_args(chunk_days=3))
    assert any("--chunk-days" in p for p in problems), problems


def test_chunk_ranges_handles_a_single_day():
    assert engine.chunk_ranges(date(2025, 1, 6), date(2025, 1, 6), 29) == [
        (date(2025, 1, 6), date(2025, 1, 6))
    ]


def test_chunk_ranges_rejects_a_reversed_or_degenerate_range():
    with pytest.raises(ValueError, match="is after end"):
        engine.chunk_ranges(date(2025, 2, 1), date(2025, 1, 1), 29)
    with pytest.raises(ValueError, match="chunk_days must be"):
        engine.chunk_ranges(date(2025, 1, 1), date(2025, 2, 1), 0)


def test_expiry_code_zero_is_rejected_because_the_api_reads_it_as_absent():
    # The live API answers expiryCode=0 with "DH-905 expiryCode is required",
    # so 1 is the near expiry here even though Dhan's annexure says otherwise.
    assert DEFAULTS.expiry_code == 1
    problems = engine.validate_args(make_args(expiry_code=0))
    assert any("expiry-code" in p for p in problems), problems


def test_validate_args_reports_every_problem_at_once():
    problems = engine.validate_args(
        make_args(chunk_days=99, strike_range=25, requests_per_second=0, option_types="CALL,BOTH")
    )
    joined = " ".join(problems)
    assert "--chunk-days" in joined
    assert "--strike-range" in joined
    assert "--requests-per-second" in joined
    assert "BOTH" in joined


def test_valid_args_produce_no_complaints():
    assert engine.validate_args(make_args()) == []


def test_describe_plan_counts_every_call_including_the_calendar_pass():
    args = make_args(strike_range=1, chunk_days=29, calendar_csv="")
    text = engine.describe_plan(args, date(2025, 1, 1), date(2025, 1, 10))

    # 3 labels x 2 types x 1 window, plus 2 calendar calls.
    assert "TOTAL API CALLS: 8" in text
    assert "series         : 6 files" in text


def test_series_csv_path_names_the_file_after_the_series():
    args = make_args()
    path = engine.series_csv_path(Path("out"), DEFAULTS, args, "ATM+3", "CALL")
    assert path.name == "nifty_1m_WEEK_ATM+3_CALL.csv"


# ---------------------------------------------------------------------------
# Envelope handling
# ---------------------------------------------------------------------------


def test_dict_remarks_is_a_real_refusal_and_is_not_retried():
    remarks = {"error_code": "DH-905", "error_type": "Input_Exception", "error_message": "bad field"}
    assert engine.classify_failure(remarks) == "fatal"


def test_str_remarks_is_indeterminate_and_is_retried():
    # The SDK stringifies transport errors into the same envelope shape as a
    # server refusal. A read is safe to repeat, so this one retries.
    assert engine.classify_failure("HTTPSConnectionPool: read timed out") == "retryable"


def test_a_rate_limit_refusal_is_retried_even_though_it_is_structured():
    remarks = {"error_code": "DH-908", "error_message": "Rate Limit exceeded"}
    assert engine.classify_failure(remarks) == "retryable"


def test_empty_window_is_recognised_from_either_remarks_shape():
    assert engine.is_empty_window({"error_message": "No Data available"})
    assert engine.is_empty_window("no records found")
    assert not engine.is_empty_window({"error_message": "Invalid_Authentication"})


def test_extract_payload_unwraps_the_doubled_data_key():
    inner = {"ce": {"timestamp": [1]}, "pe": None}
    assert engine.extract_payload({"data": inner}) is inner
    # A flat body (should Dhan ever stop double-wrapping) still works.
    assert engine.extract_payload(inner) is inner
    assert engine.extract_payload({"unrelated": 1}) is None
    assert engine.extract_payload("") is None


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------


def test_fetch_retries_a_transport_failure_then_succeeds():
    stamps = [epoch("2025-01-06 09:15")]
    calls = []
    responses = [
        {"status": "failure", "remarks": "read timed out", "data": ""},
        {"status": "success", "remarks": "", "data": {"data": payload_for("ce", stamps)}},
    ]

    def fake(**kwargs):
        calls.append(kwargs)
        return responses[len(calls) - 1]

    slept = []
    payload = engine.fetch_rolling_chunk(
        SimpleNamespace(expired_options_data=fake),
        args=make_args(max_retries=3),
        strike_label="ATM",
        option_type="CALL",
        interval=1,
        from_date=date(2025, 1, 6),
        to_date=date(2025, 1, 7),
        sleeper=slept.append,
    )

    assert len(calls) == 2
    assert slept == [1.0]
    assert payload is not None and "ce" in payload
    assert calls[0]["expiry_code"] == 1
    assert calls[0]["strike"] == "ATM"
    assert set(calls[0]["required_data"]) == set(engine.REQUIRED_DATA_FIELDS)


def test_fetch_does_not_retry_a_structured_refusal():
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return {"status": "failure", "remarks": {"error_code": "DH-905"}, "data": ""}

    with pytest.raises(RuntimeError, match="API refused"):
        engine.fetch_rolling_chunk(
            SimpleNamespace(expired_options_data=fake),
            args=make_args(max_retries=3),
            strike_label="ATM",
            option_type="CALL",
            interval=1,
            from_date=date(2025, 1, 6),
            to_date=date(2025, 1, 7),
            sleeper=lambda _s: None,
        )

    assert len(calls) == 1, "a refusal must not be repeated"


def test_fetch_returns_none_for_a_window_that_simply_has_no_data():
    fake = SimpleNamespace(
        expired_options_data=lambda **_k: {"status": "failure", "remarks": {"error_message": "No Data"}, "data": ""}
    )
    assert (
        engine.fetch_rolling_chunk(
            fake,
            args=make_args(),
            strike_label="ATM-10",
            option_type="PUT",
            interval=1,
            from_date=date(2025, 1, 6),
            to_date=date(2025, 1, 7),
            sleeper=lambda _s: None,
        )
        is None
    )


def test_fetch_gives_up_after_the_retry_budget():
    fake = SimpleNamespace(expired_options_data=lambda **_k: {"status": "failure", "remarks": "timeout", "data": ""})
    with pytest.raises(RuntimeError, match="API failed 3x"):
        engine.fetch_rolling_chunk(
            fake,
            args=make_args(max_retries=2),
            strike_label="ATM",
            option_type="CALL",
            interval=1,
            from_date=date(2025, 1, 6),
            to_date=date(2025, 1, 7),
            sleeper=lambda _s: None,
        )


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def test_normalize_builds_ist_rows_from_the_parallel_arrays():
    stamps = [epoch("2025-01-06 09:15"), epoch("2025-01-06 09:16")]
    payload = payload_for(
        "ce", stamps, close=[142.5, 143.8], strike=[21500.0, 21500.0], spot=[21503.2, 21510.0], oi=[1250, 1300]
    )

    frame = engine.normalize_rolling_payload(payload, "CALL", "ATM+3")

    assert list(frame.columns) == list(engine.OUTPUT_COLUMNS)
    assert len(frame) == 2
    assert str(frame["timestamp"].iloc[0]) == "2025-01-06 09:15:00"
    assert frame["strike_price"].iloc[0] == 21500.0
    assert frame["spot"].iloc[1] == 21510.0
    assert frame["strike_label"].iloc[0] == "ATM+3"
    assert frame["option_type"].iloc[0] == "CALL"


def test_normalize_reads_the_pe_block_for_a_put():
    stamps = [epoch("2025-01-06 09:15")]
    payload = payload_for("pe", stamps, close=[88.0])

    assert engine.normalize_rolling_payload(payload, "PUT", "ATM").iloc[0]["close"] == 88.0
    # The CE side is null in that same payload, so a CALL request finds nothing.
    assert engine.normalize_rolling_payload(payload, "CALL", "ATM").empty


def test_normalize_refuses_to_zip_misaligned_arrays():
    # A short field would silently pair prices with the wrong timestamps.
    payload = {"ce": {"timestamp": [1, 2, 3], "close": [10.0, 11.0]}, "pe": None}
    with pytest.raises(engine.MarketDataValidationError, match="has 2 values for 3 timestamps"):
        engine.normalize_rolling_payload(payload, "CALL", "ATM")


def test_normalize_tolerates_a_field_the_server_left_empty():
    stamps = [epoch("2025-01-06 09:15")]
    block = {"timestamp": stamps, "close": [10.0], "open": [10.0], "high": [10.0], "low": [10.0], "iv": []}
    frame = engine.normalize_rolling_payload({"ce": block, "pe": None}, "CALL", "ATM")

    assert len(frame) == 1
    assert pd.isna(frame["iv"].iloc[0])


def test_normalize_handles_empty_and_missing_payloads():
    assert engine.normalize_rolling_payload(None, "CALL", "ATM").empty
    assert engine.normalize_rolling_payload({"ce": None, "pe": None}, "CALL", "ATM").empty
    assert engine.normalize_rolling_payload({"ce": {"timestamp": []}, "pe": None}, "CALL", "ATM").empty


def test_normalize_rejects_a_chunk_mixing_epoch_units():
    stamps = [epoch("2025-01-06 09:15"), epoch("2025-01-06 09:16") * 1000]
    with pytest.raises(engine.MarketDataValidationError, match="mixes epoch units"):
        engine.normalize_rolling_payload(payload_for("ce", stamps), "CALL", "ATM")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def frame_from(rows):
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def test_validation_accepts_a_zero_priced_deep_otm_candle():
    # market_data_health.validate_ohlc_frame would reject this outright, which
    # is why this module has its own validator.
    frame = frame_from(
        [{"timestamp": "2025-01-06 09:15", "open": 0.0, "high": 0.05, "low": 0.0, "close": 0.05,
          "volume": 0, "oi": 0}]
    )
    engine.validate_options_frame(frame, date(2025, 1, 6), date(2025, 1, 7), "ATM-10_PUT")


def test_validation_rejects_a_candle_outside_the_requested_window():
    frame = frame_from(
        [{"timestamp": "2025-01-09 09:15", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
          "volume": 1, "oi": 1}]
    )
    with pytest.raises(engine.MarketDataValidationError, match="outside the requested window"):
        engine.validate_options_frame(frame, date(2025, 1, 6), date(2025, 1, 7), "ATM_CALL")


def test_validation_rejects_duplicate_and_unsorted_timestamps():
    one_bar = {
        "timestamp": "2025-01-06 09:15", "open": 1.0, "high": 1.0, "low": 1.0,
        "close": 1.0, "volume": 1, "oi": 1,
    }
    dupe = frame_from([one_bar, dict(one_bar)])
    with pytest.raises(engine.MarketDataValidationError, match="duplicate timestamps"):
        engine.validate_options_frame(dupe, date(2025, 1, 6), date(2025, 1, 7), "ATM_CALL")

    backwards = frame_from(
        [
            {"timestamp": "2025-01-06 09:16", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1, "oi": 1},
            {"timestamp": "2025-01-06 09:15", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1, "oi": 1},
        ]
    )
    with pytest.raises(engine.MarketDataValidationError, match="not ascending"):
        engine.validate_options_frame(backwards, date(2025, 1, 6), date(2025, 1, 7), "ATM_CALL")


def test_validation_rejects_impossible_candle_geometry_and_negatives():
    inverted = frame_from(
        [{"timestamp": "2025-01-06 09:15", "open": 5.0, "high": 1.0, "low": 9.0, "close": 5.0,
          "volume": 1, "oi": 1}]
    )
    with pytest.raises(engine.MarketDataValidationError, match="high < low"):
        engine.validate_options_frame(inverted, date(2025, 1, 6), date(2025, 1, 7), "ATM_CALL")

    negative = frame_from(
        [{"timestamp": "2025-01-06 09:15", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
          "volume": -5, "oi": 1}]
    )
    with pytest.raises(engine.MarketDataValidationError, match="negative volume"):
        engine.validate_options_frame(negative, date(2025, 1, 6), date(2025, 1, 7), "ATM_CALL")


def test_validation_says_nothing_about_an_empty_chunk():
    engine.validate_options_frame(pd.DataFrame(), date(2025, 1, 6), date(2025, 1, 7), "ATM_CALL")


# ---------------------------------------------------------------------------
# Expiry labelling
# ---------------------------------------------------------------------------


def test_labelling_attaches_expiry_and_drops_what_it_cannot_label():
    frame = frame_from(
        [
            {"timestamp": "2025-01-06 09:15", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
             "volume": 1, "oi": 1},
            {"timestamp": "2025-01-20 09:15", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
             "volume": 1, "oi": 1},
        ]
    )
    frame["expiry_date"] = pd.NA
    frame["days_to_expiry"] = pd.NA

    labelled = engine.label_with_expiry(frame, {date(2025, 1, 6): date(2025, 1, 9)})

    # The 20-Jan bar has no mapping, and an unlabelled bar is worse than none.
    assert len(labelled) == 1
    assert labelled["expiry_date"].iloc[0] == "2025-01-09"
    assert labelled["days_to_expiry"].iloc[0] == 3


def test_labelling_leaves_an_empty_frame_alone():
    assert engine.label_with_expiry(pd.DataFrame(), {}).empty


# ---------------------------------------------------------------------------
# Resumable writing
# ---------------------------------------------------------------------------


def written_frame(stamps: list[str]) -> pd.DataFrame:
    """A frame shaped exactly like one the engine would write.

    Built column-first so that an EMPTY stamps list still carries the full
    column set. An empty frame with no columns at all is not something the
    engine ever hands to `append_chunk`, so testing against one proves nothing.
    """
    frame = pd.DataFrame({name: [1.0] * len(stamps) for name in engine.OUTPUT_COLUMNS})
    frame["timestamp"] = pd.to_datetime(pd.Series(stamps, dtype="object"))
    return frame[list(engine.OUTPUT_COLUMNS)]


def test_append_writes_one_header_and_then_only_new_rows(tmp_path):
    target = tmp_path / "series.csv"

    rows, size, newest = engine.append_chunk(
        target, written_frame(["2025-01-06 09:15", "2025-01-06 09:16"]), last_timestamp=None
    )
    assert rows == 2 and size > 0 and newest == "2025-01-06 09:16:00"

    rows, _size, newest = engine.append_chunk(
        target, written_frame(["2025-01-06 09:16", "2025-01-06 09:17"]), last_timestamp=newest
    )
    # The overlapping boundary bar is dropped, not duplicated.
    assert rows == 1 and newest == "2025-01-06 09:17:00"

    text = target.read_text(encoding="utf-8")
    assert text.count("timestamp,open") == 1
    assert text.count("2025-01-06 09:16:00") == 1


def test_append_of_an_empty_chunk_is_a_no_op(tmp_path):
    target = tmp_path / "series.csv"
    rows, size, newest = engine.append_chunk(target, written_frame([]), last_timestamp="2025-01-06 09:15:00")

    assert (rows, size, newest) == (0, 0, "2025-01-06 09:15:00")
    assert not target.exists()


def test_truncate_discards_a_half_written_chunk(tmp_path):
    target = tmp_path / "series.csv"
    # Bytes, not text. On Windows a text-mode write turns each \n into \r\n, so
    # a byte offset computed from the text would not match the file on disk --
    # and byte offsets agreeing with the file is the entire point of truncation.
    target.write_bytes(b"header\ngood\nPARTIAL")
    good_length = len(b"header\ngood\n")

    engine.truncate_to(target, good_length)

    assert target.read_bytes() == b"header\ngood\n"


def test_truncate_leaves_a_shorter_or_missing_file_alone(tmp_path):
    target = tmp_path / "series.csv"
    target.write_text("short", encoding="utf-8")
    engine.truncate_to(target, 9999)
    assert target.read_text(encoding="utf-8") == "short"

    engine.truncate_to(tmp_path / "absent.csv", 10)  # must not raise


def test_manifest_round_trips_and_treats_damage_as_start_over(tmp_path):
    path = tmp_path / "_manifest.json"
    assert engine.load_manifest(path) == {}

    engine.save_manifest(path, {"ATM_CALL": {"rows": 5, "bytes": 120}})
    assert engine.load_manifest(path)["ATM_CALL"]["rows"] == 5
    assert json.loads(path.read_text(encoding="utf-8"))["ATM_CALL"]["bytes"] == 120

    path.write_text("{ this is not json", encoding="utf-8")
    assert engine.load_manifest(path) == {}


def test_manifest_save_recovers_from_a_transient_windows_replace_denial(tmp_path, monkeypatch):
    path = tmp_path / "_manifest.json"
    engine.save_manifest(path, {"ATM_CALL": {"rows": 5}})
    replace = engine.os.replace

    class WindowsReplaceDenied(PermissionError):
        winerror = 5

    def deny_first_replace(source, destination):
        monkeypatch.setattr(engine.os, "replace", replace)
        assert engine.load_manifest(path) == {"ATM_CALL": {"rows": 5}}
        raise WindowsReplaceDenied("checkpoint temporarily locked")

    monkeypatch.setattr(engine.os, "replace", deny_first_replace)
    engine.save_manifest(path, {"ATM_CALL": {"rows": 10}})

    assert engine.load_manifest(path) == {"ATM_CALL": {"rows": 10}}


# ---------------------------------------------------------------------------
# Calendar plumbing and verification
# ---------------------------------------------------------------------------


def test_trading_days_are_read_out_of_the_downloaded_frames():
    frame = written_frame(["2025-01-06 09:15", "2025-01-06 15:29", "2025-01-07 09:15"])
    assert engine.trading_days_from_frames([frame]) == [date(2025, 1, 6), date(2025, 1, 7)]
    assert engine.trading_days_from_frames([pd.DataFrame()]) == []


def test_calendar_csv_round_trips(tmp_path):
    days = [date(2025, 1, 6), date(2025, 1, 7), date(2025, 1, 9)]
    expiry_map = dict.fromkeys(days, date(2025, 1, 9))
    path = tmp_path / engine.CALENDAR_FILENAME

    frame = engine.write_calendar_csv(path, days, expiry_map)
    assert list(frame.columns) == list(engine.CALENDAR_COLUMNS)
    assert frame["days_to_expiry"].tolist() == [3, 2, 0]
    assert frame["trading_days_to_expiry"].tolist() == [2, 1, 0]

    assert engine.read_calendar_csv(path) == expiry_map


def test_reading_a_calendar_missing_its_columns_says_which(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("trade_date\n2025-01-06\n", encoding="utf-8")
    with pytest.raises(ValueError, match="weekly_expiry_date"):
        engine.read_calendar_csv(path)


def two_session_frames(prior_close: float, expiry_close: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One leg's last bar on the day before expiry, then on expiry day."""
    frame = written_frame(["2025-01-08 15:29", "2025-01-09 15:29"])
    frame.loc[0, "close"] = prior_close
    frame.loc[1, "close"] = expiry_close
    return frame, frame.copy()


def test_verification_passes_when_the_straddle_collapses_on_expiry_day():
    # 14 against 120 the session before -- a 0.12 ratio, the measured median.
    calls, puts = two_session_frames(prior_close=60.0, expiry_close=7.0)

    assert engine.verify_expiries(calls, puts, [date(2025, 1, 9)]) == []


def test_verification_flags_a_day_that_still_carries_time_value():
    # A calendar off by a day looks exactly like this: the straddle barely moved.
    calls, puts = two_session_frames(prior_close=60.0, expiry_close=58.0)

    complaints = engine.verify_expiries(calls, puts, [date(2025, 1, 9)])

    assert len(complaints) == 1
    assert "may not be an expiry day" in complaints[0]


def test_verification_reports_a_derived_expiry_with_no_data_at_all():
    calls = puts = written_frame(["2025-01-09 15:29"])
    complaints = engine.verify_expiries(calls, puts, [date(2025, 1, 16)])
    assert "has no ATM close" in complaints[0]

    assert engine.verify_expiries(pd.DataFrame(), pd.DataFrame(), [date(2025, 1, 9)]) == [
        "no ATM data available to verify expiries against"
    ]


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------


def test_token_is_environment_only_and_never_a_command_line_flag(monkeypatch):
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", "env-only-token")
    monkeypatch.delenv("DHAN_TOKEN_ID", raising=False)

    assert engine.parse_args(DEFAULTS, ["--client-id", "C1"]).access_token == "env-only-token"

    with pytest.raises(SystemExit):
        engine.parse_args(DEFAULTS, ["--access-token", "cli-token"])


def test_build_client_refuses_to_start_without_credentials(monkeypatch):
    monkeypatch.delenv("DHAN_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("DHAN_TOKEN_ID", raising=False)
    args = engine.parse_args(DEFAULTS, ["--client-id", "C1"])

    with pytest.raises(ValueError, match="Missing credentials"):
        engine.build_client(args)


# ---------------------------------------------------------------------------
# Downloading one series, and resuming it
# ---------------------------------------------------------------------------


def one_day_client(close_by_day: dict[str, float]):
    """A fake client that serves one bar at 09:15 for each day it is asked about."""

    def fake(**kwargs):
        start = date.fromisoformat(kwargs["from_date"])
        end = date.fromisoformat(kwargs["to_date"])
        stamps, closes = [], []
        for day, close in close_by_day.items():
            when = date.fromisoformat(day)
            if start <= when < end:
                stamps.append(epoch(f"{day} 09:15"))
                closes.append(close)
        if not stamps:
            return {"status": "failure", "remarks": {"error_message": "No Data"}, "data": ""}
        # Flat candles (o == h == l == c). Anything else here would trip the
        # engine's own geometry check, which is the correct behaviour but not
        # what these tests are about.
        block = payload_for("ce", stamps, close=closes, open=closes, high=closes, low=closes)
        return {"status": "success", "remarks": "", "data": {"data": block}}

    return SimpleNamespace(expired_options_data=fake)


EXPIRY_MAP = {
    date(2025, 1, 6): date(2025, 1, 9),
    date(2025, 1, 7): date(2025, 1, 9),
    date(2025, 1, 8): date(2025, 1, 9),
    date(2025, 1, 9): date(2025, 1, 9),
}


def test_download_series_writes_rows_and_records_its_progress(tmp_path):
    client = one_day_client({"2025-01-06": 100.0, "2025-01-08": 120.0})
    manifest: dict = {}
    manifest_path = tmp_path / engine.MANIFEST_FILENAME
    windows = [(date(2025, 1, 6), date(2025, 1, 8)), (date(2025, 1, 8), date(2025, 1, 10))]

    rows = engine.download_series(
        client, make_args(), DEFAULTS, tmp_path, "ATM", "CALL",
        windows, EXPIRY_MAP, manifest, manifest_path, None,
    )

    assert rows == 2
    written = pd.read_csv(tmp_path / "nifty_1m_WEEK_ATM_CALL.csv")
    assert written["close"].tolist() == [100.0, 120.0]
    assert written["expiry_date"].tolist() == ["2025-01-09", "2025-01-09"]
    assert written["days_to_expiry"].tolist() == [3, 1]

    # The manifest must survive on disk, not just in memory: it is what a
    # restarted run reads.
    assert engine.load_manifest(manifest_path)["ATM_CALL"]["rows"] == 2


def test_download_series_resumes_without_refetching_finished_windows(tmp_path):
    windows = [(date(2025, 1, 6), date(2025, 1, 8)), (date(2025, 1, 8), date(2025, 1, 10))]
    calls: list = []

    def counting_client(**kwargs):
        calls.append(kwargs["from_date"])
        return one_day_client({"2025-01-08": 120.0}).expired_options_data(**kwargs)

    # First window already done, per the manifest.
    csv_path = tmp_path / "nifty_1m_WEEK_ATM_CALL.csv"
    header = ",".join(engine.OUTPUT_COLUMNS) + "\n"
    first_row = "2025-01-06 09:15:00,1,1,1,100.0,1,1,1,21500,21500,ATM,CALL,2025-01-09,3\n"
    csv_path.write_bytes((header + first_row).encode("utf-8"))
    manifest = {
        "ATM_CALL": {
            "last_to_date": "2025-01-08",
            "last_timestamp": "2025-01-06 09:15:00",
            "bytes": csv_path.stat().st_size,
            "rows": 1,
        }
    }

    rows = engine.download_series(
        SimpleNamespace(expired_options_data=counting_client),
        make_args(), DEFAULTS, tmp_path, "ATM", "CALL",
        windows, EXPIRY_MAP, manifest, tmp_path / engine.MANIFEST_FILENAME, None,
    )

    assert calls == ["2025-01-08"], "the finished window must not be requested again"
    assert rows == 2, "the resumed count continues from the manifest, not from zero"
    written = pd.read_csv(csv_path)
    assert written["close"].tolist() == [100.0, 120.0]


def test_download_series_discards_a_chunk_left_half_written_by_a_crash(tmp_path):
    csv_path = tmp_path / "nifty_1m_WEEK_ATM_CALL.csv"
    header = ",".join(engine.OUTPUT_COLUMNS) + "\n"
    first_row = "2025-01-06 09:15:00,1,1,1,100.0,1,1,1,21500,21500,ATM,CALL,2025-01-09,3\n"
    good_bytes = len((header + first_row).encode("utf-8"))
    # Simulate the crash: bytes on disk that the manifest never acknowledged.
    csv_path.write_bytes((header + first_row + "2025-01-07 09:15:00,1,1,1,GARB").encode("utf-8"))

    manifest = {
        "ATM_CALL": {
            "last_to_date": "2025-01-08",
            "last_timestamp": "2025-01-06 09:15:00",
            "bytes": good_bytes,
            "rows": 1,
        }
    }

    engine.download_series(
        one_day_client({"2025-01-08": 120.0}),
        make_args(), DEFAULTS, tmp_path, "ATM", "CALL",
        [(date(2025, 1, 8), date(2025, 1, 10))], EXPIRY_MAP, manifest,
        tmp_path / engine.MANIFEST_FILENAME, None,
    )

    written = pd.read_csv(csv_path)
    assert written["close"].tolist() == [100.0, 120.0], "the torn row must be gone"


def test_no_resume_starts_the_series_from_scratch(tmp_path):
    csv_path = tmp_path / "nifty_1m_WEEK_ATM_CALL.csv"
    csv_path.write_bytes(b"stale contents that must not survive\n")
    manifest = {"ATM_CALL": {"last_to_date": "2025-01-08", "last_timestamp": None, "bytes": 5, "rows": 99}}

    rows = engine.download_series(
        one_day_client({"2025-01-06": 100.0}),
        make_args(no_resume=True), DEFAULTS, tmp_path, "ATM", "CALL",
        [(date(2025, 1, 6), date(2025, 1, 8))], EXPIRY_MAP, manifest,
        tmp_path / engine.MANIFEST_FILENAME, None,
    )

    assert rows == 1
    assert "stale contents" not in csv_path.read_text(encoding="utf-8")


def test_dry_run_prints_the_plan_and_makes_no_calls(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", "token")
    monkeypatch.setattr(
        engine, "build_client", lambda _a: pytest.fail("--dry-run must not build a client")
    )

    engine.run_expired_options_fetcher(
        DEFAULTS,
        [
            "--client-id", "C1",
            "--start-date", "2025-01-06", "--end-date", "2025-01-10",
            "--strike-range", "1", "--output-dir", str(tmp_path), "--dry-run",
        ],
    )

    printed = capsys.readouterr().out
    # 5 days in 2-day windows = 3 windows: 6 series x 3, plus 2 calendar calls x 3.
    assert "TOTAL API CALLS: 24" in printed
    assert not list(tmp_path.iterdir()), "--dry-run must not write anything"


def test_bad_arguments_stop_the_run_before_any_network_call(tmp_path, monkeypatch):
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", "token")
    monkeypatch.setattr(engine, "build_client", lambda _a: pytest.fail("must not reach the client"))

    with pytest.raises(ValueError, match="Invalid arguments"):
        engine.run_expired_options_fetcher(
            DEFAULTS,
            ["--client-id", "C1", "--strike-range", "99", "--output-dir", str(tmp_path)],
        )


# ---------------------------------------------------------------------------
# The unlabelled tail
# ---------------------------------------------------------------------------


def test_sessions_after_the_last_expiry_are_reported_not_silently_dropped():
    # The live smoke run ended on Friday 10-Jan-2025, one day past the Thursday
    # expiry. All 375 of that Friday's bars were correctly discarded -- and said
    # nothing about it, which is silent data loss. A 5-year backfill ending
    # today loses the whole current part-week the same way.
    trading_days = [date(2025, 1, 6), date(2025, 1, 7), date(2025, 1, 8), date(2025, 1, 9), date(2025, 1, 10)]
    expiry_map = dict.fromkeys(trading_days[:4], date(2025, 1, 9))

    message = engine.warn_about_unlabelled_tail(trading_days, expiry_map, date(2025, 1, 10))

    assert message is not None
    assert "1 session(s)" in message
    assert "2025-01-10" in message
    assert "--end-date" in message, "the message must say how to keep those bars"


def test_a_range_ending_on_an_expiry_reports_nothing():
    trading_days = [date(2025, 1, 6), date(2025, 1, 7), date(2025, 1, 8), date(2025, 1, 9)]
    expiry_map = dict.fromkeys(trading_days, date(2025, 1, 9))

    assert engine.warn_about_unlabelled_tail(trading_days, expiry_map, date(2025, 1, 9)) is None


def test_atm_is_repicked_every_bar_so_one_file_holds_many_contracts():
    """Measured against the live API, and the reason strike_price is mandatory.

    On 06-Jan-2025 the ATM call series switched strike 69 times inside the one
    session. This pins the shape that makes that survivable: the actual strike
    travels on every row, so a re-key can recover real contracts.
    """
    stamps = [epoch("2025-01-06 09:15"), epoch("2025-01-06 09:16"), epoch("2025-01-06 09:17")]
    payload = payload_for(
        "ce", stamps,
        close=[139.05, 158.0, 134.15],
        open=[139.05, 158.0, 134.15],
        high=[139.05, 158.0, 134.15],
        low=[139.05, 158.0, 134.15],
        strike=[24050.0, 24000.0, 24050.0],
        spot=[24039.65, 24019.0, 24034.05],
    )

    frame = engine.normalize_rolling_payload(payload, "CALL", "ATM")

    assert frame["strike_price"].tolist() == [24050.0, 24000.0, 24050.0]
    assert frame["strike_price"].nunique() == 2, "one label, two contracts, three minutes"
    # And each is genuinely the nearest 50 to spot.
    for strike, spot in zip(frame["strike_price"], frame["spot"], strict=True):
        assert abs(strike - spot) <= 25.0


# ---------------------------------------------------------------------------
# Corrupt counters
# ---------------------------------------------------------------------------


def test_a_negative_volume_is_blanked_not_fatal():
    """One corrupt bar must not destroy a 50-minute backfill.

    The real one, from the 5-year run: 2025-08-14 15:02 on the ATM-1 put,
    volume = -4253276221, between neighbours in the tens of millions. It killed
    the job after 20 of 42 series.
    """
    stamps = [epoch("2025-08-14 15:01"), epoch("2025-08-14 15:02"), epoch("2025-08-14 15:03")]
    payload = payload_for(
        "pe", stamps,
        open=[1.15, 1.15, 1.15], high=[1.15, 1.15, 1.15],
        low=[1.15, 1.15, 1.15], close=[1.15, 1.15, 1.15],
        volume=[41_000_000, -4_253_276_221, 41_800_000],
        oi=[44_733_975, 44_733_975, 44_733_975],
    )

    frame = engine.normalize_rolling_payload(payload, "PUT", "ATM-1")

    assert len(frame) == 3, "the bar itself is kept -- only the bad value goes"
    assert pd.isna(frame["volume"].iloc[1])
    assert frame["volume"].iloc[0] == 41_000_000
    assert frame["volume"].iloc[2] == 41_800_000
    # Everything else on that bar survives untouched.
    assert frame["close"].iloc[1] == 1.15
    assert frame["oi"].iloc[1] == 44_733_975

    # And it now passes the validator that used to abort the run.
    engine.validate_options_frame(frame, date(2025, 8, 14), date(2025, 8, 14), "ATM-1_PUT")


def test_a_negative_volume_is_not_repaired_by_guesswork():
    """-4253276221 + 2**32 == 41691075, which looks plausible. Resist it.

    The value does not fit a clean int32 wrap, so the mechanism is inferred, and
    a guessed bit-pattern is not a good enough reason to invent broker data.
    Unknown is recorded as unknown.
    """
    stamps = [epoch("2025-08-14 15:02")]
    payload = payload_for(
        "pe", stamps,
        open=[1.15], high=[1.15], low=[1.15], close=[1.15],
        volume=[-4_253_276_221], oi=[44_733_975],
    )

    frame = engine.normalize_rolling_payload(payload, "PUT", "ATM-1")

    assert pd.isna(frame["volume"].iloc[0])
    assert frame["volume"].iloc[0] != 41_691_075


def test_a_negative_open_interest_is_blanked_too():
    stamps = [epoch("2025-08-14 15:02")]
    payload = payload_for(
        "pe", stamps, open=[1.15], high=[1.15], low=[1.15], close=[1.15],
        volume=[100], oi=[-7],
    )

    frame = engine.normalize_rolling_payload(payload, "PUT", "ATM-1")
    assert pd.isna(frame["oi"].iloc[0])


def test_a_negative_price_still_aborts_the_chunk():
    """Prices are what a backtest computes P&L from -- they are not blankable."""
    frame = frame_from(
        [{"timestamp": "2025-08-14 15:02", "open": 1.15, "high": 1.15, "low": -1.15,
          "close": 1.15, "volume": 100, "oi": 100}]
    )
    with pytest.raises(engine.MarketDataValidationError):
        engine.validate_options_frame(frame, date(2025, 8, 14), date(2025, 8, 14), "ATM-1_PUT")


# ---------------------------------------------------------------------------
# Short-session detection and the recalibrated verification
# ---------------------------------------------------------------------------


def session_frame(day: str, bars: int, close: float = 100.0) -> pd.DataFrame:
    stamps = pd.date_range(f"{day} 09:15", periods=bars, freq="1min")
    frame = pd.DataFrame({name: [close] * bars for name in engine.OUTPUT_COLUMNS})
    frame["timestamp"] = stamps
    return frame[list(engine.OUTPUT_COLUMNS)]


def test_short_sessions_are_separated_from_normal_ones():
    """Measured split over five years: normal 375-376 bars, special 60-107."""
    frames = [
        pd.concat(
            [
                session_frame("2025-10-16", 375),
                session_frame("2025-10-17", 375),
                session_frame("2025-10-20", 375),
                session_frame("2025-10-21", 105),  # Diwali Muhurat
            ],
            ignore_index=True,
        )
    ]

    full = engine.full_session_days(frames)

    assert date(2025, 10, 21) not in full
    assert len(full) == 3
    # ... but it is still a trading day.
    assert date(2025, 10, 21) in engine.trading_days_from_frames(frames)


def test_full_session_detection_copes_with_no_data():
    assert engine.full_session_days([]) == []
    assert engine.full_session_days([pd.DataFrame()]) == []


def test_verification_uses_the_collapse_ratio_not_an_absolute_level():
    """An absolute ceiling flagged 38 of 261 real expiries and hid the 2 bad ones.

    Because ATM is the nearest 50-point strike, an expiring straddle still holds
    up to 25 points of intrinsic, so 40-50 is entirely normal. What identifies an
    expiry is the COLLAPSE against the previous session.
    """
    calls = pd.concat([session_frame("2025-01-08", 1, close=60.0),
                       session_frame("2025-01-09", 1, close=25.0)], ignore_index=True)
    puts = pd.concat([session_frame("2025-01-08", 1, close=60.0),
                      session_frame("2025-01-09", 1, close=20.0)], ignore_index=True)

    # 45 on expiry day would have tripped the old 40-point ceiling; against 120
    # the day before it is a 0.38 collapse, which is exactly what an expiry does.
    assert engine.verify_expiries(calls, puts, [date(2025, 1, 9)]) == []


def test_verification_flags_a_day_whose_straddle_barely_moved():
    calls = pd.concat([session_frame("2025-01-08", 1, close=60.0),
                       session_frame("2025-01-09", 1, close=55.0)], ignore_index=True)
    puts = pd.concat([session_frame("2025-01-08", 1, close=60.0),
                      session_frame("2025-01-09", 1, close=55.0)], ignore_index=True)

    complaints = engine.verify_expiries(calls, puts, [date(2025, 1, 9)])

    assert len(complaints) == 1
    assert "may not be an expiry day" in complaints[0]
    assert "ratio 0.92" in complaints[0]


def test_verification_skips_an_expiry_with_nothing_before_it():
    calls = session_frame("2025-01-09", 1, close=55.0)
    puts = session_frame("2025-01-09", 1, close=55.0)

    # No prior session in the data to compare against, so no verdict is possible.
    assert engine.verify_expiries(calls, puts, [date(2025, 1, 9)]) == []


# ---------------------------------------------------------------------------
# Resume safety: a manifest only resumes the run it came from
# ---------------------------------------------------------------------------


def test_a_manifest_from_a_narrower_later_run_is_discarded():
    """The documented smoke test, then the backfill, used to lose four years.

    A January-2025 smoke run leaves last_to_date=2025-01-10. The five-year
    backfill then skips every window ending on or before that, and the writer
    only appends after last_timestamp -- so 2021-2024 is never fetched and the
    command reports success over a dataset missing most of its history.
    """
    smoke = engine.run_signature(make_args(), date(2025, 1, 6), date(2025, 1, 10))
    manifest = {engine.RUN_SIGNATURE_KEY: smoke, "ATM_CALL": {"last_to_date": "2025-01-10", "rows": 1500}}

    backfill = engine.run_signature(make_args(), date(2021, 9, 6), date(2026, 9, 1))
    kept, reason = engine.resumable_manifest(manifest, backfill)

    assert kept == {}, "stored progress must not be reused across a different range"
    assert reason is not None and "start" in reason


def test_a_manifest_resumes_when_the_run_only_extends_forward():
    signature = engine.run_signature(make_args(), date(2021, 9, 6), date(2026, 1, 1))
    manifest = {engine.RUN_SIGNATURE_KEY: signature, "ATM_CALL": {"rows": 10}}

    # Same start, later end -- the normal "carry on where I stopped" case.
    later = engine.run_signature(make_args(), date(2021, 9, 6), date(2026, 9, 1))
    kept, reason = engine.resumable_manifest(manifest, later)

    assert reason is None
    assert kept["ATM_CALL"]["rows"] == 10


def test_a_manifest_is_discarded_when_the_contract_identity_changes():
    base = engine.run_signature(make_args(), date(2021, 9, 6), date(2026, 9, 1))
    manifest = {engine.RUN_SIGNATURE_KEY: base, "ATM_CALL": {"rows": 10}}

    # Same dates, different contracts: those rows mean something else entirely.
    other = engine.run_signature(make_args(expiry_code=2), date(2021, 9, 6), date(2026, 9, 1))
    kept, reason = engine.resumable_manifest(manifest, other)

    assert kept == {}
    assert reason is not None and "expiry_code" in reason


def test_a_manifest_without_a_signature_is_discarded():
    kept, reason = engine.resumable_manifest(
        {"ATM_CALL": {"rows": 10}}, engine.run_signature(make_args(), date(2021, 9, 6), date(2026, 9, 1))
    )
    assert kept == {}
    assert reason is not None and "predates" in reason


def test_an_empty_manifest_is_not_reported_as_discarded():
    kept, reason = engine.resumable_manifest({}, engine.run_signature(make_args(), date(2025, 1, 6), date(2025, 1, 10)))
    assert (kept, reason) == ({}, None)


def test_strike_range_and_option_types_do_not_invalidate_progress():
    """Widening the strike band only ADDS series; each new one starts fresh."""
    narrow = engine.run_signature(make_args(strike_range=1), date(2021, 9, 6), date(2026, 9, 1))
    wide = engine.run_signature(
        make_args(strike_range=10, option_types="CALL"), date(2021, 9, 6), date(2026, 9, 1)
    )
    assert narrow == wide


def test_a_new_chunk_size_still_resumes_a_manifest_written_under_the_old_one():
    """Dhan's Dec-2026 two-day cap moved the default from 30 days to 2.

    A manifest written by a 30-day run must stay resumable under the new
    default: discarding it would delete and re-download every CSV (~40k calls
    for five years). The window size only moves request boundaries; skipping by
    `last_to_date` plus de-duplication by `last_timestamp` keep the rows exact.
    """
    old = engine.run_signature(make_args(chunk_days=30), date(2021, 9, 6), date(2026, 9, 1))
    old["chunk_days"] = 30  # what a pre-fix manifest carries on disk
    manifest = {engine.RUN_SIGNATURE_KEY: old, "ATM_CALL": {"last_to_date": "2026-09-01", "rows": 10}}

    new = engine.run_signature(make_args(chunk_days=2), date(2021, 9, 6), date(2026, 12, 1))
    kept, reason = engine.resumable_manifest(manifest, new)

    assert reason is None
    assert kept["ATM_CALL"]["rows"] == 10
    assert "chunk_days" not in new


def test_download_series_resumes_across_a_window_that_straddles_the_old_boundary(tmp_path):
    """Smaller windows may re-request a day already on disk; it must not duplicate."""

    csv_path = tmp_path / "nifty_1m_WEEK_ATM_CALL.csv"
    header = ",".join(engine.OUTPUT_COLUMNS) + "\n"
    first_row = "2025-01-06 09:15:00,1,1,1,100.0,1,1,1,21500,21500,ATM,CALL,2025-01-09,3\n"
    csv_path.write_bytes((header + first_row).encode("utf-8"))
    # The old (wider) window ended on 01-07; the new windows end on 01-08 and 01-10.
    manifest = {
        "ATM_CALL": {
            "last_to_date": "2025-01-07",
            "last_timestamp": "2025-01-06 09:15:00",
            "bytes": csv_path.stat().st_size,
            "rows": 1,
        }
    }
    windows = [(date(2025, 1, 6), date(2025, 1, 8)), (date(2025, 1, 8), date(2025, 1, 10))]

    rows = engine.download_series(
        one_day_client({"2025-01-06": 100.0, "2025-01-08": 120.0}),
        make_args(), DEFAULTS, tmp_path, "ATM", "CALL",
        windows, EXPIRY_MAP, manifest, tmp_path / engine.MANIFEST_FILENAME, None,
    )

    written = pd.read_csv(csv_path)
    assert written["close"].tolist() == [100.0, 120.0], "01-06 re-served must be dropped, 01-08 added"
    assert rows == 2


# ---------------------------------------------------------------------------
# A stale CSV with no resume state
# ---------------------------------------------------------------------------


def test_a_stale_csv_is_discarded_when_the_manifest_is_gone(tmp_path):
    """A lost or damaged manifest used to duplicate every existing candle.

    `load_manifest` documents damage as "start over", but download_series kept
    the CSV and appended with no last_timestamp to de-duplicate against.
    """
    csv_path = tmp_path / "nifty_1m_WEEK_ATM_CALL.csv"
    header = ",".join(engine.OUTPUT_COLUMNS) + "\n"
    row = "2025-01-06 09:15:00,1,1,1,100.0,1,1,1,21500,21500,ATM,CALL,2025-01-09,3\n"
    csv_path.write_bytes((header + row).encode("utf-8"))

    engine.download_series(
        one_day_client({"2025-01-06": 100.0}),
        make_args(), DEFAULTS, tmp_path, "ATM", "CALL",
        [(date(2025, 1, 6), date(2025, 1, 7))], EXPIRY_MAP, {},  # empty manifest
        tmp_path / engine.MANIFEST_FILENAME, None,
    )

    written = pd.read_csv(csv_path)
    assert len(written) == 1, "the orphaned row must be discarded, not duplicated"
    assert written["timestamp"].tolist() == ["2025-01-06 09:15:00"]


# ---------------------------------------------------------------------------
# Labelling must match the contracts actually downloaded
# ---------------------------------------------------------------------------


def test_month_expiries_are_refused_rather_than_labelled_from_the_weekly_calendar():
    """Monthly bars carrying weekly expiry dates would be silently wrong."""
    problems = engine.validate_args(make_args(expiry_flag="MONTH", calendar_csv=""))

    assert any("MONTH" in p for p in problems), problems
    assert any("--calendar-csv" in p for p in problems), problems


def test_month_expiries_are_allowed_with_an_operator_supplied_calendar():
    assert engine.validate_args(make_args(expiry_flag="MONTH", calendar_csv="cal.csv")) == []


# ---------------------------------------------------------------------------
# Verification reads what was actually written
# ---------------------------------------------------------------------------


def test_verification_reads_the_atm_files_that_were_written(tmp_path):
    """With --calendar-csv there is no pre-pass, so verification used to check
    nothing at all and report "no ATM data available"."""
    args = make_args()
    for option_type, close in (("CALL", 7.0), ("PUT", 6.0)):
        frame = written_frame(["2025-01-08 15:29", "2025-01-09 15:29"])
        frame.loc[0, "close"] = 60.0
        frame.loc[1, "close"] = close
        frame.to_csv(engine.series_csv_path(tmp_path, DEFAULTS, args, "ATM", option_type), index=False)

    calls, puts = engine.read_atm_series(tmp_path, DEFAULTS, args)

    assert not calls.empty and not puts.empty
    assert engine.verify_expiries(calls, puts, [date(2025, 1, 9)]) == []


def test_verification_says_so_when_the_atm_files_are_absent(tmp_path):
    calls, puts = engine.read_atm_series(tmp_path, DEFAULTS, make_args())

    assert calls.empty and puts.empty
    assert engine.verify_expiries(calls, puts, [date(2025, 1, 9)]) == [
        "no ATM data available to verify expiries against"
    ]
