"""MAT-102 regressions for quantity-bearing live-exposure bookkeeping."""

from __future__ import annotations

import re
from dataclasses import FrozenInstanceError
from datetime import date

import pytest

from Dependencies.broker_contract import OrderResult, OrderStatus
from Dependencies.execution_ledger import (
    ExecutionLedger,
    LegSpec,
    OrderAttemptHandle,
    OrderIntent,
    build_order_tag,
)


def _spec(
    *,
    role: str = "N",
    correlation_id: str = "4F8D2Q7J",
    target_quantity: object = 50,
) -> LegSpec:
    return LegSpec(
        strategy="HeikinAshi",
        correlation_id=correlation_id,
        role=role,
        underlying="NIFTY",
        symbol="NIFTY-22500-CE",
        option_type="CE",
        strike=22500.0,
        expiry=date(2026, 7, 16),
        opening_side="BUY",
        target_quantity=target_quantity,  # type: ignore[arg-type]
    )


def _result(
    *,
    order_id: str,
    requested: int,
    filled: int,
    status: OrderStatus,
    broker_state: str,
    average_fill_price: float = 0.0,
) -> OrderResult:
    return OrderResult(
        order_id=order_id,
        requested_quantity=requested,
        filled_quantity=filled,
        remaining_quantity=requested - filled,
        status=status,
        broker_state=broker_state,
        reason=f"test {broker_state.lower()}",
        average_fill_price=average_fill_price,
    )


def test_leg_is_registered_before_submission_and_cannot_look_flat() -> None:
    ledger = ExecutionLedger()

    leg = ledger.register(_spec())

    assert leg.requested_quantity == 50
    assert leg.filled_quantity == 0
    assert leg.remaining_quantity == 50
    assert leg.confirmed_live_quantity == 0
    assert leg.exposure_indeterminate is True
    assert leg.exposure_possible is True
    assert leg.broker_confirmed_flat is False
    assert leg.risk_quantity == 50


def test_partial_open_applies_only_fill_deltas_then_retries_unfinished_quantity() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    first_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)

    leg = ledger.apply_result(
        first_attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=20,
            status=OrderStatus.PARTIAL,
            broker_state="PARTIAL",
        ),
    )
    assert leg.confirmed_live_quantity == 20
    assert leg.safe_open_retry_quantity == 0
    assert leg.exposure_indeterminate is True

    # Broker status quantities are cumulative for this order. Seeing 30 later
    # adds only ten units, never the full 30 again.
    leg = ledger.apply_result(
        first_attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=30,
            status=OrderStatus.PARTIAL,
            broker_state="PARTIAL",
        ),
    )
    assert leg.confirmed_live_quantity == 30
    assert leg.requested_quantity == 50
    assert leg.filled_quantity == 30
    assert leg.remaining_quantity == 20

    # A terminal cancellation proves the unfinished 20 cannot still fill.
    leg = ledger.apply_result(
        first_attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=30,
            status=OrderStatus.PARTIAL,
            broker_state="CANCELLED",
        ),
    )
    assert leg.exposure_indeterminate is False
    assert leg.safe_open_retry_quantity == 20

    retry_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 20)
    leg = ledger.apply_result(
        retry_attempt,
        _result(
            order_id="OPEN-2",
            requested=20,
            filled=20,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
        ),
    )

    assert leg.confirmed_live_quantity == 50
    assert leg.requested_quantity == 50
    assert leg.filled_quantity == 50
    assert leg.remaining_quantity == 0
    assert leg.entry_complete is True
    assert leg.safe_open_retry_quantity == 0
    assert first_attempt.order_tag != retry_attempt.order_tag
    assert first_attempt.sequence == 1
    assert retry_attempt.sequence == 2


def test_fill_notional_is_weighted_across_status_updates_and_retries() -> None:
    """The leg price represents every confirmed unit, not only the last order."""
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    first = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    leg = ledger.apply_result(
        first,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=20,
            status=OrderStatus.PARTIAL,
            broker_state="PARTIAL",
            average_fill_price=100.0,
        ),
    )
    assert leg.entry_priced_quantity == 20
    assert leg.entry_fill_notional == 2_000.0
    assert leg.entry_average_fill_price == 100.0

    leg = ledger.apply_result(
        first,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=30,
            status=OrderStatus.PARTIAL,
            broker_state="CANCELLED",
            average_fill_price=110.0,
        ),
    )
    retry = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 20)
    leg = ledger.apply_result(
        retry,
        _result(
            order_id="OPEN-2",
            requested=20,
            filled=20,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
            average_fill_price=130.0,
        ),
    )

    assert leg.entry_priced_quantity == 50
    assert leg.entry_fill_notional == 5_900.0
    assert leg.entry_average_fill_price == 118.0
    assert leg.latest_attempt is not None
    assert leg.latest_attempt.average_fill_price == 130.0

    close_first = ledger.start_attempt(leg.exposure_id, OrderIntent.CLOSE, 50)
    leg = ledger.apply_result(
        close_first,
        _result(
            order_id="CLOSE-1",
            requested=50,
            filled=10,
            status=OrderStatus.PARTIAL,
            broker_state="CANCELLED",
            average_fill_price=150.0,
        ),
    )
    close_retry = ledger.start_attempt(leg.exposure_id, OrderIntent.CLOSE, 40)
    leg = ledger.apply_result(
        close_retry,
        _result(
            order_id="CLOSE-2",
            requested=40,
            filled=40,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
            average_fill_price=140.0,
        ),
    )

    assert leg.close_priced_quantity == 50
    assert leg.close_fill_notional == 7_100.0
    assert leg.close_average_fill_price == 142.0


def test_later_cumulative_price_can_upgrade_previously_unpriced_fills() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    leg = ledger.apply_result(
        attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=20,
            status=OrderStatus.PARTIAL,
            broker_state="PARTIAL",
        ),
    )
    assert leg.entry_priced_quantity == 0
    assert leg.entry_average_fill_price == 0.0

    leg = ledger.apply_result(
        attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=20,
            status=OrderStatus.PARTIAL,
            broker_state="CANCELLED",
            average_fill_price=101.5,
        ),
    )
    assert leg.entry_priced_quantity == 20
    assert leg.entry_fill_notional == 2_030.0
    assert leg.entry_average_fill_price == 101.5


def test_impossible_cumulative_fill_notional_is_rejected_atomically() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    leg = ledger.apply_result(
        attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=20,
            status=OrderStatus.PARTIAL,
            broker_state="PARTIAL",
            average_fill_price=200.0,
        ),
    )

    with pytest.raises(ValueError, match="cumulative fill notional moved backwards"):
        ledger.apply_result(
            attempt,
            _result(
                order_id="OPEN-1",
                requested=50,
                filled=30,
                status=OrderStatus.PARTIAL,
                broker_state="PARTIAL",
                average_fill_price=100.0,
            ),
        )

    unchanged = ledger.get(leg.exposure_id)
    assert unchanged.confirmed_live_quantity == 20
    assert unchanged.entry_fill_notional == 4_000.0
    assert unchanged.entry_priced_quantity == 20


def test_equal_quantity_cumulative_notional_cannot_regress() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    ledger.apply_result(
        attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=20,
            status=OrderStatus.PARTIAL,
            broker_state="PARTIAL",
            average_fill_price=200.0,
        ),
    )

    with pytest.raises(ValueError, match="cumulative fill notional moved backwards"):
        ledger.apply_result(
            attempt,
            _result(
                order_id="OPEN-1",
                requested=50,
                filled=20,
                status=OrderStatus.PARTIAL,
                broker_state="CANCELLED",
                average_fill_price=199.0,
            ),
        )


def test_partial_close_never_resubmits_original_quantity() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    open_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    leg = ledger.apply_result(
        open_attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=50,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
        ),
    )

    close_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.CLOSE, 50)
    leg = ledger.apply_result(
        close_attempt,
        _result(
            order_id="CLOSE-1",
            requested=50,
            filled=20,
            status=OrderStatus.PARTIAL,
            broker_state="PARTIAL",
        ),
    )
    assert leg.confirmed_live_quantity == 30
    assert leg.requested_quantity == 50
    assert leg.filled_quantity == 50
    assert leg.remaining_quantity == 0
    assert leg.risk_quantity == 30
    assert leg.safe_close_retry_quantity == 0
    assert leg.broker_confirmed_flat is False

    leg = ledger.apply_result(
        close_attempt,
        _result(
            order_id="CLOSE-1",
            requested=50,
            filled=20,
            status=OrderStatus.PARTIAL,
            broker_state="CANCELLED",
        ),
    )
    assert leg.safe_close_retry_quantity == 30

    retry_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.CLOSE, 30)
    leg = ledger.apply_result(
        retry_attempt,
        _result(
            order_id="CLOSE-2",
            requested=30,
            filled=30,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
        ),
    )
    assert leg.confirmed_live_quantity == 0
    assert leg.broker_confirmed_flat is True
    assert leg.exposure_possible is False


def test_unknown_open_without_order_id_remains_possible_and_not_retryable() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)

    leg = ledger.apply_result(
        attempt,
        _result(
            order_id="",
            requested=50,
            filled=0,
            status=OrderStatus.UNKNOWN,
            broker_state="RESPONSE_LOST",
        ),
    )

    assert leg.confirmed_live_quantity == 0
    assert leg.risk_quantity == 50
    assert leg.exposure_possible is True
    assert leg.safe_open_retry_quantity == 0
    assert leg.broker_confirmed_flat is False


def test_ledger_reuses_unfinished_leg_but_not_a_completed_flat_trade() -> None:
    ledger = ExecutionLedger()
    first = ledger.register(_spec())

    assert ledger.find_unfinished(_spec()) == first
    assert ledger.register(_spec()) == first

    attempt = ledger.start_attempt(first.exposure_id, OrderIntent.OPEN, 50)
    first = ledger.apply_result(
        attempt,
        _result(
            order_id="REJECT-1",
            requested=50,
            filled=0,
            status=OrderStatus.REJECTED,
            broker_state="REJECTED",
        ),
    )
    assert first.broker_confirmed_flat is True
    assert ledger.find_unfinished(_spec()) is None

    second = ledger.register(_spec(correlation_id="8A7B6C5D"))
    assert second.exposure_id != first.exposure_id


def test_order_tags_are_bounded_ascii_and_preserve_trade_correlation() -> None:
    entry_1 = build_order_tag("HeikinAshi", "4F8D2Q7J", "N", "E", 1)
    entry_2 = build_order_tag("HeikinAshi", "4F8D2Q7J", "N", "E", 2)
    mirror = build_order_tag("HeikinAshi", "4F8D2Q7J", "B", "E", 1)

    assert re.fullmatch(r"[A-Z0-9-]{1,20}", entry_1)
    assert len(entry_1) == 20
    assert entry_1[:-1] == entry_2[:-1]
    assert entry_1 != entry_2
    assert entry_1 != mirror


@pytest.mark.parametrize("broker_state", ["COMPLETE", "CANCELLED"])
def test_unknown_status_never_uses_raw_terminal_label_to_hide_exposure(
    broker_state: str,
) -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)

    leg = ledger.apply_result(
        attempt,
        _result(
            order_id="",
            requested=50,
            filled=0,
            status=OrderStatus.UNKNOWN,
            broker_state=broker_state,
        ),
    )

    assert leg.exposure_indeterminate is True
    assert leg.exposure_possible is True
    assert leg.broker_confirmed_flat is False
    assert leg.safe_open_retry_quantity == 0
    assert leg.risk_quantity == 50


def test_stale_attempt_result_is_rejected_before_it_can_mutate_exposure() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    first_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    leg = ledger.apply_result(
        first_attempt,
        _result(
            order_id="",
            requested=50,
            filled=0,
            status=OrderStatus.REJECTED,
            broker_state="REJECTED",
        ),
    )
    second_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    before_late_result = ledger.get(leg.exposure_id)

    with pytest.raises(RuntimeError, match="stale order-attempt handle"):
        ledger.apply_result(
            first_attempt,
            _result(
                order_id="LATE-OLD-ORDER",
                requested=50,
                filled=50,
                status=OrderStatus.FILLED,
                broker_state="COMPLETE",
            ),
        )

    assert ledger.get(leg.exposure_id) == before_late_result
    assert second_attempt.sequence == 2


def test_terminal_attempt_cannot_regress_on_equal_fill_nonterminal_snapshot() -> None:
    """A late OPEN snapshot must not undo stronger terminal evidence."""

    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    terminal = ledger.apply_result(
        attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=50,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
        ),
    )

    late = ledger.apply_result(
        attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=50,
            status=OrderStatus.UNKNOWN,
            broker_state="OPEN",
        ),
    )

    assert late == terminal
    assert late.entry_complete is True
    assert late.exposure_indeterminate is False
    assert late.latest_attempt is not None
    assert late.latest_attempt.terminal is True


def test_state_snapshot_exposes_the_exact_latest_attempt_handle() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)

    state = ledger.get(leg.exposure_id)

    assert state.latest_attempt_handle == attempt


def test_entry_cannot_reopen_a_leg_after_closing_has_started() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    open_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    leg = ledger.apply_result(
        open_attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=50,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
        ),
    )
    close_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.CLOSE, 50)
    leg = ledger.apply_result(
        close_attempt,
        _result(
            order_id="CLOSE-1",
            requested=50,
            filled=20,
            status=OrderStatus.PARTIAL,
            broker_state="CANCELLED",
        ),
    )

    with pytest.raises(RuntimeError, match="closing has started"):
        ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 20)

    retry_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.CLOSE, 30)
    leg = ledger.apply_result(
        retry_attempt,
        _result(
            order_id="CLOSE-2",
            requested=30,
            filled=30,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
        ),
    )
    assert leg.broker_confirmed_flat is True

    with pytest.raises(RuntimeError, match="closing has started"):
        ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)

    replacement = ledger.register(_spec(correlation_id="8A7B6C5D"))
    assert replacement.exposure_id != leg.exposure_id


def test_order_tags_remain_broker_safe_for_unbounded_attempt_sequences() -> None:
    attempt_36 = build_order_tag("HeikinAshi", "4F8D2Q7J", "N", "X", 36)
    attempt_10_000 = build_order_tag("HeikinAshi", "4F8D2Q7J", "N", "X", 10_000)

    for tag in (attempt_36, attempt_10_000):
        assert re.fullmatch(r"[A-Z0-9-]{1,20}", tag)
        assert len(tag) <= 20
    assert attempt_36 != attempt_10_000


def test_reducing_retries_continue_after_attempt_35() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    open_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    leg = ledger.apply_result(
        open_attempt,
        _result(
            order_id="OPEN",
            requested=50,
            filled=50,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
        ),
    )

    latest_attempt = open_attempt
    for sequence in range(2, 42):
        latest_attempt = ledger.start_attempt(
            leg.exposure_id,
            OrderIntent.CLOSE,
            50,
        )
        leg = ledger.apply_result(
            latest_attempt,
            _result(
                order_id=f"REJECT-{sequence}",
                requested=50,
                filled=0,
                status=OrderStatus.REJECTED,
                broker_state="REJECTED",
            ),
        )

    assert latest_attempt.sequence == 41
    assert len(latest_attempt.order_tag) <= 20
    assert leg.confirmed_live_quantity == 50
    assert leg.safe_close_retry_quantity == 50


@pytest.mark.parametrize("invalid_quantity", [True, 50.0, 1.5, "50"])
def test_leg_target_quantity_requires_an_exact_integer(invalid_quantity: object) -> None:
    with pytest.raises(ValueError, match="target_quantity must be a positive integer"):
        _spec(target_quantity=invalid_quantity)


@pytest.mark.parametrize("invalid_quantity", [True, 50.0, 1.5, "50"])
def test_attempt_requested_quantity_requires_an_exact_integer(
    invalid_quantity: object,
) -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())

    with pytest.raises(ValueError, match="requested_quantity must be a positive integer"):
        ledger.start_attempt(
            leg.exposure_id,
            OrderIntent.OPEN,
            invalid_quantity,  # type: ignore[arg-type]
        )


def test_public_states_are_immutable_coherent_snapshots() -> None:
    ledger = ExecutionLedger()
    registered = ledger.register(_spec())
    attempt = ledger.start_attempt(registered.exposure_id, OrderIntent.OPEN, 50)
    filled = ledger.apply_result(
        attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=50,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
        ),
    )

    with pytest.raises(FrozenInstanceError):
        registered.confirmed_live_quantity = 0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        filled.latest_attempt.terminal = False  # type: ignore[misc,union-attr]

    assert registered.confirmed_live_quantity == 0
    assert filled.confirmed_live_quantity == 50
    assert ledger.get(filled.exposure_id) == filled
    assert ledger.active_states() == (filled,)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("strategy", " ", "strategy"),
        ("correlation_id", "SHORT", "correlation_id"),
        ("role", "NN", "role"),
        ("role", "_", "role"),
        ("underlying", "", "underlying and symbol"),
        ("symbol", "", "underlying and symbol"),
        ("option_type", "CALL", "option_type"),
        ("opening_side", "HOLD", "opening_side"),
        ("owner_id", "SHORT", "owner_id"),
    ],
)
def test_leg_identity_fields_fail_closed(
    field: str,
    value: object,
    message: str,
) -> None:
    kwargs: dict[str, object] = {
        "strategy": " HeikinAshi ",
        "correlation_id": "4f8d2q7j",
        "role": "n",
        "underlying": "nifty",
        "symbol": " NIFTY-22500-CE ",
        "option_type": "ce",
        "strike": 22500.0,
        "expiry": date(2026, 7, 16),
        "opening_side": "buy",
        "target_quantity": 50,
        "owner_id": "",
    }
    kwargs[field] = value
    with pytest.raises(ValueError, match=message):
        LegSpec(**kwargs)  # type: ignore[arg-type]


def test_leg_identity_is_normalized_once_at_registration() -> None:
    spec = LegSpec(
        strategy=" HeikinAshi ",
        correlation_id="4f8d2q7j",
        role="n",
        underlying="nifty",
        symbol=" NIFTY-22500-CE ",
        option_type="ce",
        strike=22500.0,
        expiry=date(2026, 7, 16),
        opening_side="buy",
        target_quantity=50,
        owner_id="8a7b6c5d",
    )
    assert spec.strategy == "HeikinAshi"
    assert spec.correlation_id == "4F8D2Q7J"
    assert spec.role == "N"
    assert spec.underlying == "NIFTY"
    assert spec.symbol == "NIFTY-22500-CE"
    assert spec.option_type == "CE"
    assert spec.opening_side == "BUY"
    assert spec.owner_id == "8A7B6C5D"


def test_registered_state_has_no_attempt_handle_and_no_safe_close() -> None:
    state = ExecutionLedger().register(_spec())
    assert state.latest_attempt_handle is None
    assert state.safe_close_retry_quantity == 0


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("", "4F8D2Q7J", "N", "E", 1), "strategy"),
        (("HeikinAshi", "SHORT", "N", "E", 1), "correlation_id"),
        (("HeikinAshi", "4F8D2Q7J", "NN", "E", 1), "role"),
        (("HeikinAshi", "4F8D2Q7J", "N", "_", 1), "phase"),
        (("HeikinAshi", "4F8D2Q7J", "N", "E", True), "attempt"),
        (("HeikinAshi", "4F8D2Q7J", "N", "E", 0), "attempt"),
    ],
)
def test_order_tag_inputs_are_strict(
    args: tuple[object, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        build_order_tag(*args)  # type: ignore[arg-type]


def test_completed_correlation_cannot_be_reused() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    ledger.apply_result(
        attempt,
        _result(
            order_id="REJECTED",
            requested=50,
            filled=0,
            status=OrderStatus.REJECTED,
            broker_state="REJECTED",
        ),
    )
    with pytest.raises(ValueError, match="already belongs"):
        ledger.register(_spec())


def test_start_attempt_rejects_invalid_intent_quantity_and_overlap() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    with pytest.raises(ValueError, match="intent"):
        ledger.start_attempt(leg.exposure_id, "OPEN", 50)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="safe retry quantity"):
        ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 25)

    ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    with pytest.raises(RuntimeError, match="previous order attempt"):
        ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)


def test_apply_result_rejects_wrong_types_and_missing_attempt() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    handle = OrderAttemptHandle(leg.exposure_id, 1, "M2-ABC-4F8D2Q7J-NE01")
    result = _result(
        order_id="OPEN",
        requested=50,
        filled=0,
        status=OrderStatus.UNKNOWN,
        broker_state="OPEN",
    )
    with pytest.raises(ValueError, match="handle"):
        ledger.apply_result("bad", result)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="result"):
        ledger.apply_result(handle, object())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="before start_attempt"):
        ledger.apply_result(handle, result)


def test_apply_result_rejects_changed_request_order_id_and_backwards_fill() -> None:
    ledger = ExecutionLedger()
    leg = ledger.register(_spec())
    attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.OPEN, 50)
    ledger.apply_result(
        attempt,
        _result(
            order_id="OPEN-1",
            requested=50,
            filled=20,
            status=OrderStatus.PARTIAL,
            broker_state="PARTIAL",
        ),
    )

    with pytest.raises(ValueError, match="requested quantity changed"):
        ledger.apply_result(
            attempt,
            _result(
                order_id="OPEN-1",
                requested=40,
                filled=20,
                status=OrderStatus.PARTIAL,
                broker_state="PARTIAL",
            ),
        )
    with pytest.raises(ValueError, match="order id changed"):
        ledger.apply_result(
            attempt,
            _result(
                order_id="OPEN-2",
                requested=50,
                filled=20,
                status=OrderStatus.PARTIAL,
                broker_state="PARTIAL",
            ),
        )
    with pytest.raises(ValueError, match="moved backwards"):
        ledger.apply_result(
            attempt,
            _result(
                order_id="OPEN-1",
                requested=50,
                filled=10,
                status=OrderStatus.PARTIAL,
                broker_state="PARTIAL",
            ),
        )


def test_adopt_carried_is_open_and_closable() -> None:
    """A leg left open overnight is adopted as already filled, then closed normally."""
    ledger = ExecutionLedger()

    leg = ledger.adopt_carried(_spec(), 50)

    assert leg.requested_quantity == 50
    assert leg.filled_quantity == 50
    assert leg.remaining_quantity == 0
    assert leg.confirmed_live_quantity == 50
    assert leg.exposure_indeterminate is False
    assert leg.exposure_possible is True
    assert leg.entry_complete is True
    assert leg.safe_close_retry_quantity == 50
    assert ledger.active_states() == (leg,)

    close_attempt = ledger.start_attempt(leg.exposure_id, OrderIntent.CLOSE, 50)
    leg = ledger.apply_result(
        close_attempt,
        _result(
            order_id="CLOSE-1",
            requested=50,
            filled=50,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
        ),
    )
    assert leg.confirmed_live_quantity == 0
    assert leg.broker_confirmed_flat is True
    assert leg.exposure_possible is False
    assert ledger.active_states() == ()


def test_adopt_carried_rejects_duplicate_and_mismatched_quantity() -> None:
    """A bad adoption (wrong quantity, a bool, or a repeated leg) is refused and leaves the ledger untouched, so
    a carried position is never double-counted.
    """
    ledger = ExecutionLedger()

    with pytest.raises(ValueError, match="confirmed_quantity"):
        ledger.adopt_carried(_spec(), 25)
    with pytest.raises(ValueError, match="confirmed_quantity"):
        ledger.adopt_carried(_spec(), True)  # type: ignore[arg-type]
    # A rejected adoption must leave nothing behind.
    assert ledger.active_states() == ()

    ledger.adopt_carried(_spec(), 50)
    with pytest.raises(ValueError, match="already"):
        ledger.adopt_carried(_spec(), 50)
    assert len(ledger.active_states()) == 1


def test_adopt_carried_rejects_an_unfinished_leg_with_the_same_signature() -> None:
    """Adopting onto a contract that already has an unfinished leg is refused, so two active legs never share
    one signature.
    """
    ledger = ExecutionLedger()
    existing = ledger.register(_spec(correlation_id="AAAA1111"))

    with pytest.raises(ValueError, match="signature"):
        ledger.adopt_carried(_spec(correlation_id="BBBB2222"), 50)

    # Nothing was stored: only the original leg is tracked.
    assert ledger.active_states() == (existing,)
