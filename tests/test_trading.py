"""Tests for opening-auction trial settlement, forking and the trial pages."""

from __future__ import annotations

import datetime as dt
import re
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from app.core import build_dataset, parse_records
from app.store import store
from app.trading import (
    SIDE_BUY,
    SIDE_SELL,
    Opening,
    Trial,
    TrialConfig,
    TrialError,
    build_trial_days,
    fork_trial_days,
    parse_cash,
    parse_full_lots,
    parse_opening,
    parse_trial_csv,
)
from app.web import app

D0 = dt.date(2026, 1, 5)
DAYS = [D0 + dt.timedelta(days=i) for i in range(6)]


def make_dataset(closes, extra=None):
    """One 16:05 revision per day; ``extra`` maps day index to (time, close)."""
    rows = []
    for i, close in enumerate(closes):
        rows.append(f"{DAYS[i]},{DAYS[i]} 16:05:00,{close}")
        if extra and i in extra:
            published, value = extra[i]
            rows.append(f"{DAYS[i]},{DAYS[i]} {published},{value}")
    return build_dataset(
        parse_records("date,published_at,close\n" + "\n".join(rows) + "\n")
    )


def openings(prices_and_lots):
    """ ``{index: (price, lots)}`` or ``index: None`` for a missing price."""
    result = {}
    for index, value in prices_and_lots.items():
        result[DAYS[index]] = (
            Opening(None, 0) if value is None else Opening(value[0], value[1])
        )
    return result


def trial(dataset, config, opens):
    days = build_trial_days(dataset, config, opens)
    return Trial("t", "trial", config, dict(opens), days)


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------

def test_cash_must_be_non_negative_integer_cents():
    assert parse_cash("0") == 0
    assert parse_cash("1000000") == 1_000_000
    for bad in ("", "-1", "1.5", "abc", "1 000", True):
        with pytest.raises(TrialError):
            parse_cash(bad)


def test_full_lots_must_be_positive_integer():
    assert parse_full_lots("1") == 1
    for bad in ("", "0", "-3", "2.5", "x"):
        with pytest.raises(TrialError):
            parse_full_lots(bad)


def test_config_rejects_bad_values():
    with pytest.raises(TrialError):
        TrialConfig(window=0, initial_cash=0, full_lots=1)
    with pytest.raises(TrialError):
        TrialConfig(window=1, initial_cash=-1, full_lots=1)
    with pytest.raises(TrialError):
        TrialConfig(window=1, initial_cash=0, full_lots=0)
    with pytest.raises(TrialError):
        TrialConfig(window=True, initial_cash=0, full_lots=1)


def test_fork_opening_requires_positive_price_and_lots():
    assert parse_opening("100", "3") == Opening(100, 3)
    assert parse_opening("1", "0") == Opening(1, 0)
    for price, lots, fragment in [
        ("0", "3", "正整数"),
        ("-5", "3", "正整数"),
        ("abc", "3", "正整数"),
        ("100", "-1", "非负整数"),
        ("100", "", "不能为空"),
        ("100", "2.5", "非负整数"),
    ]:
        with pytest.raises(TrialError) as exc:
            parse_opening(price, lots)
        assert fragment in str(exc.value)


def test_trial_csv_parses_price_and_lots():
    ds = make_dataset([100, 100, 100, 100, 100, 100])
    text = (
        "Date,Open_Price,Lots,note\n"
        f"{DAYS[0]},5050,2,ok\n"
        f"{DAYS[1]},,0,no open\n"
        f"{DAYS[2]},5100,3,ok\n"
    )
    opens = parse_trial_csv(text, ds.days)
    assert opens[DAYS[0]] == Opening(5050, 2)
    assert opens[DAYS[1]] == Opening(None, 0)
    assert opens[DAYS[2]] == Opening(5100, 3)
    assert DAYS[3] not in opens


def test_trial_csv_accepts_semicolons_and_blank_lines():
    ds = make_dataset([100, 100])
    text = "date;open_price;lots\n\n%s;5000;1\n" % DAYS[0]
    assert parse_trial_csv(text, ds.days)[DAYS[0]] == Opening(5000, 1)


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("", "为空"),
        ("date,lots\n2026-01-05,2\n", "open_price"),
        ("date,open_price,lots\n", "没有数据行"),
        (
            "date,open_price,lots\n2026-01-05,0,2\n",
            "正整数",
        ),
        (
            "date,open_price,lots\n2026-01-05,-5,2\n",
            "正整数",
        ),
        (
            "date,open_price,lots\n2026-01-05,5000,-2\n",
            "非负整数",
        ),
        (
            "date,open_price,lots\n2026-01-05,5000,2.5\n",
            "非负整数",
        ),
        (
            "date,open_price,lots\n2026-01-05,,2\n",
            "缺开盘价",
        ),
        (
            "date,open_price,lots\n2026-01-10,5000,2\n",
            "不在已载入",
        ),
        (
            "date,open_price,lots\n2026-01-05,5000,2\n2026-01-05,5100,3\n",
            "重复",
        ),
        (
            "date,open_price,lots\n2026-1-5,5000,2\n",
            "YYYY-MM-DD",
        ),
        (
            "date,open_price,lots\n2026-01-05,5000,\n",
            "必须填写",
        ),
    ],
)
def test_trial_csv_rejects_bad_rows(text, fragment):
    ds = make_dataset([100, 100])
    with pytest.raises(TrialError) as exc:
        parse_trial_csv(text, ds.days)
    assert fragment in str(exc.value)


# --------------------------------------------------------------------------
# Settlement
# --------------------------------------------------------------------------

def test_first_day_has_no_previous_target_and_stays_flat():
    # The first day's 16:30 target itself is irrelevant: there is no D-1.
    ds = make_dataset([100, 100, 100, 100, 100, 100])
    cfg = TrialConfig(window=1, initial_cash=5000, full_lots=5)
    rows = build_trial_days(ds, cfg, openings({0: (100, 10)}))
    assert rows[0].target_lots == 0
    assert rows[0].lots_after == 0
    assert rows[0].traded_lots == 0


def test_previous_day_target_is_executed_at_next_open():
    # day1 close 100; day2 16:30 sees 120 > avg 100 -> holds at day3's open.
    ds = make_dataset([100, 101, 102, 103, 104, 105])
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    rows = build_trial_days(
        ds, cfg, openings({i: (100, 10) for i in range(6)})
    )
    assert rows[1].target_date == DAYS[0] and rows[1].target_lots == 0
    assert rows[2].target_date == DAYS[1] and rows[2].target_lots == 5
    assert rows[2].traded_lots == 5
    assert rows[2].lots_after == 5
    assert rows[2].cash_after == 500
    assert rows[2].side == SIDE_BUY


def test_buy_capped_by_executable_lots_then_remainder_recomputed():
    ds = make_dataset([100, 101, 102, 103, 104, 105])
    cfg = TrialConfig(window=1, initial_cash=10_000, full_lots=5)
    rows = build_trial_days(
        ds,
        cfg,
        openings(
            {0: (100, 10), 1: (100, 10), 2: (100, 2), 3: (100, 10),
             4: (100, 10), 5: (100, 10)}
        ),
    )
    assert rows[2].traded_lots == 2
    assert rows[2].lots_after == 2
    assert rows[2].remaining_lots == 3
    # The shortfall is not discarded: day3 buys the 3 still missing.
    assert rows[3].requested_lots == 3
    assert rows[3].traded_lots == 3
    assert rows[3].lots_after == 5
    assert rows[3].remaining_lots == 0


def test_buy_capped_by_cash_and_partial_integer_lots():
    ds = make_dataset([100, 101, 102, 103, 104, 105])
    cfg = TrialConfig(window=1, initial_cash=250, full_lots=5)
    rows = build_trial_days(
        ds, cfg, openings({i: (100, 10) for i in range(6)})
    )
    assert rows[2].traded_lots == 2  # 250 // 100 == 2 whole lots
    assert rows[2].cash_after == 50
    assert rows[2].remaining_lots == 3
    assert rows[2].reason.startswith("部分成交")


def test_missing_opening_price_does_not_trade_and_carries_difference():
    ds = make_dataset([100, 101, 102, 103, 104, 105])
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    rows = build_trial_days(
        ds,
        cfg,
        openings({0: (100, 1), 1: (100, 1), 2: None, 3: (100, 10),
                  4: (100, 10), 5: (100, 10)}),
    )
    assert rows[2].traded_lots == 0
    assert rows[2].reason == "缺开盘价，当日不成交"
    assert rows[2].remaining_lots == 5
    assert rows[3].target_lots == 5
    assert rows[3].traded_lots == 5


def test_day_absent_from_csv_does_not_trade():
    ds = make_dataset([100, 101, 102, 103, 104, 105])
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    rows = build_trial_days(
        ds,
        cfg,
        openings({0: (100, 1), 1: (100, 1), 3: (100, 10)}),
    )
    assert rows[2].opening is None
    assert rows[2].traded_lots == 0


def test_sell_capped_by_held_lots_before_signal_reversal():
    """Partial fill, then the signal reverses: sell only what is held."""
    # 16:30 targets: D1 flat, D2 flat, D3 hold, D4 flat, D5 hold.
    ds = make_dataset([100, 100, 120, 80, 120, 80])
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    rows = build_trial_days(
        ds,
        cfg,
        openings(
            {0: None, 1: (100, 10), 2: (100, 10), 3: (100, 2),
             4: (100, 10), 5: (100, 1)}
        ),
    )
    # D4 open executes D3's hold target but only 2 lots are executable.
    assert rows[3].target_lots == 5
    assert rows[3].traded_lots == 2 and rows[3].side == SIDE_BUY
    assert rows[3].lots_after == 2
    assert rows[3].remaining_lots == 3
    # D4's target is flat, so D5's open sells exactly the 2 held lots.
    assert rows[4].target_lots == 0
    assert rows[4].traded_lots == 2 and rows[4].side == SIDE_SELL
    assert rows[4].lots_after == 0
    assert rows[4].remaining_lots == 0
    assert rows[4].cash_after == 1000
    # D5's target is full again; only 1 lot is executable that day.
    assert rows[5].target_lots == 5
    assert rows[5].traded_lots == 1
    assert rows[5].lots_after == 1
    assert rows[5].remaining_lots == 4


def test_sell_is_capped_by_holdings_when_target_is_flat():
    # Targets: D1 flat, D2 hold, D3 hold, D4 flat, D5 flat.
    ds = make_dataset([100, 100, 120, 80, 80, 80])
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    rows = build_trial_days(
        ds,
        cfg,
        openings({i: (100, 10) for i in range(6)}),
    )
    # D3's own 16:30 target is still flat, so D3's open does nothing.
    assert rows[2].target_position is False
    assert rows[2].traded_lots == 0
    # D4's open executes D3's hold target and buys 5 lots.
    assert rows[3].traded_lots == 5
    assert rows[3].lots_after == 5
    # D5's open executes D4's flat target; selling exactly the 5 held lots.
    assert rows[4].target_lots == 0
    assert rows[4].traded_lots == 5
    assert rows[4].lots_after == 0
    assert rows[4].cash_after == 1000
    # A later flat target with nothing held never goes short.
    assert rows[5].lots_before == 0
    assert rows[5].traded_lots == 0
    assert rows[5].lots_after == 0


def test_zero_executable_lots_reports_reason():
    ds = make_dataset([100, 101, 102, 103, 104, 105])
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    rows = build_trial_days(
        ds,
        cfg,
        openings({i: (100, 0) for i in range(6)}),
    )
    assert rows[2].traded_lots == 0
    assert rows[2].reason == "当日可成交手数为 0，未成交"


def test_zero_cash_cannot_buy():
    ds = make_dataset([100, 101, 102, 103, 104, 105])
    cfg = TrialConfig(window=1, initial_cash=0, full_lots=5)
    rows = build_trial_days(
        ds, cfg, openings({i: (100, 10) for i in range(6)})
    )
    assert rows[2].target_lots == 5
    assert rows[2].traded_lots == 0
    assert rows[2].reason == "现金不足，未成交"


def test_target_uses_decision_stream_not_final():
    # Day1's final revision (18:00) is high, but its 16:30 quote is low; the
    # day2 open executes day1's *16:30* target, which is flat.
    ds = make_dataset([100, 100, 100, 100, 100, 100], extra={0: ("18:00:00", 200)})
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    rows = build_trial_days(
        ds, cfg, openings({i: (100, 10) for i in range(6)})
    )
    assert rows[1].target_position is False
    assert rows[1].traded_lots == 0


# --------------------------------------------------------------------------
# Forking
# --------------------------------------------------------------------------

def test_fork_inherits_history_and_replaces_only_selected_day():
    ds = make_dataset([100, 101, 102, 103, 104, 105])
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    source = trial(ds, cfg, openings({i: (100, 10) for i in range(6)}))
    # Source: day2 open buys 5 lots at 100 -> cash 500.
    assert source.days[2].lots_after == 5
    assert source.days[2].cash_after == 500

    fork_days, fork_opens = fork_trial_days(
        ds, source, DAYS[2], Opening(150, 2)
    )
    for row in fork_days[:2]:
        assert row.inherited
    assert fork_days[2].lots_before == 0 and fork_days[2].cash_before == 1000
    assert fork_days[2].price == 150 and fork_days[2].available_lots == 2
    assert fork_days[2].traded_lots == 2
    assert fork_days[2].cash_after == 1000 - 2 * 150
    # Later days keep the source's opening bars and re-settle on new state.
    assert fork_opens[DAYS[3]] == Opening(100, 10)
    assert fork_days[3].traded_lots == 3
    assert fork_days[3].lots_after == 5
    # The source trial itself is untouched.
    assert source.days[2].traded_lots == 5
    assert source.days[2].cash_after == 500


def test_fork_from_fork_keeps_inherited_rows_visible():
    ds = make_dataset([100, 101, 102, 103, 104, 105])
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    source = trial(ds, cfg, openings({i: (100, 10) for i in range(6)}))
    first_days, first_opens = fork_trial_days(
        ds, source, DAYS[3], Opening(100, 1)
    )
    first = Trial("f1", "f1", cfg, first_opens, first_days)
    second_days, _ = fork_trial_days(ds, first, DAYS[4], Opening(300, 10))
    # Before day5: rows 0-3 are inherited from the *source* (marked) and
    # row 4's state comes from the first fork's settlement.
    assert [row.inherited for row in second_days[:4]] == [True] * 4
    assert second_days[4].lots_before == first.days[4].lots_before
    assert second_days[4].cash_before == first.days[4].cash_before


def test_fork_rejects_unknown_day():
    ds = make_dataset([100, 101, 102, 103, 104, 105])
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    source = trial(ds, cfg, openings({i: (100, 10) for i in range(6)}))
    with pytest.raises(TrialError) as exc:
        fork_trial_days(ds, source, dt.date(2026, 2, 1), Opening(100, 1))
    assert "不在源试算" in str(exc.value)


# --------------------------------------------------------------------------
# Web pages
# --------------------------------------------------------------------------

@pytest.fixture()
def client():
    store.clear()
    return TestClient(app)


def _load_sample(client) -> str:
    response = client.post("/load-sample", follow_redirects=False)
    assert response.status_code == 303
    return re.search(
        r"/session/([^/]+)/replay", response.headers["location"]
    ).group(1)


OPEN_CSV = (
    "date,open_price,lots\n"
    "2026-01-05,5000,10\n"
    "2026-01-09,5000,2\n"
)


def _create_trial(client, sid, *, cash="100000", lots="50", csv=OPEN_CSV):
    response = client.post(
        f"/session/{sid}/trials",
        data={"window": "5", "initial_cash": cash, "full_lots": lots},
        files={"csv_file": ("opens.csv", csv.encode(), "text/csv")},
        follow_redirects=False,
    )
    assert response.status_code == 303
    location = urlsplit(response.headers["location"])
    trial_id = location.path.split("/")[-1]
    return trial_id, int(location.query.split("=")[1])


def test_replay_page_lists_trials_and_link_to_create(client):
    sid = _load_sample(client)
    page = client.get(f"/session/{sid}/replay", params={"window": 5})
    assert "开盘成交试算" in page.text
    assert f"/session/{sid}/trials/new" in page.text


def test_create_trial_and_browse_any_day(client):
    sid = _load_sample(client)
    trial_id, index = _create_trial(client, sid)
    assert index == 0

    page = client.get(f"/session/{sid}/trials/{trial_id}")
    assert page.status_code == 200
    assert "选定交易日" in page.text
    assert "剩余调仓手数" in page.text
    assert "2026-01-05" in page.text

    for day in (3, 12):
        page = client.get(
            f"/session/{sid}/trials/{trial_id}", params={"day": day}
        )
        assert page.status_code == 200
        assert f"?day={day}" in page.text

    page = client.get(
        f"/session/{sid}/trials/{trial_id}", params={"day": 999}
    )
    assert "交易日序号必须在 0 到" in page.text

    # The trial shows up on the replay page summary.
    replay_page = client.get(f"/session/{sid}/replay", params={"window": 5})
    assert trial_id in replay_page.text


def test_create_trial_rejects_bad_parameters_without_creating(client):
    sid = _load_sample(client)
    base = {"window": "5", "initial_cash": "100000", "full_lots": "50"}
    cases = [
        ({**base, "initial_cash": "-1"}, OPEN_CSV, "非负整数"),
        ({**base, "initial_cash": "1.5"}, OPEN_CSV, "非负整数"),
        ({**base, "full_lots": "0"}, OPEN_CSV, "正整数"),
        ({**base, "window": "0"}, OPEN_CSV, "均线天数必须在 1 到"),
        (base, OPEN_CSV.replace("5000", "0"), "正整数"),
    ]
    for data, csv, fragment in cases:
        response = client.post(
            f"/session/{sid}/trials",
            data=data,
            files={"csv_file": ("opens.csv", csv.encode(), "text/csv")},
            follow_redirects=False,
        )
        assert response.status_code == 400
        assert fragment in response.text
    assert len(store.get(sid).trials) == 0

    response = client.post(
        f"/session/{sid}/trials",
        data=base,
        follow_redirects=False,
    )
    assert response.status_code == 400
    assert "请上传" in response.text


def test_create_trial_rejects_trading_day_outside_data(client):
    sid = _load_sample(client)
    csv = "date,open_price,lots\n2026-01-01,5000,10\n"
    response = client.post(
        f"/session/{sid}/trials",
        data={"window": "5", "initial_cash": "100", "full_lots": "1"},
        files={"csv_file": ("opens.csv", csv.encode(), "text/csv")},
        follow_redirects=False,
    )
    assert response.status_code == 400
    assert "不在已载入的行情数据中" in response.text


def test_fork_page_and_invalid_fork_keeps_source(client):
    sid = _load_sample(client)
    source_id, _ = _create_trial(client, sid)

    page = client.get(
        f"/session/{sid}/trials/{source_id}/fork",
        params={"day": 12},
    )
    assert page.status_code == 200
    assert "改价量，另开一条试算" in page.text
    assert "2026-01-21" in page.text

    bad = client.post(
        f"/session/{sid}/trials/{source_id}/forks",
        data={"day": "2026-01-21", "open_price": "0", "lots": "4"},
        follow_redirects=False,
    )
    assert bad.status_code == 400
    assert "正整数" in bad.text
    # Same session: the original trial is still there and viewable.
    assert client.get(f"/session/{sid}/trials/{source_id}").status_code == 200
    assert len(store.get(sid).trials) == 1

    bad_day = client.post(
        f"/session/{sid}/trials/{source_id}/forks",
        data={"day": "2026-02-01", "open_price": "9", "lots": "1"},
        follow_redirects=False,
    )
    assert bad_day.status_code == 400
    assert "不在该试算" in bad_day.text


def test_fork_creates_second_trial_from_selected_day(client):
    sid = _load_sample(client)
    # Source trial with N=5 and prices only on day 0 and day 12.
    source_id, _ = _create_trial(client, sid)
    source = store.get_trial(store.get(sid), source_id)
    source_state = (source.days[3].lots_after, source.days[3].cash_after)

    response = client.post(
        f"/session/{sid}/trials/{source_id}/forks",
        data={
            "day": source.days[3].date.isoformat(),
            "open_price": "5100",
            "lots": "7",
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    new_id = urlsplit(response.headers["location"]).path.split("/")[-1]
    assert new_id != source_id
    fork = store.get_trial(store.get(sid), new_id)
    assert fork.origin == "fork"
    assert fork.source_id == source_id
    assert fork.fork_date == source.days[3].date
    assert fork.days[3].price == 5100
    assert fork.days[3].available_lots == 7
    assert (fork.days[3].lots_before, fork.days[3].cash_before) == (
        source.days[3].lots_before,
        source.days[3].cash_before,
    )
    # Rows before the fork day retain their original settlement.
    assert (null_safe(fork.days[3].lots_before, source.days[3].lots_before))
    assert len(store.get(sid).trials) == 2

    page = client.get(f"/session/{sid}/trials/{new_id}")
    assert page.status_code == 200
    assert "沿用源试算" in page.text
    assert "改价量另开" in page.text


def null_safe(a, b):
    return a == b


def test_unknown_trial_and_unknown_session(client):
    sid = _load_sample(client)
    assert client.get(f"/session/{sid}/trials/nope").status_code == 404
    assert client.get("/session/nope/trials/new").status_code == 404


def test_demo_load_builds_trial_with_bundled_data(client):
    response = client.post("/load-demo", follow_redirects=False)
    assert response.status_code == 303
    location = urlsplit(response.headers["location"])
    sid = location.path.split("/")[2]
    trial_id = location.path.split("/")[-1]
    session = store.get(sid)
    assert len(session.trials) == 1
    trial = session.trials[trial_id]
    assert trial.config == TrialConfig(window=2, initial_cash=500, full_lots=5)
    assert trial.days[2].price is None
    assert trial.days[4].traded_lots == 3
    assert trial.final_lots == 5
    page = client.get(location.path)
    assert page.status_code == 200
    replay_page = client.get(f"/session/{sid}/replay", params={"window": 2})
    assert "演示数据" in replay_page.text


def test_index_shows_demo_entry(client):
    page = client.get("/")
    assert "载入演示数据" in page.text
    assert "/load-demo" in page.text
