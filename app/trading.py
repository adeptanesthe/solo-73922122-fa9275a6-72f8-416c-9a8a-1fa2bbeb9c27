"""Opening-auction trial settlement for the moving-average replay.

The replay in :mod:`app.core` decides a target position (full or flat) at
each trading day's 16:30.  A *trial* turns those targets into simulated
fills at the next trading day's open:

* the account starts flat with a fixed amount of cash (integer cents);
* before each open, the previous trading day's 16:30 target is compared
  with the lots actually held;
* the order size is the target difference, capped by that day's executable
  lots and by available cash (buy) or held lots (sell);
* whole lots only; an unfilled remainder is simply recomputed at the next
  open against the latest target and actual holdings;
* a day without an opening price does not trade.

A trial can be forked: all fills and balances before the chosen day are
copied from the source trial, that day's opening price and executable lots
are replaced, and settlement continues from that day's open onward.

Prices are expressed in cents **per lot**, matching the "每手开盘价（正整数分）"
definition used by the trial CSV.  Cash is also integer cents.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
import secrets
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from .core import (
    MAX_UPLOAD_BYTES,
    STREAM_DECISION,
    Dataset,
    replay,
)

TRIAL_CSV_COLUMNS = ("date", "open_price", "lots")
MAX_FULL_LOTS = 1_000_000_000
MAX_CASH_CENTS = 10**15

SIDE_BUY = "buy"
SIDE_SELL = "sell"
SIDE_NONE = "none"

_ALIASES = {
    "date": ("date", "交易日"),
    "open_price": ("open_price", "open", "price", "开盘价"),
    "lots": ("lots", "volume", "available_lots", "可成交手数"),
}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_INT_RE = re.compile(r"^[0-9]+$")
MAX_OPEN_PRICE = 10**15


class TrialError(ValueError):
    """Raised when trial input is malformed or a trial cannot be created."""


@dataclass(frozen=True)
class Opening:
    """One day's opening auction: price in cents per lot and executable lots.

    ``price=None`` means no usable opening price was supplied for that day.
    """

    price: int | None
    lots: int = 0

    @property
    def missing(self) -> bool:
        return self.price is None


@dataclass(frozen=True)
class TrialConfig:
    window: int
    initial_cash: int
    full_lots: int

    def __post_init__(self) -> None:
        if isinstance(self.window, bool) or not isinstance(self.window, int):
            raise TrialError("均线天数必须为整数")
        if self.window < 1:
            raise TrialError("均线天数必须至少为 1")
        if isinstance(self.initial_cash, bool) or not isinstance(
            self.initial_cash, int
        ):
            raise TrialError("期初现金必须为整数分")
        if self.initial_cash < 0:
            raise TrialError("期初现金不能为负")
        if self.initial_cash > MAX_CASH_CENTS:
            raise TrialError(f"期初现金过大（上限 {MAX_CASH_CENTS} 分）")
        if isinstance(self.full_lots, bool) or not isinstance(self.full_lots, int):
            raise TrialError("满仓手数必须为整数")
        if self.full_lots < 1:
            raise TrialError("满仓手数必须为正整数")
        if self.full_lots > MAX_FULL_LOTS:
            raise TrialError(f"满仓手数过大（上限 {MAX_FULL_LOTS}）")


@dataclass(frozen=True)
class TrialDay:
    """Settlement detail for one trading day's opening auction."""

    date: dt.date
    target_date: dt.date | None
    target_position: bool | None
    target_lots: int
    lots_before: int
    cash_before: int
    opening: Opening | None
    side: str
    traded_lots: int
    cash_after: int
    lots_after: int
    remaining_lots: int
    reason: str
    inherited: bool = False

    @property
    def requested_lots(self) -> int:
        return self.target_lots - self.lots_before

    @property
    def price(self) -> int | None:
        return self.opening.price if self.opening else None

    @property
    def available_lots(self) -> int | None:
        if self.opening is None:
            return None
        return self.opening.lots

    @property
    def traded_label(self) -> str:
        if self.traded_lots == 0:
            return "—"
        if self.side == SIDE_BUY:
            return f"买入 {self.traded_lots} 手"
        if self.side == SIDE_SELL:
            return f"卖出 {self.traded_lots} 手"
        return f"{self.traded_lots} 手"


@dataclass
class Trial:
    """A computed opening-auction trial, owned by one market-data session."""

    id: str
    name: str
    config: TrialConfig
    opens: dict[dt.date, Opening]
    days: list[TrialDay]
    origin: str = "new"
    source_id: str | None = None
    fork_date: dt.date | None = None

    @property
    def final(self) -> TrialDay:
        return self.days[-1]

    @property
    def final_cash(self) -> int:
        return self.final.cash_after

    @property
    def final_lots(self) -> int:
        return self.final.lots_after

    def row(self, index: int) -> TrialDay:
        if index < 0 or index >= len(self.days):
            raise TrialError("交易日序号超出试算范围")
        return self.days[index]


def new_trial_id() -> str:
    return secrets.token_urlsafe(10)


def _parse_day(value: str, label: str = "交易日") -> dt.date:
    text = (value or "").strip()
    if not _DATE_RE.match(text):
        raise TrialError(f"{label}必须为 YYYY-MM-DD，实际为 {value!r}")
    try:
        return dt.date.fromisoformat(text)
    except ValueError as exc:
        raise TrialError(f"{label}无效 {value!r}：{exc}") from exc


def _parse_positive_int(value: str | None, label: str) -> int:
    text = "" if value is None else str(value).strip()
    if not text:
        raise TrialError(f"{label}不能为空")
    if not _INT_RE.match(text) or int(text) < 1:
        raise TrialError(f"{label}必须为正整数，实际为 {value!r}")
    return int(text)


def _parse_nonnegative_int(value: str | None, label: str) -> int:
    text = "" if value is None else str(value).strip()
    if not text:
        raise TrialError(f"{label}不能为空")
    if not _INT_RE.match(text):
        raise TrialError(f"{label}必须为非负整数，实际为 {value!r}")
    return int(text)


def parse_cash(value: str | None) -> int:
    amount = _parse_nonnegative_int(value, "期初现金（分）")
    if amount > MAX_CASH_CENTS:
        raise TrialError(f"期初现金过大（上限 {MAX_CASH_CENTS} 分）")
    return amount


def parse_full_lots(value: str | None) -> int:
    lots = _parse_positive_int(value, "满仓手数")
    if lots > MAX_FULL_LOTS:
        raise TrialError(f"满仓手数过大（上限 {MAX_FULL_LOTS}）")
    return lots


def parse_opening(
    open_price: str | None, lots: str | None, *, label: str = "开盘价量"
) -> Opening:
    """Parse a fork form's mandatory opening price and executable lots.

    Unlike a CSV row (where a blank price can mean "no quote today"), a
    fork always requires a positive price and non-negative executable lots.
    """
    price = _parse_positive_int(open_price, f"{label}：开盘价（分/手）")
    if price > MAX_OPEN_PRICE:
        raise TrialError(
            f"{label}：开盘价过大（上限 {MAX_OPEN_PRICE} 分/手）"
        )
    volume = _parse_nonnegative_int(lots, f"{label}：可成交手数")
    return Opening(price=price, lots=volume)


def parse_trial_day(value: str | None, allowed: Sequence[dt.date]) -> dt.date:
    day = _parse_day(value or "")
    if day not in set(allowed):
        raise TrialError(f"交易日 {day} 不在已载入的行情数据中")
    return day


_TRIAL_SNIFF_SAMPLE = 4096


def _trial_dialect(text: str) -> csv.Dialect:
    try:
        return csv.Sniffer().sniff(text[:_TRIAL_SNIFF_SAMPLE], delimiters=",;\t")
    except csv.Error:
        return csv.excel


def _normalized_headers(fieldnames: Sequence[str]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for name in fieldnames:
        normalized.setdefault((name or "").strip().lower(), name)
    return normalized


def _find_header(normalized: Mapping[str, str], column: str) -> str | None:
    for alias in _ALIASES[column]:
        if alias in normalized:
            return normalized[alias]
    return None


def parse_trial_csv(text: str, allowed_days: Sequence[dt.date]) -> dict[dt.date, Opening]:
    """Parse an opening-price/volume CSV into per-day auction bars.

    The canonical header is ``date,open_price,lots`` (case-insensitive,
    extra columns ignored, ``,``/``;``/tab delimiters tolerated).  Every
    date must be one of the loaded trading days and may appear only once.
    A blank ``open_price`` registers a day with no opening price (no fill);
    a price-bearing row must carry a non-negative integer ``lots``.

    Days absent from the CSV are also treated as having no opening price,
    so they simply do not trade.
    """
    if text is None or not text.strip():
        raise TrialError("开盘价量 CSV 内容为空")
    text = text.lstrip("﻿")
    if len(text) > MAX_UPLOAD_BYTES:
        raise TrialError(f"CSV 过大（上限 {MAX_UPLOAD_BYTES // 1_000_000} MB）")

    dialect = _trial_dialect(text)

    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    if reader.fieldnames is None:
        raise TrialError("开盘价量 CSV 缺少表头")

    normalized = _normalized_headers(reader.fieldnames)
    headers = {
        column: _find_header(normalized, column)
        for column in TRIAL_CSV_COLUMNS
    }
    missing = [column for column, found in headers.items() if found is None]
    if missing:
        raise TrialError(
            "开盘价量 CSV 表头必须包含 date、open_price、lots（缺少："
            + "、".join(missing)
            + "）"
        )

    allowed = set(allowed_days)
    opens: dict[dt.date, Opening] = {}
    for offset, row in enumerate(reader, start=2):
        raw = {
            column: (row.get(headers[column]) or "")
            for column in TRIAL_CSV_COLUMNS
        }
        if all(not value.strip() for value in raw.values()):
            continue
        where = f"第 {offset} 行"
        if not raw["date"].strip():
            raise TrialError(f"{where}: 交易日不能为空")
        day = _parse_day(raw["date"], f"{where}: 交易日")
        if day not in allowed:
            raise TrialError(f"{where}: 交易日 {day} 不在已载入的行情数据中")
        if day in opens:
            raise TrialError(f"{where}: 交易日 {day} 重复出现")

        price_text = raw["open_price"].strip()
        lots_text = raw["lots"].strip()
        if not price_text:
            parsed_lots = (
                _parse_nonnegative_int(lots_text, f"{where}: 可成交手数")
                if lots_text
                else 0
            )
            if parsed_lots:
                raise TrialError(
                    f"{where}: 缺开盘价却给出了可成交手数 {lots_text}，"
                    "该日应留空或填 0"
                )
            opens[day] = Opening(price=None, lots=0)
            continue

        price = _parse_positive_int(price_text, f"{where}: 开盘价（分/手）")
        if price > MAX_OPEN_PRICE:
            raise TrialError(
                f"{where}: 开盘价过大（上限 {MAX_OPEN_PRICE} 分/手）"
            )
        if not lots_text:
            raise TrialError(f"{where}: 有开盘价时必须填写可成交手数")
        lots = _parse_nonnegative_int(lots_text, f"{where}: 可成交手数")
        opens[day] = Opening(price=price, lots=lots)

    if not opens:
        raise TrialError("开盘价量 CSV 没有数据行")
    return opens


def simulate_days(
    dataset: Dataset,
    config: TrialConfig,
    opens: Mapping[dt.date, Opening],
    *,
    start_index: int = 0,
    start_cash: int | None = None,
    start_lots: int | None = None,
) -> list[TrialDay]:
    """Settle opening auctions from ``start_index`` onward.

    A fresh trial uses ``start_index=0`` and the configured initial cash.
    A fork calls this with the source trial's state just before the chosen
    day's open.
    """
    if start_index < 0 or start_index > len(dataset.days):
        raise TrialError("试算起始交易日无效")

    decision = replay(dataset, config.window, STREAM_DECISION)
    cash = config.initial_cash if start_cash is None else start_cash
    lots = 0 if start_lots is None else start_lots
    rows: list[TrialDay] = []

    for index in range(start_index, len(dataset.days)):
        day = dataset.days[index]
        cash_before = cash
        lots_before = lots

        if index == 0:
            target_date: dt.date | None = None
            target_position: bool | None = None
            target_lots = 0
        else:
            target_date = dataset.days[index - 1]
            target_position = decision.days[index - 1].position
            target_lots = config.full_lots if target_position else 0

        opening = opens.get(day)
        difference = target_lots - lots
        side = SIDE_NONE
        traded = 0
        reason: str

        if index == 0:
            reason = "首个交易日无上一交易日目标，维持空仓"
        elif difference == 0:
            reason = "目标与持仓一致，无需调仓"
        elif opening is None or opening.price is None:
            reason = "缺开盘价，当日不成交"
        else:
            price = opening.price
            volume = opening.lots
            if difference > 0:
                need = difference
                cash_cap = cash // price
                traded = min(need, volume, cash_cap)
                side = SIDE_BUY
                if traded:
                    cash -= traded * price
                    lots += traded
                if traded == need:
                    reason = "已按目标成交"
                elif traded == 0:
                    if volume == 0:
                        reason = "当日可成交手数为 0，未成交"
                    elif cash_cap == 0:
                        reason = "现金不足，未成交"
                    else:
                        reason = "可成交额度为 0，未成交"
                else:
                    limits: list[str] = []
                    if cash_cap < need and traded == cash_cap:
                        limits.append("现金")
                    if volume < need and traded == volume:
                        limits.append("可成交额度")
                    reason = "部分成交（" + "、".join(limits or ["约束"]) + "）"
            else:
                need = -difference
                traded = min(need, lots, volume)
                side = SIDE_SELL
                if traded:
                    cash += traded * price
                    lots -= traded
                if traded == need:
                    reason = "已按目标成交"
                elif traded == 0:
                    reason = "当日可成交手数为 0，未成交"
                else:
                    reason = "部分成交（可成交额度）"

        rows.append(
            TrialDay(
                date=day,
                target_date=target_date,
                target_position=target_position,
                target_lots=target_lots,
                lots_before=lots_before,
                cash_before=cash_before,
                opening=opening,
                side=side,
                traded_lots=traded,
                cash_after=cash,
                lots_after=lots,
                remaining_lots=target_lots - lots,
                reason=reason,
            )
        )

    return rows


def build_trial_days(
    dataset: Dataset, config: TrialConfig, opens: Mapping[dt.date, Opening]
) -> list[TrialDay]:
    return simulate_days(dataset, config, opens)


def fork_trial_days(
    dataset: Dataset,
    source: Trial,
    fork_date: dt.date,
    opening: Opening,
) -> tuple[list[TrialDay], dict[dt.date, Opening]]:
    """Copy the source trial before ``fork_date`` and re-settle from it.

    Only ``fork_date``'s opening price/volume change; later days keep the
    source trial's effective bars and are re-settled against the new state.
    """
    if len(source.days) != len(dataset.days):
        raise TrialError("源试算与当前行情数据不匹配")
    index = next(
        (i for i, row in enumerate(source.days) if row.date == fork_date), None
    )
    if index is None:
        raise TrialError(f"交易日 {fork_date} 不在源试算中")

    new_opens = dict(source.opens)
    new_opens[fork_date] = opening
    start_row = source.days[index]

    inherited = [replace(row, inherited=True) for row in source.days[:index]]
    rest = simulate_days(
        dataset,
        source.config,
        new_opens,
        start_index=index,
        start_cash=start_row.cash_before,
        start_lots=start_row.lots_before,
    )
    return inherited + rest, new_opens
