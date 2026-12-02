"""Market-data parsing, revision resolution and moving-average replay.

Data model
----------
A market dataset is a list of *revisions*. Every revision is one published
version of one trading day's closing price::

    {"date": "2026-01-05", "published_at": "2026-01-05 16:05:00", "close": 100}

``date`` is the trading day; ``published_at`` is the moment the revision
became available. Both are local wall-clock values in the same time zone
(naive, i.e. no UTC offset in the file). All arithmetic below therefore uses
plain ``datetime``/``date`` comparisons and never mixes time zones.

Two quote streams are compared:

``decision``
    Point-in-time snapshot taken at each trading day's 16:30 decision.
    Every quote used by that decision -- today's close *and* the closes of
    the previous N trading days -- resolves to the last revision published
    at or before 16:30 of the day being decided. A revision published after
    that cut-off on day D is invisible to D's decision, but is visible to
    D+1's decision (including D+1's look-back window).

``final``
    Hindsight quotes: each day resolves to its final (last published)
    revision regardless of publication time.

A trading day for which a stream cannot resolve a quote is *missing* for
that stream. Missing quotes never fabricate a price: the replay carries the
previous position of that stream forward, and positions start flat.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
from dataclasses import dataclass, field
from typing import Sequence

DECISION_TIME = dt.time(16, 30)

STREAM_DECISION = "decision"
STREAM_FINAL = "final"
STREAMS = (STREAM_DECISION, STREAM_FINAL)

STREAM_LABELS = {
    STREAM_DECISION: "16:30 决策",
    STREAM_FINAL: "最终修订价",
}
STREAM_DESCRIPTIONS = {
    STREAM_DECISION: "16:30 时点可见的最后一版报价（当日与回看窗口同口径）",
    STREAM_FINAL: "每个交易日最后一次修订后的价格",
}

CSV_COLUMNS = ("date", "published_at", "close")
MAX_WINDOW = 500
MAX_UPLOAD_BYTES = 4_000_000

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?$")


class DataError(ValueError):
    """Raised for malformed market-data input."""


@dataclass(frozen=True)
class Record:
    date: dt.date
    published_at: dt.datetime
    close: int
    seq: int = 0

    @property
    def published_time(self) -> dt.time:
        return self.published_at.time()


@dataclass(frozen=True)
class Quote:
    """A resolved price version: the price and when it was published."""

    close: int
    published_at: dt.datetime


@dataclass(frozen=True)
class WindowEntry:
    date: dt.date
    quote: Quote | None

    @property
    def missing(self) -> bool:
        return self.quote is None


@dataclass(frozen=True)
class DayResult:
    date: dt.date
    quote: Quote | None
    window: tuple[WindowEntry, ...]
    average: float | None
    position: bool
    carried: bool
    missing_dates: tuple[dt.date, ...]


@dataclass
class ReplayResult:
    stream: str
    window: int
    days: list[DayResult] = field(default_factory=list)

    @property
    def dates(self) -> list[dt.date]:
        return [d.date for d in self.days]

    @property
    def positions(self) -> list[bool]:
        return [d.position for d in self.days]

    @property
    def missing_dates(self) -> list[dt.date]:
        return [d.date for d in self.days if d.quote is None]


@dataclass(frozen=True)
class Divergence:
    index: int
    date: dt.date
    left: DayResult
    right: DayResult


@dataclass
class Dataset:
    days: list[dt.date]
    revisions: dict[dt.date, list[Record]]

    @property
    def first_day(self) -> dt.date:
        return self.days[0]

    @property
    def last_day(self) -> dt.date:
        return self.days[-1]

    @property
    def record_count(self) -> int:
        return sum(len(rows) for rows in self.revisions.values())

    def decision_moment(self, day: dt.date) -> dt.datetime:
        return dt.datetime.combine(day, DECISION_TIME)

    def resolve(self, day: dt.date, as_of: dt.datetime | None) -> Quote | None:
        """Last revision of ``day`` published at or before ``as_of``.

        ``as_of=None`` means "no cut-off": return the final revision.
        """
        rows = self.revisions.get(day)
        if not rows:
            return None
        if as_of is None:
            chosen = rows[-1]
        else:
            chosen = None
            for row in rows:
                if row.published_at <= as_of:
                    chosen = row
                else:
                    break
            if chosen is None:
                return None
        return Quote(close=chosen.close, published_at=chosen.published_at)


def _parse_date(value: str, where: str) -> dt.date:
    text = value.strip()
    if not _DATE_RE.match(text):
        raise DataError(f"{where}: 交易日必须为 YYYY-MM-DD，实际为 {value!r}")
    try:
        return dt.date.fromisoformat(text)
    except ValueError as exc:
        raise DataError(f"{where}: 交易日无效 {value!r}：{exc}") from exc


def _parse_datetime(value: str, where: str) -> dt.datetime:
    text = value.strip()
    if not _DATETIME_RE.match(text):
        raise DataError(
            f"{where}: 发布时间必须为 'YYYY-MM-DD HH:MM[:SS]'（不带时区偏移），"
            f"实际为 {value!r}"
        )
    try:
        return dt.datetime.fromisoformat(text.replace(" ", "T", 1))
    except ValueError as exc:
        raise DataError(f"{where}: 发布时间无效 {value!r}：{exc}") from exc


def _parse_close(value: str, where: str) -> int:
    text = value.strip()
    if not text:
        raise DataError(f"{where}: 收盘价为空")
    try:
        number = float(text)
    except ValueError:
        raise DataError(f"{where}: 收盘价必须为整数，实际为 {value!r}") from None
    if not number.is_integer():
        raise DataError(f"{where}: 收盘价必须为整数，实际为 {value!r}")
    return int(number)


def parse_records(text: str) -> list[Record]:
    """Parse a CSV payload into validated revisions.

    Required columns are ``date``, ``published_at`` and ``close``
    (case-insensitive, surrounding whitespace allowed). Extra columns are
    ignored and blank lines skipped. The delimiter is detected from ``,``,
    ``;`` or tab.
    """
    if text is None or not text.strip():
        raise DataError("CSV 内容为空")
    text = text.lstrip("﻿")
    if len(text) > MAX_UPLOAD_BYTES:
        raise DataError(f"CSV 过大（上限 {MAX_UPLOAD_BYTES // 1_000_000} MB）")

    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel

    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    if reader.fieldnames is None:
        raise DataError("CSV 缺少表头")

    normalized: dict[str, str] = {}
    for name in reader.fieldnames:
        normalized.setdefault((name or "").strip().lower(), name)
    missing = [c for c in CSV_COLUMNS if c not in normalized]
    if missing:
        raise DataError(
            "CSV 表头必须包含 date、published_at、close（缺少："
            + "、".join(missing) + "）"
        )

    records: list[Record] = []
    for offset, row in enumerate(reader, start=2):
        values = {key: (row.get(normalized[key]) or "") for key in CSV_COLUMNS}
        if all(not v.strip() for v in values.values()):
            continue
        where = f"第 {offset} 行"
        day = _parse_date(values["date"], where)
        published = _parse_datetime(values["published_at"], where)
        close = _parse_close(values["close"], where)
        if published.date() < day:
            raise DataError(
                f"{where}: 发布时间 {published} 早于交易日 {day}，"
                "该版本不可能在该日收盘后发布"
            )
        records.append(
            Record(
                date=day, published_at=published, close=close, seq=len(records)
            )
        )

    if not records:
        raise DataError("CSV 没有数据行")
    return records


def build_dataset(records: Sequence[Record]) -> Dataset:
    """Group revisions per trading day, ordered by publication time.

    On an exact publication-time tie the later row in the input wins
    (stable sort by time, then input order).
    """
    if not records:
        raise DataError("没有可回放的行情记录")
    grouped: dict[dt.date, list[Record]] = {}
    ordered = sorted(records, key=lambda r: (r.published_at, r.seq))
    for record in ordered:
        grouped.setdefault(record.date, []).append(record)
    return Dataset(days=sorted(grouped), revisions=grouped)


def build_dataset_from_csv(text: str) -> Dataset:
    return build_dataset(parse_records(text))


def _average(values: Sequence[int]) -> float:
    return sum(values) / len(values)


def replay(dataset: Dataset, window: int, stream: str) -> ReplayResult:
    """Replay a moving-average position series.

    For every trading day ``t`` in the dataset:

    * the day's quote is the last version visible for that stream;
    * the reference average is the simple mean of the quotes of the
      previous ``window`` trading days (today excluded), each resolved
      under the *same* visibility rule (for the decision stream: as of
      ``t`` 16:30);
    * hold (long) when the day's quote is strictly above that average,
      otherwise stay flat;
    * when today's quote is missing, when any previous-window quote is
      missing, or when fewer than ``window`` previous trading days exist,
      no signal is computed and the previous position is carried forward.

    Positions start flat before the first resolvable signal.
    """
    if stream not in STREAMS:
        raise DataError(f"未知报价流：{stream!r}")
    if isinstance(window, bool) or not isinstance(window, int):
        raise DataError("均线天数必须为整数")
    if window < 1 or window > MAX_WINDOW:
        raise DataError(f"均线天数必须在 1 到 {MAX_WINDOW} 之间")

    result = ReplayResult(stream=stream, window=window)
    position = False

    for index, day in enumerate(dataset.days):
        as_of = dataset.decision_moment(day) if stream == STREAM_DECISION else None
        quote = dataset.resolve(day, as_of)

        previous_days = dataset.days[max(0, index - window):index]
        window_entries: list[WindowEntry] = []
        window_quotes: list[int] = []
        window_complete = len(previous_days) == window
        for prior_day in previous_days:
            prior_quote = dataset.resolve(prior_day, as_of)
            window_entries.append(WindowEntry(date=prior_day, quote=prior_quote))
            if prior_quote is None:
                window_complete = False
            else:
                window_quotes.append(prior_quote.close)

        missing_dates: list[dt.date] = []
        if quote is None:
            missing_dates.append(day)
        missing_dates.extend(
            entry.date for entry in window_entries if entry.missing
        )

        average: float | None = None
        if quote is None or not window_complete:
            carried = True
            new_position = position
        else:
            average = _average(window_quotes)
            new_position = quote.close > average
            carried = False

        result.days.append(
            DayResult(
                date=day,
                quote=quote,
                window=tuple(window_entries),
                average=average,
                position=new_position,
                carried=carried,
                missing_dates=tuple(missing_dates),
            )
        )
        position = new_position

    return result


def find_divergence(left: ReplayResult, right: ReplayResult) -> Divergence | None:
    for index, (a, b) in enumerate(zip(left.days, right.days)):
        if a.position != b.position:
            return Divergence(index=index, date=a.date, left=a, right=b)
    return None


def divergence_count(left: ReplayResult, right: ReplayResult) -> int:
    return sum(
        1 for a, b in zip(left.days, right.days) if a.position != b.position
    )


def dataset_to_csv(dataset: Dataset) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for day in dataset.days:
        for record in dataset.revisions[day]:
            writer.writerow(
                [
                    record.date.isoformat(),
                    record.published_at.strftime("%Y-%m-%d %H:%M:%S"),
                    record.close,
                ]
            )
    return buffer.getvalue()
