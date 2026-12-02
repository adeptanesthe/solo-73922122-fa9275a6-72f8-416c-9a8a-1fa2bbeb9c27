"""FastAPI application: offline moving-average replay pages."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from fastapi import FastAPI, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from . import __version__
from .core import (
    DECISION_TIME,
    MAX_UPLOAD_BYTES,
    MAX_WINDOW,
    STREAM_DECISION,
    STREAM_DESCRIPTIONS,
    STREAM_FINAL,
    STREAM_LABELS,
    STREAMS,
    DataError,
    Dataset,
    build_dataset_from_csv,
    dataset_to_csv,
    divergence_count,
    find_divergence,
    replay,
)
from .store import store
from .trading import (
    MAX_CASH_CENTS,
    MAX_FULL_LOTS,
    Trial,
    TrialConfig,
    TrialError,
    build_trial_days,
    fork_trial_days,
    new_trial_id,
    parse_cash,
    parse_full_lots,
    parse_opening,
    parse_trial_csv,
)


BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR / "data" / "sample.csv"
DEMO_QUOTES_PATH = BASE_DIR / "data" / "demo_quotes.csv"
DEMO_OPENS_PATH = BASE_DIR / "data" / "demo_opens.csv"
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(title="均线回放对照", version=__version__)

DEFAULT_WINDOW = 5


def _parse_window(raw: str | int | None) -> int:
    if raw is None or str(raw).strip() == "":
        return DEFAULT_WINDOW
    try:
        value = int(str(raw).strip())
    except ValueError:
        raise DataError(f"均线天数必须为整数，实际为 {raw!r}")
    if value < 1 or value > MAX_WINDOW:
        raise DataError(f"均线天数必须在 1 到 {MAX_WINDOW} 之间")
    return value


def _parse_trial_window(raw: str) -> int:
    try:
        return _parse_window(raw)
    except DataError as exc:
        raise TrialError(str(exc)) from None


def _describe_dataset(dataset: Dataset) -> dict:
    versions = dataset.revisions
    return {
        "trading_days": len(dataset.days),
        "records": dataset.record_count,
        "first_day": dataset.first_day,
        "last_day": dataset.last_day,
        "multiple_versions": sum(
            1 for d in dataset.days if len(versions[d]) > 1
        ),
        "late_versions": sum(
            1
            for d in dataset.days
            for r in versions[d]
            if r.published_at.time() > DECISION_TIME
        ),
    }


def _missing_by_stream(dataset: Dataset) -> dict[str, list[dt.date]]:
    result: dict[str, list[dt.date]] = {}
    for stream in STREAMS:
        missing: list[dt.date] = []
        for day in dataset.days:
            as_of = (
                dataset.decision_moment(day)
                if stream == STREAM_DECISION
                else None
            )
            if dataset.resolve(day, as_of) is None:
                missing.append(day)
        result[stream] = missing
    return result


templates.env.filters["fmt_dt"] = lambda v: (
    v.strftime("%Y-%m-%d %H:%M") if v else "—"
)
templates.env.filters["fmt_num"] = lambda v: (
    "—" if v is None else f"{v:.2f}"
)
templates.env.globals.update(
    STREAMS=STREAMS,
    STREAM_DECISION=STREAM_DECISION,
    STREAM_FINAL=STREAM_FINAL,
    STREAM_LABELS=STREAM_LABELS,
    STREAM_DESCRIPTIONS=STREAM_DESCRIPTIONS,
    DEFAULT_WINDOW=DEFAULT_WINDOW,
    MAX_WINDOW=MAX_WINDOW,
    DECISION_TIME=DECISION_TIME.strftime("%H:%M"),
)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "sample_available": SAMPLE_PATH.exists(),
            "demo_available": DEMO_QUOTES_PATH.exists() and DEMO_OPENS_PATH.exists(),
        },
    )


async def _read_upload(upload: UploadFile) -> str:
    content = await upload.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise DataError(f"上传文件过大（上限 {MAX_UPLOAD_BYTES // 1_000_000} MB）")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("gb18030")
        except UnicodeDecodeError:
            raise DataError(
                "无法解码上传文件，请使用 UTF-8 或 GB18030 编码"
            ) from None
    return text


@app.post("/load", response_class=HTMLResponse)
async def load_uploaded(
    request: Request, file: UploadFile | None = None
) -> HTMLResponse:
    if file is None or not file.filename:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "error": "请选择一个 CSV 文件。",
                "sample_available": SAMPLE_PATH.exists(),
            },
            status_code=400,
        )
    try:
        dataset = build_dataset_from_csv(await _read_upload(file))
        session = store.create(dataset, name=file.filename)
    except DataError as exc:
        return templates.TemplateResponse(
            request,
            "index.html",
            {"error": str(exc), "sample_available": SAMPLE_PATH.exists()},
            status_code=400,
        )
    return RedirectResponse(
        url=f"/session/{session.id}/replay?window={DEFAULT_WINDOW}",
        status_code=303,
    )


@app.post("/load-sample")
def load_sample(request: Request) -> HTMLResponse:
    try:
        text = SAMPLE_PATH.read_text(encoding="utf-8")
        dataset = build_dataset_from_csv(text)
    except (OSError, DataError) as exc:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "error": f"内置样例无法载入：{exc}",
                "sample_available": False,
            },
            status_code=500,
        )
    session = store.create(dataset, name="内置样例")
    return RedirectResponse(
        url=f"/session/{session.id}/replay?window={DEFAULT_WINDOW}",
        status_code=303,
    )


@app.post("/load-demo")
def load_demo(request: Request) -> HTMLResponse:
    """Load bundled demo quotes and immediately open a sample trial."""
    try:
        dataset = build_dataset_from_csv(
            DEMO_QUOTES_PATH.read_text(encoding="utf-8")
        )
        opens = parse_trial_csv(
            DEMO_OPENS_PATH.read_text(encoding="utf-8"), dataset.days
        )
    except (OSError, DataError, TrialError) as exc:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "error": f"演示数据无法载入：{exc}",
                "sample_available": SAMPLE_PATH.exists(),
                "demo_available": False,
            },
            status_code=500,
        )
    session = store.create(dataset, name="演示数据")
    config = TrialConfig(window=2, initial_cash=500, full_lots=5)
    trial = Trial(
        id=new_trial_id(),
        name=f"试算 {store.next_trial_number(session)}（演示）",
        config=config,
        opens=opens,
        days=build_trial_days(dataset, config, opens),
    )
    store.add_trial(session, trial)
    return RedirectResponse(
        url=f"/session/{session.id}/trials/{trial.id}?day=0", status_code=303
    )


def _expired(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "expired.html", {}, status_code=404)


def _trial_or_404(
    request: Request, sid: str, trial_id: str
) -> tuple[object, object] | HTMLResponse:
    session = store.get(sid)
    if session is None:
        return _expired(request)
    trial = store.get_trial(session, trial_id)
    if trial is None:
        return templates.TemplateResponse(
            request,
            "expired.html",
            {
                "message": "找不到该试算：它可能已被淘汰（每个数据集仅保留最近 32 条试算）。"
            },
            status_code=404,
        )
    return session, trial


def _parse_day_index(raw: str | None, trial: Trial) -> int:
    if raw is None or str(raw).strip() == "":
        return 0
    try:
        index = int(str(raw).strip())
    except ValueError:
        raise TrialError(f"交易日序号必须为整数，实际为 {raw!r}")
    if index < 0 or index >= len(trial.days):
        raise TrialError(f"交易日序号必须在 0 到 {len(trial.days) - 1} 之间")
    return index


def _parse_fork_date(raw: str, trial: Trial) -> int:
    """Resolve a fork form's trading-date value to a day index."""
    text = (raw or "").strip()
    if not text:
        raise TrialError("请选择要改价量的交易日")
    try:
        day = dt.date.fromisoformat(text)
    except ValueError:
        raise TrialError(f"交易日必须为 YYYY-MM-DD，实际为 {raw!r}") from None
    index = next(
        (i for i, row in enumerate(trial.days) if row.date == day), None
    )
    if index is None:
        raise TrialError(
            f"交易日 {day} 不在该试算的已结算日期中"
        )
    return index


def _trial_context(
    session,
    trial: Trial,
    *,
    day_index: int = 0,
    error: str | None = None,
) -> dict:
    return {
        "session": session,
        "trial": trial,
        "day_index": day_index,
        "selected_day": trial.days[day_index] if trial.days else None,
        "error": error,
        "trial_list": list(session.trials.values()),
        "MAX_CASH_CENTS": MAX_CASH_CENTS,
        "MAX_FULL_LOTS": MAX_FULL_LOTS,
    }


def _render_trial(
    request: Request,
    session,
    trial: Trial,
    *,
    day_index: int = 0,
    error: str | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "trial.html",
        _trial_context(session, trial, day_index=day_index, error=error),
        status_code=status_code,
    )


def _replay_page(
    request: Request,
    session,
    *,
    window_value: int,
    window_error: str | None = None,
) -> HTMLResponse:
    dataset = session.dataset
    left = replay(dataset, window_value, STREAM_DECISION)
    right = replay(dataset, window_value, STREAM_FINAL)
    rows = [
        {"left": a, "right": b, "differs": a.position != b.position}
        for a, b in zip(left.days, right.days)
    ]
    return templates.TemplateResponse(
        request,
        "replay.html",
        {
            "session": session,
            "dataset_info": _describe_dataset(dataset),
            "window": window_value,
            "window_error": window_error,
            "rows": rows,
            "left": left,
            "right": right,
            "divergence_count": divergence_count(left, right),
            "first_divergence": find_divergence(left, right),
            "missing_by_stream": _missing_by_stream(dataset),
            "trials": list(session.trials.values()),
        },
    )


@app.get("/session/{sid}/replay", response_class=HTMLResponse)
def replay_page(
    request: Request, sid: str, window: str | None = None
) -> HTMLResponse:
    session = store.get(sid)
    if session is None:
        return _expired(request)

    window_error: str | None = None
    try:
        window_value = _parse_window(window)
    except DataError as exc:
        window_error = str(exc)
        window_value = DEFAULT_WINDOW
    return _replay_page(
        request, session, window_value=window_value, window_error=window_error
    )



@app.get("/session/{sid}/divergence", response_class=HTMLResponse)
def divergence_page(
    request: Request, sid: str, window: str | None = None
) -> HTMLResponse:
    session = store.get(sid)
    if session is None:
        return _expired(request)

    window_error: str | None = None
    try:
        window_value = _parse_window(window)
    except DataError as exc:
        window_error = str(exc)
        window_value = DEFAULT_WINDOW

    dataset = session.dataset
    left = replay(dataset, window_value, STREAM_DECISION)
    right = replay(dataset, window_value, STREAM_FINAL)
    first = find_divergence(left, right)
    missing = _missing_by_stream(dataset)

    quote_differs = False
    if first is not None:
        lq, rq = first.left.quote, first.right.quote
        if lq is None or rq is None:
            quote_differs = lq is not rq
        else:
            quote_differs = (
                lq.close != rq.close or lq.published_at != rq.published_at
            )

    return templates.TemplateResponse(
        request,
        "divergence.html",
        {
            "session": session,
            "dataset_info": _describe_dataset(dataset),
            "window": window_value,
            "window_error": window_error,
            "first": first,
            "quote_differs": quote_differs,
            "divergence_count": divergence_count(left, right),
            "missing_by_stream": missing,
            "trials": list(session.trials.values()),
        },
    )


@app.get("/session/{sid}/data.csv", response_class=PlainTextResponse)
def download_csv(sid: str):
    session = store.get(sid)
    if session is None:
        return PlainTextResponse("找不到该数据集，请重新导入。", status_code=404)
    return PlainTextResponse(
        dataset_to_csv(session.dataset),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{session.id}.csv"'
        },
    )


@app.exception_handler(DataError)
async def data_error_handler(request: Request, exc: DataError) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "error.html", {"message": str(exc)}, status_code=400
    )


# --------------------------------------------------------------------------
# Opening-auction trials
# --------------------------------------------------------------------------

async def _read_trial_upload(upload: UploadFile) -> str:
    content = await upload.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise TrialError(f"上传文件过大（上限 {MAX_UPLOAD_BYTES // 1_000_000} MB）")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return content.decode("gb18030")
        except UnicodeDecodeError:
            raise TrialError("无法解码上传文件，请使用 UTF-8 或 GB18030 编码") from None


@app.get("/session/{sid}/trials/new", response_class=HTMLResponse)
def trial_new_page(
    request: Request, sid: str, window: str | None = None
) -> HTMLResponse:
    session = store.get(sid)
    if session is None:
        return _expired(request)
    prefill = DEFAULT_WINDOW
    if window is not None and str(window).strip():
        try:
            prefill = _parse_window(window)
        except DataError:
            prefill = DEFAULT_WINDOW
    return templates.TemplateResponse(
        request,
        "trial_new.html",
        {
            "session": session,
            "trials": list(session.trials.values()),
            "error": None,
            "form": {"window": prefill},
            "MAX_CASH_CENTS": MAX_CASH_CENTS,
            "MAX_FULL_LOTS": MAX_FULL_LOTS,
        },
    )


@app.post("/session/{sid}/trials", response_class=HTMLResponse)
async def trial_create(
    request: Request,
    sid: str,
    window: str = Form(DEFAULT_WINDOW),
    initial_cash: str = Form(""),
    full_lots: str = Form(""),
    csv_file: UploadFile | None = None,
) -> HTMLResponse:
    session = store.get(sid)
    if session is None:
        return _expired(request)

    form = {
        "window": window,
        "initial_cash": initial_cash,
        "full_lots": full_lots,
    }

    def fail(message: str) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "trial_new.html",
            {
                "session": session,
                "trials": list(session.trials.values()),
                "error": message,
                "form": form,
                "MAX_CASH_CENTS": MAX_CASH_CENTS,
                "MAX_FULL_LOTS": MAX_FULL_LOTS,
            },
            status_code=400,
        )

    dataset = session.dataset
    try:
        window_value = _parse_trial_window(window)
        cash = parse_cash(initial_cash)
        lots = parse_full_lots(full_lots)
        config = TrialConfig(
            window=window_value, initial_cash=cash, full_lots=lots
        )
        if csv_file is None or not csv_file.filename:
            raise TrialError("请上传开盘价量 CSV（date,open_price,lots）。")
        opens = parse_trial_csv(await _read_trial_upload(csv_file), dataset.days)
        days = build_trial_days(dataset, config, opens)
    except (DataError, TrialError) as exc:
        return fail(str(exc))

    trial = Trial(
        id=new_trial_id(),
        name=f"试算 {store.next_trial_number(session)}",
        config=config,
        opens=opens,
        days=days,
    )
    store.add_trial(session, trial)
    return RedirectResponse(
        url=f"/session/{session.id}/trials/{trial.id}?day=0",
        status_code=303,
    )


@app.get("/session/{sid}/trials/{trial_id}", response_class=HTMLResponse)
def trial_page(
    request: Request,
    sid: str,
    trial_id: str,
    day: str | None = None,
) -> HTMLResponse:
    found = _trial_or_404(request, sid, trial_id)
    if isinstance(found, HTMLResponse):
        return found
    session, trial = found
    try:
        index = _parse_day_index(day, trial)
    except TrialError as exc:
        return _render_trial(request, session, trial, error=str(exc))
    return _render_trial(request, session, trial, day_index=index)


@app.get("/session/{sid}/trials/{trial_id}/fork", response_class=HTMLResponse)
def trial_fork_page(
    request: Request,
    sid: str,
    trial_id: str,
    day: str | None = None,
) -> HTMLResponse:
    found = _trial_or_404(request, sid, trial_id)
    if isinstance(found, HTMLResponse):
        return found
    session, trial = found
    try:
        index = _parse_day_index(day, trial)
    except TrialError as exc:
        return _render_trial(request, session, trial, error=str(exc))

    selected = trial.days[index]
    return templates.TemplateResponse(
        request,
        "trial_fork.html",
        {
            "session": session,
            "trial": trial,
            "selected_day": selected,
            "day_index": index,
            "error": None,
            "form": {
                "open_price": "" if selected.price is None else str(selected.price),
                "lots": (
                    "" if selected.available_lots is None
                    else str(selected.available_lots)
                ),
            },
            "MAX_CASH_CENTS": MAX_CASH_CENTS,
            "MAX_FULL_LOTS": MAX_FULL_LOTS,
        },
    )


@app.post(
    "/session/{sid}/trials/{trial_id}/forks", response_class=HTMLResponse
)
def trial_fork_create(
    request: Request,
    sid: str,
    trial_id: str,
    day: str = Form(""),
    open_price: str = Form(""),
    lots: str = Form(""),
) -> HTMLResponse:
    found = _trial_or_404(request, sid, trial_id)
    if isinstance(found, HTMLResponse):
        return found
    session, source = found

    form = {"open_price": open_price, "lots": lots}
    try:
        index = _parse_fork_date(day, source)
    except TrialError as exc:
        return _render_trial(
            request,
            session,
            source,
            error=f"新试算未创建：{exc}",
            status_code=400,
        )

    selected = source.days[index]

    def fail(message: str, status_code: int = 400) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "trial_fork.html",
            {
                "session": session,
                "trial": source,
                "selected_day": selected,
                "day_index": index,
                "error": message,
                "form": form,
                "MAX_CASH_CENTS": MAX_CASH_CENTS,
                "MAX_FULL_LOTS": MAX_FULL_LOTS,
            },
            status_code=status_code,
        )

    try:
        opening = parse_opening(open_price, lots, label=selected.date.isoformat())
        days, opens = fork_trial_days(
            session.dataset, source, selected.date, opening
        )
    except (DataError, TrialError) as exc:
        return fail(str(exc))

    trial = Trial(
        id=new_trial_id(),
        name=f"试算 {store.next_trial_number(session)}（自 {selected.date} 改价量）",
        config=source.config,
        opens=opens,
        days=days,
        origin="fork",
        source_id=source.id,
        fork_date=selected.date,
    )
    store.add_trial(session, trial)
    return RedirectResponse(
        url=f"/session/{session.id}/trials/{trial.id}?day={index}",
        status_code=303,
    )

