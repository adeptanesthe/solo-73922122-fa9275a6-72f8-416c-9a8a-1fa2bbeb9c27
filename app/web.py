"""FastAPI application: offline moving-average replay pages."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile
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

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR / "data" / "sample.csv"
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
        request, "index.html", {"sample_available": SAMPLE_PATH.exists()}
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


def _expired(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "expired.html", {}, status_code=404)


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

    dataset = session.dataset
    left = replay(dataset, window_value, STREAM_DECISION)
    right = replay(dataset, window_value, STREAM_FINAL)
    rows = [
        {"left": a, "right": b, "differs": a.position != b.position}
        for a, b in zip(left.days, right.days)
    ]
    missing = _missing_by_stream(dataset)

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
            "missing_by_stream": missing,
        },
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
