"""End-to-end replay of the two required scenarios plus UI smoke checks.

Run from the repository root::

    python3 scripts/run_scenarios.py

It replays ``examples/late_quote.csv`` (报价迟到) and
``examples/post_decision_revision.csv`` (决策后改价) with N=2 and prints
the per-day position table for both quote streams, then asserts the
hand-computed expectations. It also drives the FastAPI app in-process via
Starlette's TestClient: load a file, re-replay the same session with
another window, and open the first-divergence page.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.core import (  # noqa: E402
    STREAM_DECISION,
    STREAM_FINAL,
    build_dataset_from_csv,
    divergence_count,
    find_divergence,
    replay,
)
from app.store import store  # noqa: E402
from app.web import app  # noqa: E402


def show(dataset, window: int, title: str) -> tuple[list[bool], list[bool]]:
    left = replay(dataset, window, STREAM_DECISION)
    right = replay(dataset, window, STREAM_FINAL)
    print(f"\n=== {title} (N={window}) ===")
    print(
        f"{'交易日':<12}{'16:30价':>8}{'发布':>7}{'均价':>8}{'仓位':>6}"
        f"   {'最终价':>7}{'发布':>7}{'均价':>8}{'仓位':>6}"
    )
    for a, b in zip(left.days, right.days):
        def cell(day):
            price = str(day.quote.close) if day.quote else "缺价"
            published = day.quote.published_at.strftime("%H:%M") if day.quote else "—"
            average = f"{day.average:.2f}" if day.average is not None else "—"
            position = "持有" if day.position else "空仓"
            if day.carried:
                position += "*"
            return price, published, average, position

        lc = cell(a)
        rc = cell(b)
        print(
            f"{a.date!s:<12}{lc[0]:>8}{lc[1]:>7}{lc[2]:>8}{lc[3]:>6}"
            f"   {rc[0]:>7}{rc[1]:>7}{rc[2]:>8}{rc[3]:>6}"
        )
    first = find_divergence(left, right)
    print(
        f"仓位分歧天数={divergence_count(left, right)}，"
        f"首次分歧={'无' if first is None else first.date}"
        f"（* 表示沿用上次仓位）"
    )
    return left.positions, right.positions


def check(name: str, actual, expected):
    status = "PASS" if actual == expected else "FAIL"
    print(f"[{status}] {name}: {actual}")
    if actual != expected:
        raise SystemExit(
            f"scenario assertion failed: {name}: {actual!r} != {expected!r}"
        )


def main() -> int:
    store.clear()

    late = build_dataset_from_csv((ROOT / "examples/late_quote.csv").read_text())
    late_left, late_right = show(late, 2, "场景 A：报价迟到（D3 于 17:30 才有首版）")
    check("A 16:30 决策仓位", late_left, [False, False, False, False, False, True, True])
    check("A 最终修订价仓位", late_right, [False, False, True, False, False, True, True])

    revised = build_dataset_from_csv(
        (ROOT / "examples/post_decision_revision.csv").read_text()
    )
    rev_left, rev_right = show(revised, 2, "场景 B：决策后改价（D6 于 18:00 下调）")
    check("B 16:30 决策仓位", rev_left, [False, False, False, True, True, True, True, True])
    check("B 最终修订价仓位", rev_right, [False, False, False, True, True, False, True, True])

    client = TestClient(app)

    # Load A over HTTP, then re-replay the same session with other windows.
    with open(ROOT / "examples/late_quote.csv", "rb") as handle:
        response = client.post(
            "/load",
            files={"file": ("late_quote.csv", handle, "text/csv")},
            follow_redirects=False,
        )
    check("A 上传返回 303", response.status_code, 303)
    sid = re.search(r"/session/([^/]+)/", response.headers["location"]).group(1)
    page = client.get(f"/session/{sid}/replay", params={"window": 2})
    check("A 回放页 200", page.status_code, 200)
    check("A 页面显示首次分歧日", "首次仓位分歧：2026-03-04" in page.text, True)
    page5 = client.get(f"/session/{sid}/replay", params={"window": 5})
    check("A 同数据集换 N=5 仍可用", page5.status_code, 200)
    div = client.get(f"/session/{sid}/divergence", params={"window": 2})
    check("A 分歧页显示缺价原因", "该日在 16:30 时点尚无可用的已发布版本。" in div.text, True)

    # Load B and confirm both quote versions are shown on the divergence page.
    with open(ROOT / "examples/post_decision_revision.csv", "rb") as handle:
        response = client.post(
            "/load",
            files={"file": ("post_decision_revision.csv", handle, "text/csv")},
            follow_redirects=False,
        )
    sid_b = re.search(r"/session/([^/]+)/", response.headers["location"]).group(1)
    div_b = client.get(f"/session/{sid_b}/divergence", params={"window": 2})
    check("B 分歧日", "2026-03-09：两套回放的目标仓位首次不同" in div_b.text, True)
    check(
        "B 分歧页含 16:30 版 106",
        "16:30 时点可见的最后一版为 106" in div_b.text,
        True,
    )
    check(
        "B 分歧页含最终版 96（18:00）",
        "当日最终版本为 96" in div_b.text,
        True,
    )

    check("健康检查", client.get("/healthz").status_code, 200)
    print("\nALL SCENARIO CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
