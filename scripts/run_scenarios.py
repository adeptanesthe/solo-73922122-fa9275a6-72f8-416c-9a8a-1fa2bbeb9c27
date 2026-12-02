"""End-to-end replay of the required scenarios plus UI smoke checks.

Run from the repository root::

    python3 scripts/run_scenarios.py

It replays ``examples/late_quote.csv`` (报价迟到) and
``examples/post_decision_revision.csv`` (决策后改价) with N=2 and prints
the per-day position table for both quote streams, then asserts the
hand-computed expectations.

It then drives the opening-auction trial pages through the FastAPI app in
process: load data over HTTP, create a trial, fork it on a chosen day,
and re-fork an already forked trial.  ``examples/reversal.csv`` with
``examples/reversal_opens.csv`` is used for the partial-fill-then-reversal
scenario, and ``examples/opening_prices.csv`` for the fork scenario.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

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
from app.trading import (  # noqa: E402
    Opening,
    Trial,
    TrialConfig,
    build_trial_days,
    fork_trial_days,
    parse_trial_csv,
)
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


def show_trial(dataset, config, opens, title):
    days = build_trial_days(dataset, config, opens)
    print(f"\n=== {title} ===")
    print(
        f"{'交易日':<12}{'目标手':>7}{'开盘前':>7}{'开盘价':>8}{'可成交':>7}"
        f"{'成交':>6}{'剩余':>6}{'现金':>8}{'持仓':>6}  备注"
    )
    for row in days:
        trade = (
            "—"
            if not row.traded_lots
            else f"{row.side[:1]}{row.traded_lots}"
        )
        print(
            f"{row.date!s:<12}{row.target_lots:>7}{row.lots_before:>7}"
            f"{(row.price if row.price is not None else '缺价'):>8}"
            f"{(row.available_lots if row.available_lots is not None else '—'):>7}"
            f"{trade:>6}{row.remaining_lots:>6}{row.cash_after:>8}"
            f"{row.lots_after:>6}  {row.reason}"
        )
    return days


def trial_numbers(days):
    return [
        (row.date.isoformat(), row.traded_lots, row.lots_after, row.cash_after)
        for row in days
    ]


def load_over_http(client, path):
    with open(path, "rb") as handle:
        response = client.post(
            "/load",
            files={"file": (Path(path).name, handle, "text/csv")},
            follow_redirects=False,
        )
    check(f"{Path(path).name} 上传返回 303", response.status_code, 303)
    return re.search(
        r"/session/([^/]+)/", response.headers["location"]
    ).group(1)


def create_trial_over_http(client, sid, *, window, cash, lots, csv_path):
    with open(csv_path, "rb") as handle:
        response = client.post(
            f"/session/{sid}/trials",
            data={
                "window": str(window),
                "initial_cash": str(cash),
                "full_lots": str(lots),
            },
            files={"csv_file": (Path(csv_path).name, handle, "text/csv")},
            follow_redirects=False,
        )
    check("创建试算返回 303", response.status_code, 303)
    location = urlsplit(response.headers["location"])
    return location.path.rsplit("/", 1)[-1]


def fork_over_http(client, sid, trial_id, day, price, lots):
    response = client.post(
        f"/session/{sid}/trials/{trial_id}/forks",
        data={"day": day.isoformat(), "open_price": str(price), "lots": str(lots)},
        follow_redirects=False,
    )
    check("改价量另开试算返回 303", response.status_code, 303)
    return urlsplit(response.headers["location"]).path.rsplit("/", 1)[-1]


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

    # ------------------------------------------------------------------
    # 场景 C：开盘成交试算 — 部分成交后信号反转，再从已有试算改价量续算
    # ------------------------------------------------------------------
    reversal = build_dataset_from_csv((ROOT / "examples/reversal.csv").read_text())
    reversal_opens = parse_trial_csv(
        (ROOT / "examples/reversal_opens.csv").read_text(), reversal.days
    )
    cfg = TrialConfig(window=1, initial_cash=1000, full_lots=5)
    base_days = show_trial(
        reversal,
        cfg,
        reversal_opens,
        "场景 C：N=1、期初现金 1000 分、满仓 5 手（开盘价均为 100）",
    )
    check(
        "C 逐日成交/持仓/现金",
        trial_numbers(base_days),
        [
            ("2026-03-02", 0, 0, 1000),
            ("2026-03-03", 0, 0, 1000),
            ("2026-03-04", 0, 0, 1000),
            ("2026-03-05", 2, 2, 800),
            ("2026-03-06", 2, 0, 1000),
            ("2026-03-09", 1, 1, 900),
        ],
    )
    check(
        "C D5 部分成交原因",
        base_days[3].reason,
        "部分成交（可成交额度）",
    )
    check(
        "C D4 目标沿用与 D6 剩余差额",
        (base_days[5].target_lots, base_days[5].remaining_lots),
        (5, 4),
    )

    # Fork the base trial on D5: only that day's price/volume change.
    base_trial = Trial("base", "base", cfg, reversal_opens, base_days)
    fork_days, fork_opens = fork_trial_days(
        reversal, base_trial, reversal.days[3], Opening(150, 1)
    )
    print("\n=== 场景 C2：在 D5 改价 150 分、可成交 1 手，另开试算 ===")
    for row in fork_days:
        print(
            f"{row.date} 目标={row.target_lots} 开盘前={row.lots_before} "
            f"成交={row.side}:{row.traded_lots} 现金={row.cash_after} "
            f"持仓={row.lots_after} 剩余={row.remaining_lots}"
            f"{' [沿用源试算]' if row.inherited else ''}"
        )
    check(
        "C2 D5 改价量后成交 1 手、剩余 4 手",
        (fork_days[3].traded_lots, fork_days[3].lots_after,
         fork_days[3].remaining_lots, fork_days[3].cash_after),
        (1, 1, 4, 850),
    )
    check(
        "C2 D6 反转为空仓，卖出实际持有的 1 手",
        (fork_days[4].traded_lots, fork_days[4].side,
         fork_days[4].lots_after, fork_days[4].cash_after),
        (1, "sell", 0, 950),
    )
    check(
        "C2 D7 重新买入仅 1 手",
        (fork_days[5].traded_lots, fork_days[5].lots_after,
         fork_days[5].remaining_lots),
        (1, 1, 4),
    )
    check("C2 改价日之前全部沿用", [r.inherited for r in fork_days[:3]], [True] * 3)

    # Fork the fork on D7, changing only D7's price/volume again.
    fork_trial = Trial("fork", "fork", cfg, fork_opens, fork_days)
    fork2_days, _ = fork_trial_days(
        reversal, fork_trial, reversal.days[5], Opening(100, 10)
    )
    check(
        "C3 从已有试算再改价量：D7 按新额度一次买满 5 手",
        (fork2_days[5].traded_lots, fork2_days[5].lots_after,
         fork2_days[5].remaining_lots, fork2_days[5].cash_after),
        (5, 5, 0, 450),
    )
    check("C3 再改价前一日沿用", fork2_days[4].inherited, True)

    # HTTP end-to-end: create, view any day, fork, re-fork, reject bad input.
    sid_c = load_over_http(client, ROOT / "examples/reversal.csv")
    trial_c = create_trial_over_http(
        client,
        sid_c,
        window=1,
        cash=1000,
        lots=5,
        csv_path=ROOT / "examples/reversal_opens.csv",
    )
    page = client.get(f"/session/{sid_c}/trials/{trial_c}", params={"day": 3})
    check("C 试算页可跳到 D5", page.status_code, 200)
    check("C 试算页显示剩余调仓手数", "剩余调仓手数" in page.text, True)
    check("C 试算页显示部分成交", "部分成交（可成交额度）" in page.text, True)
    fork_page = client.get(f"/session/{sid_c}/trials/{trial_c}/fork", params={"day": 3})
    check("C 改价量表单页可打开", fork_page.status_code, 200)

    day5 = reversal.days[3]
    child = fork_over_http(client, sid_c, trial_c, day5, 150, 1)
    check("C 另开试算已创建", child != trial_c, True)
    grandchild = fork_over_http(client, sid_c, child, reversal.days[5], 100, 10)
    check("C 从已有试算继续改价量", grandchild != child, True)
    check("C 会话内保留三条试算", len(store.get(sid_c).trials), 3)

    bad = client.post(
        f"/session/{sid_c}/trials/{trial_c}/forks",
        data={"day": day5.isoformat(), "open_price": "0", "lots": "4"},
        follow_redirects=False,
    )
    check("C 无效价量拒绝创建", bad.status_code, 400)
    check("C 无效价量提示", "正整数" in bad.text, True)
    check(
        "C 原试算仍可查",
        client.get(f"/session/{sid_c}/trials/{trial_c}").status_code, 200,
    )
    check("C 无效创建后仍为三条试算", len(store.get(sid_c).trials), 3)

    # ------------------------------------------------------------------
    # 场景 D：随附演示数据（post_decision_revision + opening_prices）
    # ------------------------------------------------------------------
    demo = build_dataset_from_csv(
        (ROOT / "examples/post_decision_revision.csv").read_text()
    )
    demo_opens = parse_trial_csv(
        (ROOT / "examples/opening_prices.csv").read_text(), demo.days
    )
    demo_cfg = TrialConfig(window=2, initial_cash=500, full_lots=5)
    demo_days = show_trial(
        demo,
        demo_cfg,
        demo_opens,
        "场景 D：演示数据 N=2、期初 500 分、满仓 5 手",
    )
    check(
        "D 逐日成交/持仓/现金",
        trial_numbers(demo_days),
        [
            ("2026-03-02", 0, 0, 500),
            ("2026-03-03", 0, 0, 500),
            ("2026-03-04", 0, 0, 500),
            ("2026-03-05", 0, 0, 500),
            ("2026-03-06", 3, 3, 206),
            ("2026-03-09", 2, 5, 12),
            ("2026-03-10", 0, 5, 12),
            ("2026-03-11", 0, 5, 12),
        ],
    )
    check("D 缺开盘价当日不成交", demo_days[2].price, None)
    check("D 首次部分成交", demo_days[4].reason, "部分成交（可成交额度）")

    check("健康检查", client.get("/healthz").status_code, 200)
    print("\nALL SCENARIO CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
