"""tests/test_gate_default_date_probe.py — 三闸默认日期口径探针（q-666）

守三件事：
1. 交易日下午 16:00 之后（周五 18:00）三闸口径一致 → rc=0；
2. 非交易日（周六 10:00）与零点后（周一 00:30）三闸各判一天 → rc=1 并列出分歧；
3. 「本地今天」跟着机器时区漂：同一时刻换 --local-tz 会改变 selection 那一闸的日期。

全部用注入时刻 + 显式 --local-tz，不读真实时钟、不碰台账。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "gate_default_date_probe_under_test",
    ROOT / "scripts" / "gate_default_date_probe.py",
)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)

SH = timezone(timedelta(hours=8))
UTC8 = "+08:00"


def _defaults(now_iso: str, local_tz: str = UTC8) -> dict:
    now = datetime.fromisoformat(now_iso)
    return probe.resolve_defaults(now, probe.parse_local_tz(local_tz))


def test_friday_1800_all_consistent():
    """周五 18:00：上海今天=周五，最近已收盘=周五，本地今天=周五 → rc=0。"""
    r = _defaults("2026-12-04T18:00+08:00")
    assert r["dates"][probe.GATE] == "2026-12-04"
    assert r["dates"][probe.CHAIN] == "2026-12-04"
    assert r["dates"][probe.SELECTION] == "2026-12-04"
    assert r["consistent"] is True
    assert probe.main(["--now", "2026-12-04T18:00+08:00", "--local-tz", UTC8]) == 0


def test_saturday_1000_three_gates_split():
    """周六 10:00：gate/selection 判周六，check_forward_chain 回退到周五 → rc=1。"""
    r = _defaults("2026-12-05T10:00+08:00")
    assert r["dates"][probe.GATE] == "2026-12-05"
    assert r["dates"][probe.SELECTION] == "2026-12-05"
    assert r["dates"][probe.CHAIN] == "2026-12-04"
    assert r["consistent"] is False
    # 分歧按日期分组：12-05 两个闸，12-04 一个闸
    groups = {g["date"]: g["gates"] for g in r["groups"]}
    assert groups == {
        "2026-12-05": [probe.GATE, probe.SELECTION],
        "2026-12-04": [probe.CHAIN],
    }
    assert probe.main(["--now", "2026-12-05T10:00+08:00", "--local-tz", UTC8]) == 1


def test_monday_0030_after_midnight_skips_weekend():
    """周一 00:30（16:00 前）：gate/selection 判周一，check 跳回上一个周五 → rc=1。"""
    r = _defaults("2026-12-07T00:30+08:00")
    assert r["dates"][probe.GATE] == "2026-12-07"
    assert r["dates"][probe.SELECTION] == "2026-12-07"
    assert r["dates"][probe.CHAIN] == "2026-12-04"  # 周末回退，不是周日
    assert r["consistent"] is False
    assert probe.main(["--now", "2026-12-07T00:30+08:00", "--local-tz", UTC8]) == 1


def test_local_tz_shifts_selection_gate():
    """同一时刻，把「本地时区」从 +08 换成 -05，本地今天会从前一天算起。"""
    r = _defaults("2026-12-05T10:00+08:00", local_tz="-05:00")
    # 2026-12-05T10:00+08:00 = 2026-12-05T02:00Z = 2026-12-04T21:00-05:00
    assert r["dates"][probe.SELECTION] == "2026-12-04"
    assert r["dates"][probe.GATE] == "2026-12-05"  # gate 固定上海，不受影响
    assert r["consistent"] is False


def test_naive_now_is_shanghai():
    """不带偏移的 --now 按 +08 解释：周六 10:00 与带 +08:00 结果相同。"""
    r_plain = _defaults("2026-12-05T10:00")
    r_tz = _defaults("2026-12-05T10:00+08:00")
    assert r_plain["dates"] == r_tz["dates"]
    assert r_plain["dates"][probe.CHAIN] == "2026-12-04"


def test_json_output_is_parseable(capsys):
    rc = probe.main(["--now", "2026-12-05T10:00+08:00", "--local-tz", UTC8, "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["consistent"] is False
    assert rc == 1
    assert out["dates"] == {
        probe.GATE: "2026-12-05",
        probe.CHAIN: "2026-12-04",
        probe.SELECTION: "2026-12-05",
    }
