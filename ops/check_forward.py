"""ops/check_forward.py — forward ledger 断更检测（q-094）

只回答一件事：**真实的 forward 快照最近一次是哪天，到今天为止漏了几天。**

为什么要单独一个探针：`reports/forward_score_*.md` 看起来每天在生成，但那只是"重算了已有快照"；
台账里没有新快照，报表照样出。所以断更必须在**快照日期序列**上判，不能看报表 mtime。

口径（q-358 起只认一个来源：`pipeline.forward_ledger.forward_eligible`）：
- 只认 `record_type=daily_forecast_snapshot` 且**真实前瞻**的记录：`backfill=0` 且
  `predicted_at` 不晚于 `trade_date`（隔天补跑即使把 backfill 写成 0 也不算新观测）。
  以前这里只挡 `backfill` 标记，12-04 那条 `backfill=0 / predicted_at=12-05T21:53` 的
  记录会被当成"最近快照"从而判 OK，与 `check_ledger` / `forward_e2e_audit` 的结论相反。
- 交易日历直接取本地行情某只票的 `date` 列（默认 `data/00/000001.csv`），不联网、不猜节假日。
- `as_of` 默认今天；超过交易日历最后一天时按最后一天算（周末/节假日不算断更）。
- 断更 > 2 交易日 → 退出码 1 并打印缺的日期；0 条快照 → 2（无法判定，不是"健康"）。

只读：不写台账、不改报表。`--verify` 额外验收当日快照的字段与条数（q-142），
不加这个开关时行为与 q-094 的断更判定完全一致。

q-578 起 `--verify` 再核一条 `input_summary.point_in_time_complete`：归档不是自报 True
（False/None/非 bool）→ FAIL，明确写明实测值。理由：pit=False 说明选股输入不完整（缺
数据/用错日期），这种归档本身就不够格当"合格前瞻"，断更与字段齐全都拦不住它。

`--chain`（q-322）把 22:20 复核要问的三件事收进一条命令：环境五项（`scripts/forward_preflight.py`
的判据，本文件只调用不重写）+ 台账断更 + 可选当日快照验收。以前是三个命令三份退出码，
人得自己对着看；现在同一次 as_of、同一张表、一个退出码。判据一个字没改。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:   # --chain 要 import scripts.forward_preflight（判据不复制一份）
    sys.path.insert(0, str(ROOT))

# q-358：真实前瞻口径唯一来源。以脚本方式运行时 sys.path[0] 是 ops/ 本身，
# `import queue` 会被 ops/queue.py 顶掉、连锁把 pipeline（进程池）的导入弄崩
# （check_ledger.py 踩过同一个坑），所以先把 ops/ 从搜索路径里摘掉再导。
_script_dir = ROOT / "ops"
sys.path[:] = [p for p in sys.path
               if not (p and os.path.normcase(os.path.abspath(p)) == os.path.normcase(str(_script_dir)))]
from pipeline.forward_ledger import forward_eligible  # noqa: E402 — 口径唯一来源
DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_CALENDAR = ROOT / "data" / "00" / "000001.csv"
MAX_STALE = 2


def parse_day(value: object) -> date | None:
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except (TypeError, ValueError):
        return None


def load_calendar(path: Path) -> list[date]:
    """从本地行情 CSV 的 date 列取交易日（升序、去重）。"""
    if not path.exists():
        return []
    days: set[date] = set()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().strip().split(",")
        if "date" not in header:
            return []
        idx = header.index("date")
        for line in fh:
            parts = line.split(",")
            if len(parts) <= idx:
                continue
            d = parse_day(parts[idx].strip())
            if d:
                days.add(d)
    return sorted(days)


def is_real_forward(record: dict) -> bool:
    """真实前瞻 = `backfill=0` 且 `predicted_at` 不晚于 `trade_date`（口径唯一在 `forward_eligible`）。

    单看 `backfill` 字段会被标签骗过去：12-04 那条 `backfill=0` 但 `predicted_at=12-05T21:53`
    的记录就是隔天补跑写错了标记。`check_ledger.is_forward` 走的是同一个函数，
    所以两边对同一条记录的结论必然一致（q-358）。
    """
    return bool(forward_eligible(record))


def why_not_forward(record: dict) -> str:
    """说清一条记录为什么不算真实前瞻。只解释，判定仍由 `forward_eligible` 决定。"""
    backfill = record.get("backfill", 0)
    if backfill != 0:
        return f"backfill={backfill!r}"
    trade_date = parse_day(record.get("trade_date"))
    if trade_date is None:
        return f"trade_date={record.get('trade_date')!r} 缺失/不可解析"
    predicted_raw = record.get("predicted_at")
    predicted = parse_day(predicted_raw)
    if predicted is None:
        return f"predicted_at={predicted_raw!r} 缺失/不可解析"
    if predicted > trade_date:
        return f"predicted_at={predicted_raw} 晚于 trade_date={trade_date}"
    generated_raw = (record.get("data_cutoff") or {}).get("archive_generated_at")
    if generated_raw:
        generated = parse_day(generated_raw)
        if generated is None:
            return f"archive_generated_at={generated_raw!r} 不可解析"
        if generated > trade_date:
            return f"archive_generated_at={generated_raw} 晚于 trade_date={trade_date}"
    return "时间戳不满足前瞻条件"


def mislabelled_snapshots(records: Iterable[dict]) -> list[dict]:
    """`backfill=0` 但时间戳说明是事后补跑的快照行（与 `forward_ledger.split_records` 的 mislabelled 同一口径）。"""
    return [rec for rec in records
            if rec.get("record_type") == "daily_forecast_snapshot"
            and rec.get("backfill", 0) == 0
            and not is_real_forward(rec)]


def snapshot_dates(records: Iterable[dict]) -> list[date]:
    """真实 forward 快照的交易日（补录与标签写错的都不算新观测）。"""
    out: set[date] = set()
    for rec in records:
        if rec.get("record_type") != "daily_forecast_snapshot":
            continue
        if not is_real_forward(rec):
            continue
        d = parse_day(rec.get("trade_date"))
        if d:
            out.add(d)
    return sorted(out)


def trading_as_of(as_of: date, calendar: Sequence[date]) -> date | None:
    """as_of 折算成交易日：取历上 <= as_of 的最后一天；历为空返回 None。"""
    usable = [d for d in calendar if d <= as_of]
    return usable[-1] if usable else None


def missing_days(latest: date, as_of_trading: date, calendar: Sequence[date]) -> list[date]:
    """(latest, as_of] 之间还该有、但没落快照的交易日。"""
    return [d for d in calendar if latest < d <= as_of_trading]


def judge(missing: Sequence[date], latest: date | None, max_stale: int = MAX_STALE) -> tuple[int, str]:
    if latest is None:
        return 2, ("台账里没有任何真实前瞻快照（backfill=0 且 predicted_at 不晚于 trade_date），"
                   "无法判定断更")
    if len(missing) > max_stale:
        gap = f"{missing[0]} ~ {missing[-1]}"
        return 1, f"断更 {len(missing)} 个交易日（>{max_stale}）：最近快照 {latest}，缺 {gap}"
    return 0, f"OK 断更 {len(missing)} 个交易日（≤{max_stale}）：最近快照 {latest}"


# ---------------------------------------------------------------- 当日快照验收（q-142）
# 断更只看「有没有」这一层：12-07 22:30 的首份快照哪怕写成空壳，断更也照样 PASS。
# 所以 22:35 的验收必须再往下看一层：backfill=0、列表非空、每票 date/code/score/rank 齐全。
# 不改台账口径，只在 --verify 时加这道判据。

EXPECT_PICKS = 30  # 仅作为文档里的"外部承诺"参考；要钉死请显式传 --expect 30
SNAPSHOT_TYPE = "daily_forecast_snapshot"


def _number(value: object) -> float | None:
    """数值化；bool 不算数字（True 会被 float() 吃掉，必须挡住）。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _code_of(pick: dict) -> str:
    return str(pick.get("code") or pick.get("ts_code") or "").strip()


def pick_issues(pick: object, idx: int, day: date) -> list[str]:
    """单票字段核对：date/code/score/rank。台账里 date 记在记录上，票自带则必须与记录一致。"""
    if not isinstance(pick, dict):
        return [f"第{idx}票不是对象"]
    out: list[str] = []
    rank = pick.get("rank")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        out.append(f"第{idx}票 rank 缺失/不是正整数（{rank!r}）")
    if not _code_of(pick):
        out.append(f"第{idx}票 code 为空")
    score = pick.get("composite_score", pick.get("score"))
    if _number(score) is None:
        out.append(f"第{idx}票 score 缺失/非数值（{score!r}）")
    own_date = pick.get("date") or pick.get("trade_date")
    if own_date is not None:
        if parse_day(own_date) != day:
            out.append(f"第{idx}票 date={own_date!r} 与记录 trade_date={day} 不一致")
    return out


def _pit_raw(rec: dict) -> object:
    """记录里归档自报的 `point_in_time_complete` 原值（缺失给 None，不猜）。"""
    summary = rec.get("input_summary")
    return summary.get("point_in_time_complete") if isinstance(summary, dict) else None


def pit_issue(target: dict) -> list[str]:
    """`point_in_time_complete` 不是 True → 这条快照不许当合格前瞻（q-578）。

    口径照抄 `pipeline.forward_ledger.resolve_archive_contract`：只有归档*自己*自报
    True 才算数，缺失/非 bool 一律按 False（``absent_default_false``）。这里用
    ``is not True`` 拦，就是为了不另立第二套判断——两边口径一漂，22:35 的验收
    就会和写侧对不上（q-568 写侧兜底也明确「不把 False 改成 True」）。
    """
    raw = _pit_raw(target)
    if raw is True:
        return []
    detail = f"point_in_time_complete={raw!r}（只有归档自报 True 才算数，按 False 口径拦）"
    summary = target.get("input_summary")
    if isinstance(summary, dict):
        contract = summary.get("contract")
        if isinstance(contract, dict):
            source = contract.get("point_in_time_complete_source")
            if source:
                detail += f"，source={source}"
            problems = [str(p) for p in (contract.get("problems") or [])
                        if "point_in_time" in str(p)]
            if problems:
                detail += "；" + "，".join(problems)
    return [detail]


def verify_snapshot(records: Iterable[dict], day: date, expect: int | None = None) -> tuple[int, str, list[str]]:
    """当日非补录快照的字段/条数验收。返回 (rc, 一句话, 缺项清单)。

    rc：0 PASS / 1 FAIL（缺快照、backfill≠0、point_in_time_complete 不为 True、时间戳不满足前瞻、空列表、条数不符、字段缺） / 2 参数不可判。

    「当日观测」的资格（q-358）：不只是 `backfill=0`，还要 `predicted_at` 不晚于 `trade_date`。
    当日有行、backfill 也写着 0，但时间戳是隔天的 → 判 FAIL 并说明是哪条、哪个时间戳，
    不许拿着事后补跑出来的壳子当 PASS（`check_ledger` 把这类行记进 `backfill_mislabelled`）。

    条数口径：`expect` 只在调用方**显式**给出时才钉死。台账里的 consensus 是策略共识票
    （12-04 只有 1 票、matched 0），不是 top-30 候选名单；默认硬钉 30 会让 22:35 的验收
    天天 FAIL，等于把告警变成噪音。不钉时的判据是「非空 + 与 consensus_count 自洽」。
    """
    if expect is not None and expect <= 0:
        return 2, f"BAD_ARG expect={expect}，没法验收条数", []
    rows = [rec for rec in records
            if isinstance(rec, dict) and rec.get("record_type") == SNAPSHOT_TYPE
            and parse_day(rec.get("trade_date")) == day]
    target: dict | None = None
    pit_target: dict | None = None
    for rec in rows:
        if not is_real_forward(rec):   # backfill=0 且 predicted_at 不晚于 trade_date
            continue
        target = rec                   # 同日多条取最后一条有效记录（与 snapshot_dates 口径一致）
        if _pit_raw(rec) is True:      # 同日既有 pit=False 又有 pit=True 时优先认完整那条
            pit_target = rec
    target = pit_target or target
    if target is None:
        claimed = [rec for rec in rows if rec.get("backfill", 0) == 0]
        if claimed:   # 有当日行、backfill 写 0，但标签是错的：这是补跑，不是当日观测
            issues = [f"第{i}条 {why_not_forward(rec)}（backfill={rec.get('backfill')!r} 标成 0）"
                      for i, rec in enumerate(claimed, 1)]
            return 1, (f"FAIL 当日 {day} 的 {len(claimed)} 条快照都不满足前瞻条件，"
                       "不能当当日观测"), issues
        return 1, f"FAIL 当日 {day} 没有非补录 forward 快照", ["当日无非补录快照（backfill=0 的那条）"]

    issues: list[str] = []
    if target.get("backfill") not in (0, False, None):
        issues.append(f"backfill={target.get('backfill')!r} 不为 0")
    issues.extend(pit_issue(target))   # q-578：pit=False 的归档不算合格前瞻
    status = target.get("predictions_status")
    if status not in (None, "ok"):
        issues.append(f"predictions_status={status!r} 不是 ok")
    preds = target.get("predictions") or {}
    picks = preds.get("consensus") if isinstance(preds, dict) else None
    if picks is None:
        picks = target.get("picks")
    if not isinstance(picks, list) or not picks:
        issues.append("选票列表为空")
        picks = []
    else:
        if expect is not None and len(picks) != expect:
            issues.append(f"条数 {len(picks)} ≠ {expect}")
        declared = preds.get("consensus_count") if isinstance(preds, dict) else None
        if isinstance(declared, int) and not isinstance(declared, bool) and declared != len(picks):
            issues.append(f"consensus_count={declared} 与列表长度 {len(picks)} 不一致")
        for i, pick in enumerate(picks, 1):
            issues.extend(pick_issues(pick, i, day))

    if issues:
        return 1, f"FAIL 当日 {day} 快照不合格：{len(issues)} 项", issues
    count = f"{len(picks)} 票"
    tail = f"，条数={expect}" if expect is not None else ""
    return 0, f"PASS 当日 {day} 快照 {count}，date/code/score/rank 齐全且 backfill=0{tail}", []


# ---------------------------------------------------------------- 一条命令跑完（q-322）
# 22:20 的复核要同时回答三件事：环境五项就绪没有、台账有没有断更、当日快照落得对不对。
# 以前这是三个命令三份退出码（scripts/forward_preflight.py / 本文件 / 本文件 --verify），
# 人得自己对着看，而且「五项预检」的判据只在 scripts/ 里，ops 侧的复核根本调不到。
# 这里把三段收进一次调用：同一次 as_of、同一张表、一个退出码。
#
# 两条硬约束：
# - **判据不复制**：五项直接 import scripts.forward_preflight.run_checks，改了那边这边跟着改，
#   不会出现「两套判据互相漂移」；
# - **「没法判」不等于「健康」**：台账缺失、台账 0 条记录、日历空 → UNKNOWN（退出码 2），
#   绝不当 PASS。这是本文件 q-094 的老口径（0 条快照 → 2），chain 里一以贯之。

CHAIN_ITEMS = 5
UNKNOWN = "UNKNOWN"


def env_items_forward_chain(at: datetime) -> list[dict]:
    """五项环境预检：调 scripts/forward_preflight 的判据，不在本文件重写一遍。"""
    from scripts.forward_preflight import run_checks

    return run_checks(ROOT / "data", at)["items"]


def ledger_gate(ledger_path: Path, calendar_path: Path, as_of: date,
                max_stale: int = MAX_STALE) -> dict[str, Any]:
    """断更判定包成统一 item；缺失文件/空数据一律 UNKNOWN，不当 PASS。"""
    item: dict[str, Any] = {"id": "⑥", "title": "forward 台账断更", "status": UNKNOWN,
                            "detail": "", "action": ""}
    ledger = Path(ledger_path)
    if not ledger.exists():
        item["detail"] = f"NOT_FOUND ledger={ledger}（台账缺失时「没报警」不代表没断更）"
        item["action"] = "先确认台账路径是否被移动/改名；找不到就先别落 22:30 快照"
        return item
    try:
        payload = json.loads(ledger.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        item["detail"] = f"台账读不了：{type(exc).__name__}: {exc}"
        item["action"] = "台账损坏先留档再查写入方，不要就地覆盖"
        return item

    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records:
        item["detail"] = f"台账 {ledger.name} 里 0 条记录——空数据无法判定断更"
        item["action"] = "确认是不是被清空/写了一半；空台账不能当健康"
        return item

    calendar = load_calendar(Path(calendar_path))
    if not calendar:
        item["detail"] = f"交易日历 {calendar_path} 不存在或没有 date 列——无法按交易日口径数断更"
        item["action"] = "先补交易日历（本地行情 CSV 的 date 列），否则断更天数没有分母"
        return item

    dates = snapshot_dates(records)
    if not dates:
        mislabelled = mislabelled_snapshots(records)
        if mislabelled:
            worst = mislabelled[-1]
            item["detail"] = (f"台账 {len(records)} 条记录里没有一条真实前瞻快照："
                              f"{len(mislabelled)} 条 backfill=0 但时间戳不满足前瞻"
                              f"（最后一条 trade_date={worst.get('trade_date')}、"
                              f"predicted_at={worst.get('predicted_at')!r}）")
            item["action"] = ("不是字段缺失，是标签写错：隔天补跑却标了 backfill=0；"
                              "按真实落盘时间归档，这条不能当 A 级证据")
        else:
            item["detail"] = f"台账 {len(records)} 条记录里没有一条非补录 forward 快照"
            item["action"] = "补录不算新观测；先确认 record_type=backfill 字段是否被写坏"
        return item

    as_of_trading = trading_as_of(as_of, calendar)
    if as_of_trading is None:
        item["detail"] = f"交易日历里没有 ≤ {as_of} 的交易日"
        item["action"] = "确认日历最后一天是否停在很早以前"
        return item

    latest = dates[-1]
    missing = missing_days(latest, as_of_trading, calendar)
    rc, msg = judge(missing, latest, max_stale)
    item["status"] = {0: "PASS", 1: "FAIL"}.get(rc, UNKNOWN)
    item["detail"] = msg + (f"；缺 {'、'.join(d.isoformat() for d in missing)}" if missing else "")
    item["action"] = "无需处理" if rc == 0 else "先补快照再谈证据链；补录要标 backfill"
    return item


def verify_item(ledger_path: Path, calendar_path: Path, day: date,
                expect: int | None = None) -> dict[str, Any]:
    """当日快照验收包成统一 item（复用 --verify 的判据）。"""
    item: dict[str, Any] = {"id": "⑦", "title": "当日快照验收", "status": UNKNOWN,
                            "detail": "", "action": ""}
    ledger = Path(ledger_path)
    if not ledger.exists():
        item["detail"] = f"NOT_FOUND ledger={ledger}，当日快照无从验收"
        item["action"] = "先确认台账路径"
        return item
    try:
        payload = json.loads(ledger.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        item["detail"] = f"台账读不了：{type(exc).__name__}: {exc}"
        return item

    records = payload.get("records") if isinstance(payload, dict) else payload
    calendar = load_calendar(Path(calendar_path))
    as_of_trading = trading_as_of(day, calendar) if calendar else None
    if as_of_trading is None:
        item["detail"] = "日历为空或没有 ≤ as_of 的交易日，当日快照无从验收"
        item["action"] = "确认 data/00/000001.csv 是否被清空"
        return item

    vrc, msg, issues = verify_snapshot(records or [], as_of_trading, expect)
    item["status"] = "PASS" if vrc == 0 else ("FAIL" if vrc == 1 else UNKNOWN)
    item["detail"] = msg + ("；" + "；".join(issues) if issues else "")
    item["action"] = ("无需处理" if vrc == 0 else
                      "22:30 之后核对 backfill=0 / point_in_time_complete=True / signal_date；不合格不冒充当日观测")
    return item


def run_chain(at: datetime, ledger_path: Path, calendar_path: Path, *,
              env_items: Sequence[dict] | None = None,
              env_provider: Callable[[datetime], list[dict]] | None = None,
              max_stale: int = MAX_STALE,
              verify: bool = False,
              expect: int | None = None) -> dict[str, Any]:
    """五项 + 台账（+ 可选当日快照）合成一张表、一个退出码。

    退出码取最坏：任一 FAIL → 1；否则任一 UNKNOWN → 2；全绿 → 0。
    `env_items` / `env_provider` 只为单测注入，真实调用走 scripts.forward_preflight。
    预检自身抛异常也只记 UNKNOWN，不让「检查器坏了」变成「链路坏了」的误报，
    更不让它把整条命令崩掉（那样 22:20 的复核会连着台账一起消失）。
    """
    day = at.date()
    if env_items is not None:
        items = [dict(i) for i in env_items]
    else:
        provider = env_provider or env_items_forward_chain
        try:
            items = [dict(i) for i in provider(at)]
        except Exception as exc:  # noqa: BLE001 —— 预检崩了要留证据，不要吞成 PASS
            items = [{"id": "①-⑤", "title": "五项环境预检", "status": UNKNOWN,
                      "detail": f"预检没能跑起来：{type(exc).__name__}: {exc}",
                      "action": "先修 scripts/forward_preflight 的导入/依赖，再谈链路结论"}]
    items.append(ledger_gate(Path(ledger_path), Path(calendar_path), day, max_stale))
    if verify:
        items.append(verify_item(Path(ledger_path), Path(calendar_path), day, expect))

    if any(i["status"] == "FAIL" for i in items):
        rc = 1
    elif any(i["status"] == UNKNOWN for i in items):
        rc = 2
    else:
        rc = 0
    return {"as_of": at.isoformat(timespec="seconds"), "date": day.isoformat(),
            "rc": rc, "ok": rc == 0,
            "items": items, "env_items": len(items) - (2 if verify else 1)}


def chain_verdict(payload: dict[str, Any]) -> str:
    fails = [str(i["title"]) for i in payload["items"] if i["status"] == "FAIL"]
    unknown = [str(i["title"]) for i in payload["items"] if i["status"] == UNKNOWN]
    if fails:
        return f"FAIL（{len(fails)} 项红：{'、'.join(fails)}）rc={payload['rc']}"
    if unknown:
        return f"UNKNOWN（{len(unknown)} 项没法判：{'、'.join(unknown)}）rc={payload['rc']}"
    return f"PASS（{len(payload['items'])} 项全绿）rc=0"


def render_chain(payload: dict[str, Any]) -> str:
    lines = [f"{i['status']:<7} {i['id']} {i['title']}：{i['detail']}" if i["status"] != "FAIL"
             else f"{i['status']:<7} {i['id']} {i['title']}：{i['detail']}｜处置：{i.get('action', '')}"
             for i in payload["items"]]
    lines.append(f"结论：{chain_verdict(payload)}｜as_of {payload['as_of']}")
    lines.append("判据未改：五项=scripts/forward_preflight（本命令只调用），"
                 "断更=同一 --max-stale 口径；UNKNOWN 不是 PASS。")
    return "\n".join(lines)


def _as_of_datetime(value: str | None) -> datetime:
    """--as-of 解析成带时区的时刻；缺省=现在（本地时区）。纯日期按当天 00:00。"""
    if not value:
        return datetime.now().astimezone()
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return parsed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward ledger 断更检测（只读）")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--calendar", default=str(DEFAULT_CALENDAR))
    ap.add_argument("--as-of", default=None, help="判定的基准日（默认今天，YYYY-MM-DD）")
    ap.add_argument("--max-stale", type=int, default=MAX_STALE)
    ap.add_argument("--verify", action="store_true",
                    help="额外验收当日快照的字段/条数（backfill=0、非空、每票 date/code/score/rank）")
    ap.add_argument("--expect", type=int, default=None,
                    help="显式钉死条数（如 30）；不给时只查非空与 consensus_count 自洽"
                         "——台账的 consensus 是共识票不是 top-30 候选，默认不钉")
    ap.add_argument("--chain", action="store_true",
                    help="一条命令跑完五项环境预检 + 台账断更（再给 --verify 就加当日快照验收）")
    ap.add_argument("--json", default="", help="--chain 时把结果写成 JSON（供报告/机读）")
    args = ap.parse_args(argv)

    as_of = parse_day(args.as_of) if args.as_of else date.today()
    if as_of is None:
        print(f"BAD_ARG --as-of 无法解析：{args.as_of}")
        return 2

    if args.chain:
        at = _as_of_datetime(args.as_of)
        chain = run_chain(at, Path(args.ledger), Path(args.calendar),
                          max_stale=args.max_stale, verify=args.verify, expect=args.expect)
        print(render_chain(chain))
        if args.json:
            out = Path(args.json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(chain, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"已写 {out}")
        return int(chain["rc"])

    ledger_path = Path(args.ledger)
    if not ledger_path.exists():
        print(f"NOT_FOUND ledger={ledger_path}")
        return 2
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else payload
    dates = snapshot_dates(records or [])

    calendar = load_calendar(Path(args.calendar))
    if not calendar:
        print(f"NOT_FOUND calendar={args.calendar}（没有交易日历就无法按交易日口径数断更）")
        return 2

    as_of_trading = trading_as_of(as_of, calendar)
    latest = dates[-1] if dates else None
    missing = missing_days(latest, as_of_trading, calendar) if latest and as_of_trading else []
    rc, msg = judge(missing, latest, args.max_stale)

    print(msg)
    if missing:
        print("缺的交易日：" + ", ".join(d.isoformat() for d in missing))
    mislabelled = mislabelled_snapshots(records or [])
    if mislabelled:   # 让 22:35 的复核看见「标记写错但差点被算成真前瞻」的条数
        print(f"错标 {len(mislabelled)} 条：backfill=0 但时间戳不满足前瞻"
              "（与 check_ledger 的 backfill_mislabelled 同口径）")
    print(f"快照 {len(dates)} 天｜as_of {as_of} → 交易日 {as_of_trading}｜日历最后一天 {calendar[-1]}")

    if args.verify:
        if as_of_trading is None:
            print("FAIL 交易日历里找不到 ≤ as_of 的交易日，当日快照无从验收")
            return 1
        vrc, vmsg, issues = verify_snapshot(records or [], as_of_trading, args.expect)
        print(vmsg)
        for issue in issues:
            print(f"  - {issue}")
        if vrc != 0:
            return vrc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
