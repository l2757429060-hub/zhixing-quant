"""q-657 三处判据的分叉对账：同一个 22:30 快照，gate / record / diff 各判一次。

三处各自回答不同的问题，但都写着「A 级证据」：
- `scripts/first_snapshot_gate.py::three_gates`：单条快照是不是「目标日 22:30 之后落盘的真实前瞻」；
- `scripts/check_forward_chain.py::judge`（+ `forward_e2e_audit.forward_eligible`）：22:35 那晚链路跑没跑、
  台账里有没有当日可用记录；
- `scripts/selection_vs_snapshot_diff.py::diff`：快照名单与当日生产归档逐位对不对。

本文件**只读**，不改任何脚本、不写 state 文件。做法：造一条合成记录（backfill=0、
predicted_at=<date>T22:30:05+08:00、consensus 30 只）再逐项变形，把三处判据对同一条记录的
结论并列，标出它们在哪一格会分歧（如 diff 没有时点判据、gate 把 backfill=None 当干净、
record 的 22:35 只作用于「现在」而不作用于 predicted_at）。

用法::

    python research/gate_criteria_divergence.py            # 打印并写报告
    python research/gate_criteria_divergence.py --md-out reports/gate_criteria_divergence_2026.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import (  # noqa: E402
    check_forward_chain as cfc,
    first_snapshot_gate as fsg,
    forward_e2e_audit as fea,
    selection_vs_snapshot_diff as svd,
)

DATE = "2026-12-07"
ARCHIVE = f"{DATE}_2230_prod"
MD_OUT = ROOT / "reports" / "gate_criteria_divergence_2026.md"


def synth_record(date: str = DATE, *, backfill: Any = 0,
                 predicted: str | None = None, signal_date: str | None = None,
                 n_codes: int = 30, basket: int = 30, archive: str = ARCHIVE) -> dict[str, Any]:
    """一条最小但字段齐全的快照（schema 对齐 gate/diff 实际读取的键）。"""
    codes = [f"c{i:04d}" for i in range(n_codes)]
    consensus = [{"code": c, "weight": round(1.0 / n_codes, 6)} for c in codes]
    return {
        "run_id": "synthetic",
        "trade_date": date,
        "predicted_at": predicted or f"{date}T22:30:05+08:00",
        "backfill": backfill,
        "source_archive": archive,
        "data_cutoff": {"signal_date": signal_date or date, "archive_generated_at": date},
        "predictions": {"consensus": consensus},
        "predicted_cost": {"basket": {"codes": codes[:basket]}},
    }


def synth_selection(record: dict[str, Any]) -> dict[str, Any]:
    """归档侧最小结构：consensus 与快照同名同序，signal_date 取快照的（便于单独变形）。"""
    return {
        "signal_date": (record.get("data_cutoff") or {}).get("signal_date"),
        "consensus": list((record.get("predictions") or {}).get("consensus") or []),
    }


def probe(record: dict[str, Any], *, date: str = DATE, now: datetime | None = None) -> dict[str, Any]:
    """三处各判一次，**都不碰文件**：record 侧把不存在的路径喂给 judge。"""
    now = now or datetime.fromisoformat(f"{date}T22:36:00+08:00")
    gates = fsg.three_gates(record, date)
    gate_ok = all(g["ok"] for g in gates)
    basket = fsg.basket_identity(record)

    eligible = fea.forward_eligible(record)          # judge 计数用的唯一口径
    judged = cfc.judge(date, now, ROOT / "tmp/__no_log.log",
                       ROOT / "tmp/__no_sel", ROOT / "tmp/__no_ledger.json")
    diff = svd.diff(synth_selection(record), record,
                    archive_name=str(record.get("source_archive")), trade_date=date)
    kinds = [f["kind"] for f in diff.get("findings") or [] if f.get("severity") == "FAIL"]
    return {
        "gate": {"ok": gate_ok, "failed": [g["name"] for g in gates if not g["ok"]],
                 "basket_ok": bool(basket["ok"])},
        "record": {"eligible": bool(eligible), "judge_state": judged["state"],
                   "judge_rc": judged["rc"], "judge_reason": judged["reason"]},
        "diff": {"verdict": diff["verdict"], "fail_kinds": kinds},
    }


def disagree(a: dict[str, Any]) -> bool:
    """三处不是「全过」或「全不过」就算分歧（同一记录，口径却不同）。"""
    gate, rec, dif = a["gate"]["ok"] and a["gate"]["basket_ok"], a["record"]["eligible"], \
        a["diff"]["verdict"]
    oks = [gate, rec, dif == "PASS"]
    return len(set(oks)) > 1


def variants() -> list[dict[str, Any]]:
    """七条同源记录只有一处不同；每条都给名字与「我们想看的分歧点」。"""
    return [
        {"name": "clean", "note": "基准：bf=0、22:30:05、signal_date 一致、30 只",
         "record": synth_record()},
        {"name": "bf=1", "note": "事后补录标记", "record": synth_record(backfill=1)},
        {"name": "bf 缺省(None)", "note": "gate 当干净，record/diff 的 `!=0` 当脏",
         "record": synth_record(backfill=None)},
        {"name": "22:29 同日", "note": "差一分钟：gate 拦、record/diff 不拦",
         "record": synth_record(predicted=f"{DATE}T22:29:00+08:00")},
        {"name": "次日 22:30", "note": "隔天补跑：gate 拦、record 拦、diff 不拦",
         "record": synth_record(predicted="2026-12-08T22:30:05+08:00")},
        {"name": "signal_date=前一日", "note": "只有 diff 看这个字段",
         "record": synth_record(signal_date="2026-12-06")},
        {"name": "basket 29 只", "note": "只有 gate 查快照内两套名单",
         "record": synth_record(basket=29)},
    ]


def criteria_rows() -> list[dict[str, str]]:
    """三处判据的并列表（逐格写清「看哪个字段、闸线多少、缺省怎么算」）。"""
    return [
        {"criterion": "判的对象", "gate": "单条快照（record）", "record": "整条链路（日志 END + 台账当日条数 + 归档）",
         "diff": "快照 × 当日生产归档（两套名单逐位）"},
        {"criterion": "trade_date", "gate": "必须 == 目标日（闸1）", "record": "只用于 count：trade_date[:10] == date",
         "diff": "不看 trade_date，改看 data_cutoff.signal_date"},
        {"criterion": "时点闸线", "gate": "predicted_at 折 +08:00 ≥ 22:30 且同日（闸2）",
         "record": "22:35 只作用于 now（未到= PENDING）；predicted_at 只比到「日期 ≤ trade_date」",
         "diff": "无时点判据"},
        {"criterion": "backfill 缺省/None", "gate": "视为干净（0/False/None 通过，排除 str/float）",
         "record": "forward_eligible 用 `!= 0` → None 判脏", "diff": "`!= 0` → None 判脏（BACKFILL_NONZERO）"},
        {"criterion": "名单", "gate": "consensus 前 30 vs basket.codes 逐位（basket_identity）",
         "record": "完全不查名单", "diff": "长度 + 逐位代码 + 权重（WEIGHT_TOL）"},
    ]


def table(vs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for v in vs:
        r = probe(v["record"], date=v["record"]["trade_date"])
        rows.append({"name": v["name"], "note": v["note"], **r, "divergent": disagree(r)})
    return rows


def render(rows: Sequence[dict[str, Any]]) -> str:
    n_div = sum(1 for r in rows if r["divergent"])
    lines = [
        "# 三闸判据分叉对账：同一条 22:30 快照，gate / record / diff 各判一次（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/gate_criteria_divergence.py`",
        f"> 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}｜"
        f"合成日 {DATE}｜只读，不改任何脚本、不碰 state 文件",
        "",
        f"## 一句话",
        "",
        f"- 七条同源记录只有一处不同，三处判据在其中 **{n_div} 条给出不一致的结论**："
        "分歧不在「谁算错了」，而在**它们判的不是同一件事**——gate 判单条快照的时刻，"
        "record 判整条链路跑没跑，diff 判名单对不对。",
        "- 四条硬分歧：①`backfill=None` 在 gate 是干净、在 record/diff 是脏；"
        "②22:29 落盘 gate 拦、record/diff 不拦；③次日补跑 gate/record 拦、diff 不拦；"
        "④`signal_date` 只有 diff 看。",
        "",
        "## 判据并列表",
        "",
        "| 判据 | first_snapshot_gate（三闸） | check_forward_chain（22:35 验收） | selection_vs_snapshot_diff（名单对账） |",
        "|---|---|---|---|",
        *[f"| {r['criterion']} | {r['gate']} | {r['record']} | {r['diff']} |" for r in criteria_rows()],
        "",
        "## 同一记录的三处结论",
        "",
        "| 变形 | gate（三闸+basket） | record（forward_eligible） | diff | 分歧? |",
        "|---|---|---|---|---|",
        *[f"| {r['name']}（{r['note']}） | {'过' if r['gate']['ok'] else '拦'}（失败项 {','.join(r['gate']['failed']) or '无'}） | "
          f"{'可用' if r['record']['eligible'] else '不可用'} | "
          f"{r['diff']['verdict']}（{','.join(r['diff']['fail_kinds']) or '无 FAIL'}） | "
          f"{'**是**' if r['divergent'] else '否'} |" for r in rows],
        "",
        "读法：record 列只给 `forward_eligible`（judge 计数用的唯一口径）；judge 本身因为"
        "本轮喂的是不存在的日志/归档/台账路径，`state` 恒为 FAIL，不参与这格判断。",
        "",
        "",
        "## 该收敛到谁",
        "",
        "- **时刻**：A 级证据只认「收盘后 22:30 之后落盘」，所以 `22:30` 这个闸线要以 **gate 的闸2** 为准；"
        "`record` 的 22:35 是「等五分钟再判链路」，不是时刻判据，两者**不该合并**，但报告里必须写清一个判时刻、一个判链路。",
        "- **backfill=None**：两票（record 的 eligible、diff 的 BACKFILL_NONZERO）已经把 None 当脏，"
        "gate 是唯一把 None 当干净的。建议 gate 收紧为「显式 0 才算干净」，否则一条没写 backfill 的补录会从 gate 漏过去。",
        "- **signal_date**：只有 diff 看 `data_cutoff.signal_date`，gate 不看。若当日归档与快照的 signal_date 不一致，"
        "gate 仍会签字、diff 却判 FAIL——所以「22:30 那晚以哪条为准」的答案是：**签字前三条都要过**，"
        "gate 过了不等于名单对，diff 过了不等于时刻对。",
        "",
        "## 局限",
        "",
        "- 合成记录只覆盖 gate/diff 实际读取的字段，真实台账里的 schema 漂移（旧行缺 basket 等）不在本轮。",
        "- record 侧喂的是不存在的日志/归档/台账路径，所以判出来是「链路缺件」而不是「链路完整且合格」；"
        "本轮只对账**单条记录口径**，不模拟整条链路跑通的场景。",
        "- 只读对账，不改任何判据；谁该收敛到谁只是建议，改动需另立任务并有单测。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="三闸判据分叉对账（只读）")
    ap.add_argument("--md-out", default=str(MD_OUT))
    ap.add_argument("--json", action="store_true", help="打印 JSON 而不写报告")
    args = ap.parse_args(argv)
    rows = table(variants())
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    doc = render(rows)
    Path(args.md_out).write_text(doc, encoding="utf-8")
    print(f"写入 {args.md_out}｜七条记录中 {sum(1 for r in rows if r['divergent'])} 条三处不一致", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
