r"""每轮训练报告存档：把 rounds.jsonl 变成可读的 Markdown，存进 run/reports/。

设计目标
--------
- 训练循环每轮结束调用 :func:`write_round_report`，失败只记日志，绝不打断训练；
- 看板通过 :func:`list_reports` / :func:`read_report` 列出和打开；
- 历史轮次可用 ``python -m qwen_tuning.train_archive --backfill 10`` 回填。

报告内容
--------
时间、耗时、老师样本数、综合分与基准差、格式/JSON/质量指标、本轮因子表、
评测失败样例、当前控制参数、该轮监督决策、工具调用次数。
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from qwen_tuning import train_control, train_report

ROUNDS_FILE = "rounds.jsonl"
TOOL_CALLS_FILE = "tool_calls.jsonl"
ERRORS_FILE = "archive_errors.jsonl"
PENDING_FILE = "pending_round.json"


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _run_dir(run_dir: str | Path | None = None) -> Path:
    return train_control.resolve_run_dir(run_dir)


def _missing(value: Any) -> str:
    """指标拿不到时写“未产出”，不省略、不留空。"""
    return "未产出" if value is None else str(value)


def _fmt(value: Any, digits: int = 4, suffix: str = "") -> str:
    if value is None:
        return "未产出"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    text = f"{num:.{digits}f}".rstrip("0").rstrip(".")
    return f"{text}{suffix}"


def _pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "未产出"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "未产出"


def _cell(text: Any, limit: int = 120) -> str:
    value = str(text or "").replace("|", "\\|").replace("\n", " ").strip()
    return value[:limit] + ("…" if len(value) > limit else "")


def _stub_report(round_no: int, record: dict[str, Any] | None = None, reason: str = "") -> str:
    """降级报告：保证 round_NN.md 一定存在，字段拿不到写“未产出”而不是省略。

    必含：轮次号、开始/结束时间、退出码或异常栈、关键指标、一句可判读结论。
    """
    record = record or {}
    interrupted = bool(record.get("interrupted"))
    error = record.get("error")
    traceback = record.get("traceback")
    exit_code = record.get("exit_code")
    score = record.get("score") or {}
    eval_row = record.get("eval") or {}
    quality = record.get("quality") or {}

    if interrupted:
        status = "⚠️ 本轮中断/未完成"
        conclusion = "本轮在训练/评测过程中被中断，产物不完整，未形成有效晋升结论；恢复后可重跑该轮。"
    elif error:
        status = "⚠️ 本轮异常结束，生成降级报告"
        conclusion = "本轮以异常结束，未产出有效评测结果；请核对异常栈后决定是否重跑。"
    else:
        status = "⚠️ 完整记录缺失，生成兜底报告"
        conclusion = "该轮没有完整记录，本文件为兜底报告；关键指标未产出，需在下一次运行时复核。"

    lines: list[str] = [
        f"# 第 {round_no} 轮训练报告",
        "",
        f"- 生成时间：{now()}",
        f"- 状态：{status}",
        f"- 开始时间：{_missing(record.get('started_at'))}",
        f"- 结束时间：{_missing(record.get('finished_at'))}",
        f"- 退出码：{_missing(exit_code)}",
    ]
    if error:
        lines.append(f"- 本轮错误：{_cell(str(error), 200)}")
    if reason:
        lines.append(f"- 归档说明：{_cell(reason, 200)}")

    teacher = record.get("teacher_samples")
    teacher_cell = f"{teacher} 条" if teacher is not None else "未产出"
    baseline = record.get("baseline_score")
    schema_rate = eval_row.get("schema_rate")
    json_rate = eval_row.get("json_rate")
    quality_mean = quality.get("quality_mean")
    score_value = score.get("score") if isinstance(score, dict) else None

    lines += [
        "",
        "## 关键指标",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 老师样本 | {teacher_cell} |",
        f"| 综合分 | {_fmt(score_value) if score_value is not None else '未产出'} |",
        f"| 基准分 | {_fmt(baseline) if baseline is not None else '未产出'} |",
        f"| 格式合格率 | {_pct(schema_rate) if schema_rate is not None else '未产出'} |",
        f"| JSON 合格率 | {_pct(json_rate) if json_rate is not None else '未产出'} |",
        f"| 内容质量 | {_fmt(quality_mean) if quality_mean is not None else '未产出'} |",
        f"| 是否晋升 | {'已晋升' if record.get('promoted') else '未晋升'} |",
    ]

    lines += ["", "## 异常栈", ""]
    if traceback:
        lines += ["```", str(traceback).rstrip(), "```"]
    else:
        lines.append("未产出")

    lines += ["", "## 结论", "", conclusion, ""]
    return "\n".join(lines)


def record_error(round_no: int, exc: BaseException | str, run_dir: str | Path | None = None,
                 context: str = "") -> None:
    """把归档/收尾异常登记进 archive_errors.jsonl；永不抛异常、不打断主循环。"""
    try:
        run = _run_dir(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        if isinstance(exc, BaseException):
            detail = f"{type(exc).__name__}: {exc}"
        else:
            detail = str(exc)
        entry = {"at": now(), "round": int(round_no), "error": detail, "context": context}
        with (run / ERRORS_FILE).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - 错误登记本身也不能打断收尾
        pass


def write_pending_marker(round_no: int, run_dir: str | Path | None = None,
                         started_at: str = "", stage: str = "") -> None:
    """轮次开始前落一个 pending 标记；硬杀时重启对账靠它认出没跑完的轮次。"""
    run = _run_dir(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    payload = {"round": int(round_no), "started_at": started_at or now(),
               "stage": stage, "pid": os.getpid()}
    _atomic_write(run / PENDING_FILE, json.dumps(payload, ensure_ascii=False, indent=2))


def clear_pending_marker(run_dir: str | Path | None = None) -> None:
    try:
        marker = _run_dir(run_dir) / PENDING_FILE
        if marker.exists():
            marker.unlink()
    except OSError:
        pass


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _tool_calls(run_dir: Path, round_no: int) -> list[dict[str, Any]]:
    path = run_dir / TOOL_CALLS_FILE
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if int(row.get("round") or -1) == int(round_no):
            rows.append(row)
    return rows


def build_report(round_no: int, run_dir: str | Path | None = None) -> str:
    """生成单轮 Markdown 文本；找不到该轮时抛 ValueError。"""
    run = _run_dir(run_dir)
    rounds = train_report.load_rounds(run, annotate=True)
    target = next((r for r in rounds if int(r.get("round") or -1) == int(round_no)), None)
    if target is None:
        raise ValueError(f"run 里没有第 {round_no} 轮：{run}")

    # load_round 不透传 interrupted / finished_at / exit_code / traceback；从原始
    # rounds.jsonl 补回，供报告头与异常栈渲染。
    try:
        for line in (run / "rounds.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if int(row.get("round") or -1) == int(round_no):
                for key in ("interrupted", "finished_at", "exit_code", "traceback"):
                    if row.get(key) is not None:
                        target[key] = row[key]
                break
    except OSError:
        pass

    control = train_control.load(run)
    decisions = [
        d for d in train_control.read_decisions(run, limit=500)
        if int(d.get("round") or -1) == int(round_no)
    ]
    calls = _tool_calls(run, round_no)
    score = target.get("score") or {}
    base = target.get("baseline_score")
    delta = None
    if score.get("score") is not None and base is not None:
        delta = float(score["score"]) - float(base)
    delta_text = f"{delta:+.4f}" if delta is not None else "未产出"

    lines: list[str] = [
        f"# 第 {round_no} 轮训练报告",
        "",
        f"- 生成时间：{now()}",
        f"- 开始时间：{target.get('started_at') or '未产出'}",
        f"- 结束时间：{target.get('finished_at') or '未产出'}",
        f"- 耗时：{_fmt((target.get('elapsed_s') or 0) / 60, 1)} 分钟",
        f"- 退出码：{_missing(target.get('exit_code')) if target.get('exit_code') is not None else '未产出'}",
        f"- 老师样本：{target.get('teacher_samples') if target.get('teacher_samples') is not None else '未产出'} 条",
        f"- 综合分：**{_fmt(score.get('score'))}**（基准 {_fmt(base)}，差 {delta_text}）",
        f"- 结果：{'✅ 已晋升' if target.get('promoted') else '未晋升'}",
    ]
    if target.get("interrupted"):
        lines.append("- 状态：⚠️ 本轮被中断（KeyboardInterrupt / SystemExit）")
    if target.get("error"):
        lines.append(f"- 本轮错误：{_cell(str(target['error']), 200)}")
    lines += [
        "",
        "## 评测指标",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 格式合格率 | {_pct((target.get('eval') or {}).get('schema_rate'))} |",
        f"| JSON 合格率 | {_pct((target.get('eval') or {}).get('json_rate'))} |",
        f"| 因子 schema | {_pct(score.get('schema'))} |",
        f"| 内容质量 | {_pct(score.get('quality'))} |",
    ]
    quality = target.get("quality") or {}
    if quality:
        lines += [
            f"| 可求值率 | {_pct(quality.get('eval_rate'))} |",
            f"| 非恒定率 | {_pct(quality.get('nonconstant_rate'))} |",
            f"| 覆盖率均值 | {_pct(quality.get('coverage_mean'))} |",
            f"| 新结构率 | {_pct(quality.get('struct_novelty_rate'))} |",
            f"| 质量均值 | {_fmt(quality.get('quality_mean'))} |",
        ]

    lines += ["", "## 本轮因子", ""]
    factors = target.get("factors") or []
    if factors:
        lines += ["| # | 名称 | 方向 | 质量 | 结构 | 表达式 |", "|---:|---|---:|---:|---|---|"]
        for idx, item in enumerate(factors, 1):
            struct = "新结构" if item.get("struct_novel") else ("重复" if item.get("repeat") else "—")
            lines.append(
                f"| {idx} | {_cell(item.get('name'), 40)} | {item.get('direction')} | "
                f"{_fmt(item.get('quality'), 2)} | {struct} | `{_cell(item.get('expression'))}` |"
            )
    else:
        lines.append("本轮没有解析到因子产出。")

    failures = (target.get("eval") or {}).get("failures") or []
    if failures:
        lines += ["", "## 评测失败样例", ""]
        for item in failures:
            errors = "；".join(str(e) for e in (item.get("errors") or [])) or "—"
            lines.append(f"- `{item.get('task') or '—'}` [{item.get('type') or '—'}]：{_cell(errors, 160)}")
            if item.get("preview"):
                lines.append(f"  - 输出：`{_cell(item.get('preview'), 120)}`")

    if target.get("traceback"):
        lines += ["", "## 异常栈", "", "```", str(target["traceback"]).rstrip(), "```"]

    if target.get("interrupted"):
        conclusion = "本轮在训练/评测过程中被中断，产物不完整，未形成有效晋升结论；恢复后可重跑该轮。"
    elif target.get("error"):
        conclusion = "本轮以异常结束，未产出有效评测结果；请核对异常栈后决定是否重跑。"
    else:
        conclusion = None
    if conclusion:
        lines += ["", "## 结论", "", conclusion, ""]

    lines += [
        "",
        "## 训练控制参数（当前）",
        "",
        f"- paused={control.get('paused')} · epochs={control.get('epochs')} · lr={control.get('lr')} · "
        f"grad_accum={control.get('grad_accum')} · samples={control.get('samples')} · min_gain={control.get('min_gain')}",
    ]
    if control.get("updated_at"):
        lines.append(f"- 最后修改：{control.get('updated_at')} by {control.get('updated_by') or '—'}")
    if decisions:
        lines += ["", "## 监督决策", ""]
        for d in decisions:
            lines.append(
                f"- {d.get('at') or '—'} · {d.get('action') or '—'}："
                f"{_cell(d.get('reason') or d.get('reply') or '', 200)}"
            )
    if calls:
        names: dict[str, int] = {}
        for call in calls:
            name = str(call.get("name") or "unknown")
            names[name] = names.get(name, 0) + 1
        lines += ["", "## 工具调用", ""]
        lines.append(f"- 共 {len(calls)} 次：" + "、".join(f"{k}×{v}" for k, v in sorted(names.items(), key=lambda kv: -kv[1])))
    lines.append("")
    return "\n".join(lines)


def ensure_round_report(round_no: int, run_dir: str | Path | None = None,
                        record: dict[str, Any] | None = None) -> Path:
    """保证 reports/round_NN.md 存在：正文可建则建，失败/缺记录落兜底 stub。

    幂等：重复调用不报错、不产生重复条目，返回同一路径。
    """
    run = _run_dir(run_dir)
    path = train_control.report_path(round_no, run)
    try:
        text = build_report(round_no, run)
    except Exception as exc:  # noqa: BLE001 - 兜底优先于训练中断
        text = _stub_report(round_no, record, reason=f"{type(exc).__name__}: {exc}")
    _atomic_write(path, text)
    return path


def write_round_report(round_no: int, run_dir: str | Path | None = None) -> Path:
    """生成并原子写入 reports/round_NN.md，返回路径。幂等可重复调用。"""
    return ensure_round_report(round_no, run_dir)


def backfill(limit: int = 10, run_dir: str | Path | None = None, overwrite: bool = False) -> list[Path]:
    """回填最近 N 轮缺失的报告；返回本次写出的路径。幂等，重复调用结果一致。"""
    run = _run_dir(run_dir)
    rounds = train_report.load_rounds(run)
    selected = rounds[-max(1, int(limit)):]
    written: list[Path] = []
    for item in selected:
        round_no = item["round"]
        path = train_control.report_path(round_no, run)
        if path.exists() and not overwrite:
            continue
        try:
            written.append(ensure_round_report(round_no, run, record=item))
        except Exception as exc:  # noqa: BLE001 - 最后兜底：直接写 stub，保证文件存在
            try:
                _atomic_write(path, _stub_report(round_no, item, reason=str(exc)))
                written.append(path)
            except Exception:  # noqa: BLE001
                continue
    return written


def reconcile_missing_reports(limit: int = 10_000, run_dir: str | Path | None = None) -> list[Path]:
    """启动/退出对账：补齐“有记录缺报告”的轮次，并兜底硬杀残留的 pending 标记。

    - rounds.jsonl 里已有记录但 Markdown 缺失：走 :func:`backfill`；
    - pending_round.json 残留（上次进程被硬杀/崩溃，记录都没来得及写）：
      按标记里的轮次落一份中断降级报告，再清掉标记。
    全程 best-effort，任何单轮失败都不抛出。
    """
    written = backfill(limit=limit, run_dir=run_dir)
    run = _run_dir(run_dir)
    marker = run / PENDING_FILE
    if not marker.exists():
        return written
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        round_no = int(payload.get("round") or -1)
        if round_no >= 0:
            path = train_control.report_path(round_no, run)
            if not path.exists():
                record = {
                    "round": round_no,
                    "started_at": payload.get("started_at"),
                    "finished_at": None,
                    "interrupted": True,
                    "exit_code": None,
                    "error": "进程在本轮中途被终止（硬杀/崩溃），未走完收尾",
                    "traceback": payload.get("traceback"),
                    "promoted": False,
                }
                text = _stub_report(round_no, record,
                                     reason="pending 标记残留：上次进程未能完成本轮")
                _atomic_write(path, text)
                written.append(path)
            record_error(round_no, "pending marker 残留：硬杀/中断前未收尾", run_dir,
                         context="reconcile")
    except Exception as exc:  # noqa: BLE001
        record_error(-1, exc, run_dir, context="reconcile pending marker")
    finally:
        clear_pending_marker(run)
    return written


def list_reports(run_dir: str | Path | None = None, limit: int = 100) -> list[dict[str, Any]]:
    """给看板：最近 N 轮的存档状态，按轮次倒序。"""
    run = _run_dir(run_dir)
    rounds = train_report.load_rounds(run)
    out: list[dict[str, Any]] = []
    for item in rounds[-max(1, int(limit)):]:
        path = train_control.report_path(item["round"], run)
        stat = path.stat() if path.exists() else None
        out.append({
            "round": item["round"],
            "exists": bool(stat),
            "bytes": stat.st_size if stat else 0,
            "mtime": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds") if stat else None,
            "score": (item.get("score") or {}).get("score"),
            "baseline": item.get("baseline_score"),
            "promoted": bool(item.get("promoted")),
            "started_at": item.get("started_at"),
        })
    return out[::-1]


def read_report(round_no: int, run_dir: str | Path | None = None) -> str:
    path = train_control.report_path(round_no, _run_dir(run_dir))
    if not path.exists():
        path = write_round_report(round_no, run_dir)
    return path.read_text(encoding="utf-8")


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="训练报告存档")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--round", type=int, default=None, help="只生成某一轮")
    ap.add_argument("--backfill", type=int, default=0, help="回填最近 N 轮缺失报告")
    ap.add_argument("--overwrite", action="store_true", help="回填时覆盖已有文件")
    ap.add_argument("--print", dest="print_round", type=int, default=None, help="打印某轮报告")
    ap.add_argument("--list", action="store_true", help="列出存档状态")
    args = ap.parse_args()

    if args.round is not None:
        print(write_round_report(args.round, args.run_dir))
    if args.backfill:
        for path in backfill(args.backfill, args.run_dir, overwrite=args.overwrite):
            print(path)
    if args.print_round is not None:
        print(read_report(args.print_round, args.run_dir))
    if args.list:
        for item in list_reports(args.run_dir):
            print(json.dumps(item, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
