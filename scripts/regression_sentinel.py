r"""回归哨兵（不退化）：对固定回放集评分，对照基线，综合分下降 >= 阈值即报警。

定位（见 AUTONOMY.md 第 2 节）：综合分只是“没退化”的哨兵，不是“在进步”的证据。
本脚本不追分数、不扩评测集、不改任何训练参数，也不修改 qwen_tuning 下的 .py。

综合分口径与 ``qwen_tuning.self_train_loop.score_of`` 保持一致（只读对照，不复用其内部状态）：

    composite = 0.4 * factor_schema_rate + 0.6 * quality_mean

用法：
    # dry-run：不加载模型、不占 GPU；从最近一轮评测报告 / 指定报告 / 显式分数读当前分，
    #          只校验基线读取与阈值判定，结果照常落盘。
    .venv\Scripts\python.exe scripts\regression_sentinel.py --dry-run
    .venv\Scripts\python.exe scripts\regression_sentinel.py --dry-run --report data\reports\qwen_tuning\self_train\run_20261205_0848\eval_round_45.json
    .venv\Scripts\python.exe scripts\regression_sentinel.py --dry-run --score 0.83 --reason demo_drop

    # 真实评分（需 GPU，窗口外显式执行）：在固定回放集上评估当前适配器并对照基线。
    .venv\Scripts\python.exe scripts\regression_sentinel.py

    # 存档回放（不占 GPU）：训练线暂停时，用最近 12 轮存档分对照基线；最新一轮越线才报警。
    .venv\Scripts\python.exe scripts\regression_sentinel.py --archive-replay --reason weekly_archive_replay

退出码：0=未越线；2=触发退化报警；1=基线缺失 / 执行错误。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

#: 固定回放集：跨轮不变，题目变了分数不可比（见 qwen_tuning/eval_set.py）。
REPLAY_SET = ROOT / "data" / "qwen_tuning" / "factor_val_expanded.jsonl"
#: 首次基线登记（markdown 内写死基线综合分，供本脚本解析）。
BASELINE_FILE = ROOT / "reports" / "sentinel_baseline.md"
#: 哨兵自身日志：每次判定都落盘，不只 print 到控制台。
SENTINEL_LOG = ROOT / "data" / "logs" / "sentinel.log"
#: 看门狗事件流水（qwen_tuning/live_monitor.py、watchdog.py 只读参考其格式）。
WATCH_EVENTS = ROOT / "data" / "reports" / "qwen_tuning" / "self_train" / "watchdog" / "events.jsonl"
#: 本地告警日志（格式对齐 utils/anomaly_alerts.py）。
ALERT_DIR = ROOT / "data" / "alerts"
RUN_ROOT = ROOT / "data" / "reports" / "qwen_tuning" / "self_train"

MODEL = r"D:\Models\Qwen3.5-4B"
BEST_ADAPTER = ROOT / "data" / "models" / "qwen_tuning" / "self_train" / "best"
DEFAULT_THRESHOLD = 0.05


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def composite_of(report: dict[str, Any]) -> dict[str, float]:
    """与 self_train_loop.score_of 相同的综合分口径：schema 0.4 + 质量 0.6。"""
    factor = (report.get("by_task") or {}).get("factor_expr") or {}
    schema = float(factor.get("schema_rate") or 0)
    quality = float((report.get("quality") or {}).get("quality_mean") or 0)
    return {
        "score": round(0.4 * schema + 0.6 * quality, 4),
        "schema": round(schema, 4),
        "quality": round(quality, 4),
    }


def load_baseline() -> tuple[float | None, str]:
    """从基线 markdown 解析基线综合分；返回 (分数, 来源说明)。"""
    if not BASELINE_FILE.exists():
        return None, f"基线文件不存在: {BASELINE_FILE}"
    text = BASELINE_FILE.read_text(encoding="utf-8")
    m = re.search(r"基线综合分[^\d\n]*([0-9]+(?:\.[0-9]+)?)", text)
    if not m:
        return None, "基线文件中未解析到『基线综合分』数值"
    return float(m.group(1)), f"reports/sentinel_baseline.md ({m.group(1)})"


def latest_run_dir() -> Path | None:
    if not RUN_ROOT.exists():
        return None
    dirs = [p for p in RUN_ROOT.glob("run_*") if p.is_dir()]
    return max(dirs, key=lambda p: p.stat().st_mtime) if dirs else None


def read_latest_report(run_dir: Path | None) -> dict[str, Any] | None:
    """优先最新 eval_round_*.json；否则回退 rounds.jsonl 最近一条带 score 的记录。"""
    if not run_dir:
        return None
    evals = sorted(run_dir.glob("eval_round_*.json"), key=lambda p: p.stat().st_mtime)
    if evals:
        try:
            return json.loads(evals[-1].read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    rounds = run_dir / "rounds.jsonl"
    if rounds.exists():
        last: dict[str, Any] | None = None
        for line in rounds.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    row = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if row.get("score"):
                    last = row
        if last:
            score = last["score"]
            return {
                "by_task": {"factor_expr": {"schema_rate": score.get("schema", 0)}},
                "quality": {"quality_mean": score.get("quality", 0)},
                "_round": last.get("round"),
            }
    return None


def read_rounds(run_dir: Path, n: int) -> list[dict[str, Any]]:
    """读 ``rounds.jsonl`` 里最近 n 轮的综合分（只读，不加载模型）。

    口径与 :func:`composite_of` 一致；只取带 ``score`` 的行，坏行跳过不中断。
    """
    rounds = run_dir / "rounds.jsonl"
    if not rounds.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in rounds.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:  # noqa: BLE001  坏行不该让整次巡检失败
            continue
        score = row.get("score")
        if not isinstance(score, dict) or "score" not in score:
            continue
        rows.append({
            "round": row.get("round"),
            "composite": round(float(score["score"]), 4),
            "schema": round(float(score.get("schema", 0.0)), 4),
            "quality": round(float(score.get("quality", 0.0)), 4),
            "finished_at": row.get("finished_at"),
        })
    return rows[-n:] if n > 0 else rows


def archive_replay(run_dir: Path, n: int, threshold: float,
                   baseline: float) -> dict[str, Any]:
    """存档回放：不跑 GPU，只比对最近 n 轮存档分与基线（周度哨兵的暂停线替代口径）。

    判定口径：**最新一轮**越线才报警（历史轮次的越线早已被熔断/回滚处理，重复报是噪声），
    但把窗口内越线轮次数列出来，供人判断「降过的还没恢复」。
    """
    rows = read_rounds(run_dir, n)
    if not rows:
        return {"ok": False, "reason": "no_rounds", "rows": []}
    latest = rows[-1]
    worst = min(rows, key=lambda r: r["composite"])
    dropped = [r["round"] for r in rows if baseline - r["composite"] >= threshold]
    latest_drop = round(baseline - latest["composite"], 4)
    return {
        "ok": True,
        "rows": rows,
        "latest": latest,
        "worst": worst,
        "latest_drop": latest_drop,
        "dropped_rounds": dropped,
        "mean": round(sum(r["composite"] for r in rows) / len(rows), 4),
        "alert": latest_drop >= threshold,
        "run_dir": str(run_dir),
    }


def replay_meta() -> dict[str, Any]:
    if not REPLAY_SET.exists():
        return {"path": REPLAY_SET.name, "n": 0, "sha1": ""}
    raw = REPLAY_SET.read_bytes()
    n = len([ln for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip()])
    return {"path": REPLAY_SET.name, "n": n, "sha1": hashlib.sha1(raw).hexdigest()[:16]}


def append_sentinel_log(status: str, fields: dict[str, Any]) -> None:
    SENTINEL_LOG.parent.mkdir(parents=True, exist_ok=True)
    kv = " | ".join(f"{k}={v}" for k, v in fields.items())
    line = f"[{now_iso()}] {status} | {kv}\n"
    with SENTINEL_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)


def append_watch_event(payload: dict[str, Any]) -> None:
    """向看门狗事件流水追加一条回归事件（事件文件，不改 qwen_tuning 源码）。"""
    WATCH_EVENTS.parent.mkdir(parents=True, exist_ok=True)
    with WATCH_EVENTS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": now_iso(), **payload}, ensure_ascii=False) + "\n")


def append_alert_log(title: str, markdown: str) -> None:
    ALERT_DIR.mkdir(parents=True, exist_ok=True)
    alert_file = ALERT_DIR / f"alerts_{datetime.now().strftime('%Y%m')}.log"
    block = f"\n{'=' * 40}\n{now_iso()} | {title}\n{markdown}\n"
    with alert_file.open("a", encoding="utf-8") as fh:
        fh.write(block)


def run_real_eval(adapter: str | None, out_path: Path) -> dict[str, Any]:
    """在固定回放集上跑真实评分；需要 GPU，不在 dry-run 下执行。"""
    if not REPLAY_SET.exists():
        raise SystemExit(f"固定回放集不存在: {REPLAY_SET}")
    cmd: list[str] = [
        sys.executable, "-m", "qwen_tuning.evaluate",
        "--val", str(REPLAY_SET),
        "--model", MODEL,
        "--out", str(out_path),
    ]
    if adapter:
        cmd += ["--adapter", adapter]
    run_dir = latest_run_dir()
    if run_dir:
        seen = sorted(run_dir.glob("seen_before_round_*.json"), key=lambda p: p.stat().st_mtime)
        if seen:
            cmd += ["--seen", str(seen[-1])]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    return json.loads(out_path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="回归哨兵：固定回放集对照基线，越线报警")
    parser.add_argument("--dry-run", action="store_true",
                        help="不加载模型/不占 GPU，仅读取已有报告或显式分数做判定")
    parser.add_argument("--report", default=None, help="指定评测报告 JSON（dry-run 用）")
    parser.add_argument("--score", type=float, default=None, help="显式给定当前综合分（dry-run 演示判定用）")
    parser.add_argument("--adapter", default=None, help="真实评分时使用的适配器目录")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="综合分下降达到该值即报警（默认 0.05）")
    parser.add_argument("--reason", default="manual", help="本次判定来源标记，写进日志与事件")
    parser.add_argument("--archive-replay", type=int, nargs="?", const=12, default=None,
                        metavar="N",
                        help="存档回放（不占 GPU）：比对最近 N 轮（默认 12）存档分与基线，"
                             "周度哨兵在训练线暂停时的替代口径")
    args = parser.parse_args(argv)

    meta = replay_meta()
    baseline, baseline_source = load_baseline()

    if args.archive_replay is not None:
        run_dir = latest_run_dir()
        shared: dict[str, Any] = {
            "reason": args.reason,
            "mode": "archive-replay",
            "replay_set": meta["path"],
            "replay_n": meta["n"],
            "replay_sha1": meta["sha1"],
            "baseline_source": baseline_source,
            "threshold": args.threshold,
            "window": args.archive_replay,
        }
        if baseline is None or run_dir is None:
            tag = "BASELINE_MISSING" if baseline is None else "NO_RUN"
            append_sentinel_log(tag, shared)
            print(f"[{tag}] {baseline_source if baseline is None else '没有可回放的 run 目录'}")
            return 1
        res = archive_replay(run_dir, args.archive_replay, args.threshold, baseline)
        if not res["ok"]:
            append_sentinel_log("NO_ROUNDS", shared)
            print(f"[NO_ROUNDS] {run_dir.name} 的 rounds.jsonl 没有带 score 的轮次")
            return 1
        shared.update({
            "run": Path(res["run_dir"]).name,
            "rounds": len(res["rows"]),
            "round_first": res["rows"][0]["round"],
            "round_last": res["latest"]["round"],
            "latest": res["latest"]["composite"],
            "mean": res["mean"],
            "worst_round": res["worst"]["round"],
            "worst": res["worst"]["composite"],
            "baseline": baseline,
            "drop_latest": res["latest_drop"],
            "dropped_rounds": len(res["dropped_rounds"]),
            "dropped_tags": ",".join(str(r) for r in res["dropped_rounds"]) or "-",
        })
        print(f"run={shared['run']} window={shared['window']} baseline={baseline}")
        for row in res["rows"]:
            gap = round(baseline - row["composite"], 4)
            flag = "  <-- 越线" if gap >= args.threshold else ""
            print(f"  round {row['round']:>3} score={row['composite']:.4f} "
                  f"schema={row['schema']:.4f} quality={row['quality']:.4f} "
                  f"drop={gap:+.4f}{flag}")
        if res["alert"]:
            shared["verdict"] = "REGRESSION_ALERT"
            append_sentinel_log("ALERT", shared)
            append_watch_event({
                "action": "regression_alert",
                "reason": args.reason,
                "score": res["latest"]["composite"],
                "baseline": baseline,
                "drop": res["latest_drop"],
                "threshold": args.threshold,
                "replay_set": meta["path"],
                "replay_n": meta["n"],
                "mode": "archive-replay",
            })
            append_alert_log("回归哨兵报警（存档回放）", (
                f"## 🚨 回归退化报警（存档回放）\n"
                f"**时间**: {datetime.now():%m-%d %H:%M}\n"
                f"**run**: {shared['run']}｜窗口轮次 {shared['round_first']}~{shared['round_last']}\n"
                f"**最新综合分**: {res['latest']['composite']}（基线 {baseline}，"
                f"下降 {res['latest_drop']}）\n"
                f"**结论**: 最新一轮已越阈值 {args.threshold}，等待人工确认；"
                f"未自动回滚、未改训练参数。\n"
            ))
            print(f"[ALERT] latest={res['latest']['composite']} baseline={baseline} "
                  f"drop={res['latest_drop']} >= {args.threshold}")
            return 2
        shared["verdict"] = "OK"
        append_sentinel_log("OK", shared)
        print(f"[OK] 最新轮 {shared['round_last']} 分 {res['latest']['composite']}，"
              f"距基线 {res['latest_drop']:+.4f} < {args.threshold}；"
              f"窗口内越线轮次 {len(res['dropped_rounds'])} 个"
              f"（{shared['dropped_tags']}，均已由熔断/回滚处理，不重复报警）")
        return 0

    current: dict[str, float] | None = None
    current_source = ""

    if args.score is not None:
        current = {"score": round(args.score, 4), "schema": 0.0, "quality": 0.0}
        current_source = f"--score {args.score}"
    elif args.report:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        current = composite_of(report)
        current_source = f"report={Path(args.report).name}"
    elif args.dry_run:
        report = read_latest_report(latest_run_dir())
        if report is not None:
            current = composite_of(report)
            round_tag = report.get("_round")
            current_source = f"latest_eval_report" + (f" round={round_tag}" if round_tag else "")
        else:
            current_source = "dry-run: 未找到可用评测报告"
    else:
        out_path = RUN_ROOT / f"sentinel_eval_{datetime.now():%Y%m%d_%H%M%S}.json"
        adapter = args.adapter or (str(BEST_ADAPTER) if BEST_ADAPTER.exists() else None)
        report = run_real_eval(adapter, out_path)
        current = composite_of(report)
        current_source = f"real_eval out={out_path.name}"

    fields: dict[str, Any] = {
        "reason": args.reason,
        "mode": "dry-run" if args.dry_run else "real",
        "replay_set": meta["path"],
        "replay_n": meta["n"],
        "replay_sha1": meta["sha1"],
        "current_source": current_source,
        "baseline_source": baseline_source,
        "threshold": args.threshold,
    }

    if baseline is None:
        fields["current"] = current["score"] if current else "n/a"
        append_sentinel_log("BASELINE_MISSING", fields)
        print(f"[BASELINE_MISSING] {baseline_source}")
        return 1

    if current is None:
        fields["baseline"] = baseline
        append_sentinel_log("NO_SCORE", fields)
        print("[NO_SCORE] 未取得当前分数，未做判定；详见 sentinel.log")
        return 1

    drop = round(baseline - current["score"], 4)
    fields.update({
        "current": current["score"],
        "schema": current["schema"],
        "quality": current["quality"],
        "baseline": baseline,
        "drop": drop,
    })
    alert = drop >= args.threshold

    if alert:
        fields["verdict"] = "REGRESSION_ALERT"
        append_sentinel_log("ALERT", fields)
        append_watch_event({
            "action": "regression_alert",
            "reason": args.reason,
            "score": current["score"],
            "baseline": baseline,
            "drop": drop,
            "threshold": args.threshold,
            "replay_set": meta["path"],
            "replay_n": meta["n"],
            "mode": "dry-run" if args.dry_run else "real",
        })
        markdown = (
            f"## 🚨 回归退化报警\n"
            f"**时间**: {datetime.now():%m-%d %H:%M}\n"
            f"**回放集**: {meta['path']} (n={meta['n']}, sha1={meta['sha1']})\n"
            f"**当前综合分**: {current['score']}（schema={current['schema']}, quality={current['quality']}）\n"
            f"**基线综合分**: {baseline}\n"
            f"**下降**: {drop}（阈值 {args.threshold}）\n"
            f"**结论**: 综合分下降 ≥{args.threshold}，判定退化，等待人工确认；"
            f"未自动回滚、未改训练参数、未扩评测集。\n"
        )
        append_alert_log("回归哨兵报警", markdown)
        print(f"[ALERT] current={current['score']} baseline={baseline} drop={drop} >= {args.threshold}")
        print("事件已追加到 watchdog/events.jsonl，告警已写入 data/alerts/ 与 sentinel.log")
        return 2

    fields["verdict"] = "OK"
    append_sentinel_log("OK", fields)
    print(f"[OK] current={current['score']} baseline={baseline} drop={drop} < {args.threshold}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
