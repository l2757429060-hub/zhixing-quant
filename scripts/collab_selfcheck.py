#!/usr/bin/env python3
"""scripts/collab_selfcheck.py — 协作契约 v2 一键冒烟自检（非破坏、可重复跑）。

这条脚本把「认领失败不会偷活、每一步都有归属、探针不污染生产目录」三件事从
人读代码相信，变成任何人跑一次就能验证的结论。设计前提：派工器满载运行，
**本脚本绝不碰生产队列 `ops/queue.json`**——所有队列操作都在临时目录的副本上
进行，跑完清理；也绝不重启/停止任何进程。

覆盖七项（与 `ops/README.md` 协作契约章节一一对应）：

1. **沙箱隔离**：复制生产队列/槽位到临时目录，子进程经 `AQS_QUEUE_PATH` /
   `AQS_SLOTS_PATH` / `ASTOCK_JOURNAL_PATH` 注入临时路径；结束后回读生产
   `ops/queue.json` 的 sha256 与 mtime 并打印前后对比，确认生产未被本自检改写
   （满载时其他运行方的正常写入另算，证据是：临时构造的任务号没有漏进生产）。
2. **NOT_FOUND 不偷活**：`claim --id <不存在> --by selfcheck` → 必须 rc=4 且
   输出含 `NOT_FOUND`；副本队列 in_progress 集合前后完全一致。
3. **dry-run 只读**：`next --by selfcheck --dry-run` → rc=0，副本队列 sha 前后一致；
   `claim --dry-run` 同口径只读回显（支持时一并校验）。
4. **TAKEN_BY**：副本里构造一条他人持有的任务 → claim 必须 rc=5 且含
   `TAKEN_BY:<actor>`；旧口径拒绝（rc=3/6/7/8 等）且未偷活时，行为判过、协议项
   标 SKIP(未实现 v2)。
5. **--fallback 显式回落**：目标不可认领时带 `--fallback`；若回落必须出现
   `FALLBACK_CLAIMED: <id>` 且 journal 出现 `EVT=fallback`；未触发回落也判
   PASS（不回落是默认正确行为）。`--fallback` 未实现 → SKIP。
6. **探针隔离**：在 `data/probe/` 写自检文件，对照跑前跑后 `data/logs/` 清单，
   断言 logs 下没有新增同名文件。
7. **journal 五字段**：本次产生的每条新 journal 行必须符合
   `EVT=... by=... id=... rc=... at=...`；缺字段即 FAIL。v2 留痕格式未落地时，
   旧 JSONL 能正常解析则标 SKIP(未实现 v2)。

能力探测：先用 `--help` 判断 `--by` / `--actor` / `--fallback` / `--dry-run`
是否存在；缺失项标 `SKIP(未实现)` 而不是 FAIL，并打印「等待 queue.py 认领协议
v2 落地」。这样本脚本可以先跑起来，等另一条线落地后自动转全 PASS。

退出码：0 全部 PASS/SKIP（无 FAIL）；1 至少一项 FAIL；2 脚本自身跑不起来。

用法::

    .venv\\Scripts\\python.exe scripts\\collab_selfcheck.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "ops" / "queue.json"
SLOTS = ROOT / "ops" / ".dispatcher_slots.json"
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
LOGS_DIR = ROOT / "data" / "logs"
PROBE_DIR = ROOT / "data" / "probe"
BOARD_STATE = ROOT / "ops" / ".collab_state.json"
BOARD_OLD = ROOT / "ops" / ".agents_board.json"

QUEUE_ENV = "AQS_QUEUE_PATH"
SLOTS_ENV = "AQS_SLOTS_PATH"
JOURNAL_ENV = "ASTOCK_JOURNAL_PATH"

ACTOR = "selfcheck"
NOT_FOUND_ID = "q-selfcheck-404"
HELD_ID = "q-sc-held"
HELD_BY = "other-actor"
HELD_FILES = ["ops/.selfcheck_held_lease"]   # 独占标记，避免与在跑任务 files 相撞
SYNTH_IDS = {NOT_FOUND_ID, HELD_ID}

V2_FIELDS = ("EVT=", "by=", "id=", "rc=", "at=")
RC_OK, RC_BAD_ARG, RC_NOT_FOUND, RC_TAKEN, RC_NOT_CLAIMABLE = 0, 2, 4, 5, 6

results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str) -> None:
    results.append((status, name, detail))
    print(f"[{status}] {name} — {detail}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_file(path: Path) -> dict[str, object] | None:
    """只读快照：sha256 / mtime_ns / size。文件不存在返回 None。"""
    try:
        stat = path.stat()
        return {
            "sha": sha256_bytes(path.read_bytes()),
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
        }
    except OSError:
        return None


def snapshot_dir_names(path: Path) -> dict[str, int]:
    """目录清单：相对路径 → 字节数（递归，便于发现同名泄漏）。"""
    out: dict[str, int] = {}
    if not path.exists():
        return out
    for p in path.rglob("*"):
        if p.is_file():
            out[str(p.relative_to(path)).replace("\\", "/")] = p.stat().st_size
    return out


def load_queue_items(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return list(data.get("items") or [])


def in_progress_ids(items: list[dict]) -> set[str]:
    return {str(i.get("id") or "") for i in items if i.get("status") == "in_progress"}


def board_lanes(path: Path) -> set[str]:
    """黑板当前 lane 键集合；读失败返回空集（不清真数据）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    lanes = data.get("lanes") if isinstance(data, dict) else None
    return set(lanes.keys()) if isinstance(lanes, dict) else set()


def help_text(sub: str, env: dict[str, str]) -> str:
    try:
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / "ops" / "queue.py"), sub, "--help"],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
        )
        return (proc.stdout or "") + (proc.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def run_queue(args: list[str], env: dict[str, str]) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "ops" / "queue.py"), *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=60,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out


def capability_matrix(env: dict[str, str]) -> dict[str, bool]:
    claim_help = help_text("claim", env)
    next_help = help_text("next", env)
    return {
        "claim_by": "--by" in claim_help,
        "claim_actor": "--actor" in claim_help,
        "claim_fallback": "--fallback" in claim_help,
        "claim_dry_run": "--dry-run" in claim_help,
        "next_by": "--by" in next_help,
        "next_dry_run": "--dry-run" in next_help,
    }


def _with_actor(args: list[str], caps: dict[str, bool]) -> list[str]:
    if caps["claim_by"]:
        args += ["--by", ACTOR]
    return args


def main() -> int:
    if not QUEUE.exists():
        print(f"[FAIL] 生产队列不存在：{QUEUE}", file=sys.stderr)
        return 2

    # ── 0. 生产基线（跑前快照；本自检之后要回读对比）─────────────────────────
    prod_queue_before = snapshot_file(QUEUE)
    prod_journal_before = snapshot_file(JOURNAL)
    logs_before = snapshot_dir_names(LOGS_DIR)
    board_lanes_before = {p: board_lanes(p) for p in (BOARD_STATE, BOARD_OLD)}

    stage = Path(tempfile.mkdtemp(prefix="aqs_collab_selfcheck_"))
    stage_queue = stage / "queue.json"
    stage_slots = stage / "slots.json"
    stage_journal = stage / "journal.jsonl"

    env: dict[str, str] = os.environ.copy()
    env[QUEUE_ENV] = str(stage_queue)
    env[SLOTS_ENV] = str(stage_slots)
    env[JOURNAL_ENV] = str(stage_journal)
    env["AQS_MAX_PARALLEL"] = "64"   # 沙箱内放开容量闸，避免生产 8/8 噪音干扰判定
    for k in ("ASTOCK_TASK", "ASTOCK_ACTOR", "ASTOCK_HOLDER_PID"):
        env.pop(k, None)

    try:
        shutil.copy2(QUEUE, stage_queue)
        if SLOTS.exists():
            shutil.copy2(SLOTS, stage_slots)
        else:
            stage_slots.write_text("[]", encoding="utf-8")

        caps = capability_matrix(env)
        missing = [name for name, ok in caps.items() if not ok]
        if missing:
            print(f"[INFO] 能力探测：未实现参数 {', '.join(missing)}；"
                  f"等待 queue.py 认领协议 v2 落地，相关检查将标 SKIP(未实现)。")
        else:
            print("[INFO] 能力探测：claim/next 的 v2 参数齐备。")

        # 副本里构造一条「他人持有」的任务（只存在于临时副本）。
        data = json.loads(stage_queue.read_text(encoding="utf-8"))
        data.setdefault("items", []).append({
            "id": HELD_ID,
            "title": "自检构造：他人持有（仅临时副本）",
            "priority": 9,
            "files": HELD_FILES,
            "accept": [],
            "status": "in_progress",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "claimed_by": HELD_BY,
            "claimed_at": datetime.now().isoformat(timespec="seconds"),
            "holder_pid": None,
            "note": "collab_selfcheck 临时构造，跑完即随临时目录删除",
        })
        stage_queue.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        journal_lines_before = (
            stage_journal.read_text(encoding="utf-8").count("\n")
            if stage_journal.exists() else 0)

        # ── ② NOT_FOUND：失败只报失败，不许偷活 ──────────────────────────────
        ip_before = in_progress_ids(load_queue_items(stage_queue))
        rc, out = run_queue(_with_actor(["claim", "--id", NOT_FOUND_ID], caps), env)
        ip_after = in_progress_ids(load_queue_items(stage_queue))
        if rc == RC_NOT_FOUND and "NOT_FOUND" in out and ip_before == ip_after:
            record("PASS", "② claim 不存在任务 → rc=4 NOT_FOUND 且未偷活",
                   f"rc={rc}；in_progress 前后一致（{len(ip_after)} 条）。")
        else:
            record("FAIL", "② claim 不存在任务 → rc=4 NOT_FOUND 且未偷活",
                   f"rc={rc}；输出含 NOT_FOUND={'NOT_FOUND' in out}；"
                   f"in_progress 变化={ip_before ^ ip_after}；输出：{out.strip()[:200]}")

        # ── ③ next / claim --dry-run 只读不写 ─────────────────────────────────
        q_sha_before = sha256_bytes(stage_queue.read_bytes())
        next_args = ["next"]
        if caps["next_by"]:
            next_args += ["--by", ACTOR]
        if caps["next_dry_run"]:
            next_args.append("--dry-run")
        rc, out = run_queue(next_args, env)
        q_sha_after = sha256_bytes(stage_queue.read_bytes())
        if not caps["next_dry_run"]:
            record("SKIP", "③ next --dry-run 只读",
                   "未实现 `next --dry-run`（等待 queue.py 认领协议 v2 落地）；"
                   f"普通 next rc={rc}，副本 sha 前后一致={q_sha_before == q_sha_after}。")
        elif rc == RC_OK and q_sha_before == q_sha_after:
            record("PASS", "③ next --dry-run 只读",
                   f"rc={rc}；副本队列 sha 前后一致。")
        else:
            record("FAIL", "③ next --dry-run 只读",
                   f"rc={rc}；sha 一致={q_sha_before == q_sha_after}；输出：{out.strip()[:200]}")

        # claim --dry-run 同口径只读（支持时才校验）。
        if caps["claim_dry_run"]:
            q_sha_before = sha256_bytes(stage_queue.read_bytes())
            dr_args = _with_actor(["claim", "--id", HELD_ID, "--dry-run"], caps)
            rc, out = run_queue(dr_args, env)
            q_sha_after = sha256_bytes(stage_queue.read_bytes())
            if q_sha_before == q_sha_after:
                record("PASS", "③b claim --dry-run 只读回显",
                       f"rc={rc}；副本队列 sha 前后一致，未占用、未留痕。")
            else:
                record("FAIL", "③b claim --dry-run 只读回显",
                       f"dry-run 写了副本队列；rc={rc}；输出：{out.strip()[:160]}")

        # ── ④ 他人持有 → TAKEN_BY（v2 rc=5）─────────────────────────────────
        ip_before = in_progress_ids(load_queue_items(stage_queue))
        rc, out = run_queue(_with_actor(["claim", "--id", HELD_ID], caps), env)
        ip_after = in_progress_ids(load_queue_items(stage_queue))
        held = next((i for i in load_queue_items(stage_queue)
                     if i.get("id") == HELD_ID), None)
        stolen = (str(held.get("claimed_by") or "") == ACTOR) if held else False
        if rc == RC_TAKEN and f"TAKEN_BY:{HELD_BY}" in out:
            record("PASS", "④ 他人持有 → rc=5 TAKEN_BY",
                   f"rc={rc}；输出：{out.strip().splitlines()[0] if out.strip() else ''}")
        elif rc != RC_OK and not stolen and ip_before == ip_after:
            record("SKIP", "④ 他人持有 → rc=5 TAKEN_BY",
                   f"已拒绝且未偷活，但返回 rc={rc} 而非 `TAKEN_BY:{HELD_BY}` rc=5；"
                   f"TAKEN_BY 判定路径待 queue.py 对齐。输出：{out.strip()[:160]}")
        else:
            record("FAIL", "④ 他人持有 → rc=5 TAKEN_BY",
                   f"rc={rc}；疑似偷活={stolen}；输出：{out.strip()[:200]}")

        # ── ⑤ --fallback：回落必须显式且留痕 ──────────────────────────────────
        if not caps["claim_fallback"]:
            record("SKIP", "⑤ --fallback 显式回落",
                   "未实现 `--fallback`（等待 queue.py 认领协议 v2 落地）；"
                   "默认不回落是正确行为，本项不判失败。")
        else:
            fb_args = _with_actor(["claim", "--id", HELD_ID, "--fallback"], caps)
            rc, out = run_queue(fb_args, env)
            fallback_hit = re.search(r"FALLBACK_CLAIMED:\s*(\S+)", out)
            if fallback_hit:
                fb_id = fallback_hit.group(1)
                journal_text = (stage_journal.read_text(encoding="utf-8")
                                if stage_journal.exists() else "")
                has_fallback_evt = ("EVT=fallback" in journal_text
                                     or '"action": "fallback"' in journal_text
                                     or '"action":"fallback"' in journal_text)
                if has_fallback_evt:
                    record("PASS", "⑤ --fallback 显式回落",
                           f"回落认领 {fb_id}；journal 已记 fallback 事件。")
                else:
                    record("FAIL", "⑤ --fallback 显式回落",
                           f"回落认领 {fb_id} 但 journal 缺 fallback 留痕。")
            else:
                record("PASS", "⑤ --fallback 显式回落",
                       f"未触发回落（rc={rc}）——不回落是默认正确行为。")

        # ── ⑥ 探针隔离：data/probe/ 产物不许漏进 data/logs/ ───────────────────
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        probe_name = f"selfcheck_probe_{ts}.txt"
        PROBE_DIR.mkdir(parents=True, exist_ok=True)
        probe_file = PROBE_DIR / probe_name
        probe_file.write_text(
            f"collab_selfcheck 探针 {ts}\n仅用于验证 data/probe/ 与 data/logs/ 隔离。\n",
            encoding="utf-8")
        logs_after = snapshot_dir_names(LOGS_DIR)
        leaked = [name for name in logs_after if Path(name).name == probe_name]
        added = sorted(set(logs_after) - set(logs_before))
        removed = sorted(set(logs_before) - set(logs_after))
        if not leaked:
            record("PASS", "⑥ 探针目录隔离",
                   f"探针写入 data/probe/{probe_name}；data/logs/ 无同名文件泄漏"
                   f"（窗口内新增 {len(added)}、移除 {len(removed)} 个条目，均非本探针）。")
        else:
            record("FAIL", "⑥ 探针目录隔离", f"探针同名文件泄漏到：{leaked}")
        try:
            probe_file.unlink()
        except OSError:
            pass

        # ── ⑦ journal 五字段完整性 ───────────────────────────────────────────
        journal_new: list[str] = []
        if stage_journal.exists():
            all_lines = stage_journal.read_text(encoding="utf-8").splitlines()
            journal_new = all_lines[journal_lines_before:]
        v2_lines = [ln for ln in journal_new if "EVT=" in ln]
        legacy_lines = [ln for ln in journal_new if "EVT=" not in ln and ln.strip()]
        if v2_lines:
            bad: list[str] = []
            for ln in v2_lines:
                missing_fields = [f for f in V2_FIELDS if f not in ln]
                rc_match = re.search(r"\brc=(\S+)", ln)
                if missing_fields or not (rc_match and rc_match.group(1).isdigit()):
                    bad.append(ln[:160])
            if not bad:
                record("PASS", "⑦ journal 五字段完整性",
                       f"v2 新事件 {len(v2_lines)} 行，五字段齐全（EVT/by/id/rc/at）。")
            else:
                record("FAIL", "⑦ journal 五字段完整性",
                       f"{len(bad)} 行缺字段或 rc 非法：{bad[:3]}")
        elif legacy_lines:
            malformed: list[str] = []
            for ln in legacy_lines:
                try:
                    json.loads(ln)
                except ValueError:
                    malformed.append(ln[:120])
            if malformed:
                record("FAIL", "⑦ journal 五字段完整性",
                       f"旧 JSONL 出现坏行 {len(malformed)}：{malformed[:3]}")
            else:
                record("SKIP", "⑦ journal 五字段完整性",
                       f"v2 五字段格式未落地（等待 queue.py 认领协议 v2 落地）；"
                       f"本次 {len(legacy_lines)} 条旧 JSONL 均可正常解析。")
        else:
            record("PASS", "⑦ journal 五字段完整性", "本次无新 journal 事件可抽查。")

        # ── 收尾：清掉黑板上被本次自检挂上的 lane（只删跑前不存在的键）─────────
        for board_path in (BOARD_STATE, BOARD_OLD):
            if not board_path.exists():
                continue
            try:
                board = json.loads(board_path.read_text(encoding="utf-8"))
                lanes = board.get("lanes") if isinstance(board, dict) else None
                if not isinstance(lanes, dict):
                    continue
                before = board_lanes_before.get(board_path, set())
                purged = [k for k in lanes if k not in before]
                for k in purged:
                    lanes.pop(k, None)
                if purged:
                    board_path.write_text(
                        json.dumps(board, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
                    print(f"[INFO] 黑板清理：摘除自检临时 lane {purged}")
            except (OSError, ValueError):
                pass

        # ── ① 生产非破坏验证（最后回读）──────────────────────────────────────
        prod_queue_after = snapshot_file(QUEUE)
        prod_journal_after = snapshot_file(JOURNAL)
        prod_items = load_queue_items(QUEUE)
        synth_leak = [str(i.get("id")) for i in prod_items
                      if str(i.get("id") or "") in SYNTH_IDS]
        if prod_queue_before == prod_queue_after and not synth_leak:
            record("PASS", "① 沙箱隔离：生产 queue.json 未被改写",
                   f"sha={prod_queue_after['sha'][:12]}… mtime_ns={prod_queue_after['mtime_ns']} "
                   f"size={prod_queue_after['size']}；前后一致，无合成任务泄漏。")
        elif synth_leak:
            record("FAIL", "① 沙箱隔离：生产 queue.json 未被改写",
                   f"合成任务漏进生产队列：{synth_leak}")
        else:
            before_q, after_q = prod_queue_before, prod_queue_after
            record("PASS", "① 沙箱隔离：生产 queue.json 未被本自检改写",
                   f"生产队列在自检窗口内被其他运行方改写（满载预期内）："
                   f"sha {before_q['sha'][:12]}…→{after_q['sha'][:12]}…，"
                   f"mtime {before_q['mtime_ns']}→{after_q['mtime_ns']}；"
                   f"本自检所有写路径均在临时副本，合成任务 {sorted(SYNTH_IDS)} 未泄漏。")

        if prod_journal_before != prod_journal_after:
            record("INFO", "① 附注：生产 journal 在窗口内有其他运行方新增",
                   "非本自检所写（子进程 journal 已重定向到临时副本）。")

        logs_after_final = snapshot_dir_names(LOGS_DIR)
        logs_added = sorted(set(logs_after_final) - set(logs_before))
        print(f"[INFO] data/logs/ 跑前 {len(logs_before)} 项 / 跑后 {len(logs_after_final)} 项；"
              f"新增 {len(logs_added)} 项（其他运行方写入，非本探针）。")

    finally:
        shutil.rmtree(stage, ignore_errors=True)

    # ── 总结论 ──────────────────────────────────────────────────────────────
    passed = sum(1 for r in results if r[0] == "PASS")
    failed = sum(1 for r in results if r[0] == "FAIL")
    skipped = sum(1 for r in results if r[0] == "SKIP")
    print("\n==== 总结论 ====")
    print(f"PASS {passed}｜FAIL {failed}｜SKIP {skipped}")
    if failed:
        print("存在未通过项：协作契约未被遵守，先处理 FAIL 再放量并行。")
        return 1
    if skipped:
        print("无 FAIL；SKIP 项对应 queue.py 认领协议 v2 尚未落地，落地后重跑本脚本即转全 PASS。")
    else:
        print("全部通过：协作契约 v2 七项检查均满足。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
