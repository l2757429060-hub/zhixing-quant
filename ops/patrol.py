"""ops/patrol.py — 保底巡查：每 3 小时体检一次，确认 8 个槽位真的在干活。

为什么需要它（watchdog 管不到的那一半）：
    AStock-Watchdog 每 29 分钟只管「派工器心跳停没停」。心跳正常但活没在干，
    它看不出来。三种半死状态：
    ① 派工器活着、槽位却空着不去补（有货没人干）；
    ② 队列里全是 defer 到几小时后的活，白天干耗（有槽没货）；
    ③ 进程死了、槽位/锁还挂着（占着位置不干活）。
    这三种都不会让心跳变红，但会让「8 路并行」退化成「看着像 8 路」。

判据（任一条不满足 = 没在干活）：
    - 派工器心跳 ≤ GUARD_STALE（900s）
    - 在跑槽位数 ≥ min(MAX_PARALLEL, 在跑 + 可干)  ← 有货就该满槽
    - git 写锁没被僵尸占着（state 取自 `gitlock status --json`：stale / pid_reused）
    - 没有 claimed_at 超过 180 分钟的在跑任务（那是卡死，不是干活）

能自动修的四样（都复用已有机制，幂等）：
    复活派工器（dispatcher.revive，自带停机开关/冷却/失败上限保护）
    催醒（touch .dispatcher_wake，让 FAST_TICK 立刻补位）
    补货（queue refill，把池子里的 open 转成可干）
    回收死进程槽（reap_slots，只摘 pid 不活的）

修不了的三样（只记账等人看，绝不自动 release）：
    卡死任务（可能真在跑长作业，踢掉会丢活）
    补货后仍无货（说明池子真空了，该拆准备件或加活）
    预算烧尽（今日唤起达上限，得等明天或调预算）

用法：
    python ops/patrol.py                 # 查一次，该修就修
    python ops/patrol.py --dry-run       # 只打印，不动手
    python ops/patrol.py --json          # 机器可读（给别的脚本/看板）
退出码：0 正常｜1 有 WARN 但已处理｜2 需要人看
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
OPS = Path(__file__).resolve().parent
sys.path.insert(0, str(OPS))

import dispatcher as D  # noqa: E402 — 要先加 sys.path
import proc as P  # noqa: E402 — 子进程隐藏窗口统一助手

DEAD_MIN = 180          # 在跑超过 3 小时没动静 = 可疑卡死
LONG_DEFER_H = 4        # defer 超过 4 小时算「远期货」，占比过高说明供给堆在晚上
GITLOCK_TIMEOUT = 20    # `gitlock status --json` 一次最多等 20s（正常 <1s）；超时按「查不到」处理
# state → 中文标签：判定权在 gitlock，patrol 只负责翻译，不自造状态
LOCK_STATE_LABELS = {
    "healthy": "正常",
    "stale": "疑似僵尸（可回收）",
    "pid_reused": "疑似僵尸（pid 复用）",
    "pid_reused_young": "复用宽限内·不抢",
    "pid_missing": "持有者已退出·待回收",
    "unknown": "查不到",
}
JOURNAL = ROOT / "data" / "logs" / "patrol.log"
LAST = ROOT / "data" / "logs" / ".patrol_last.json"
GAP_MIN = 180          # 预算没批完：3 小时一次就够
GAP_MIN_BOOST = 60     # 预算批完（降速续跑）：加密到 1 小时一次


def _load(name: str):
    """按文件路径加载 ops 下的兄弟模块（避免 import queue 撞 stdlib）。"""
    path = OPS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"astock_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ledger():
    """决策台账兄弟模块（decision_ledger.py）；不存在或坏掉时返回 None，巡逻不许因此退出。

    冻结签名：``tally_line() -> str``、``tally() -> dict`` 含 open_a/oldest_days/auto_b/unlogged。
    """
    try:
        import decision_ledger as DL  # sibling，OPS 已在 sys.path
        return DL
    except Exception:  # noqa: BLE001 —— 台账未就绪属于降级，不是故障
        return None


def _stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _age_min(iso: str | None) -> float | None:
    if not iso:
        return None
    try:
        return round((datetime.now() - datetime.fromisoformat(iso)).total_seconds() / 60, 1)
    except (TypeError, ValueError):
        return None


def _gitlock_payload() -> tuple[dict | None, str]:
    """调 gitlock 的机器可读合同：``python ops/gitlock.py status --json``。

    锁口径只留一处（q-532）：patrol 不再自带文本解析，也不再抄 300/600 两个阈值——
    state / age / reclaimable / thresholds 全从 payload 读，gitlock 改口径 patrol 自动跟上。
    走子进程而不是 import gitlock，是为了把合同钉在 CLI 上：q-515 承诺 ``--json`` 的
    stdout **只有一行 JSON**，混进一句中文解释这里就解析失败——这正是要巡检盯住的东西。
    ASTOCK_GITLOCK_PATH / ASTOCK_GITLOCK_JOURNAL 原样继承，测试注入临时锁照旧生效。

    返回 (payload, "") 成功；(None, 原因) 失败。CLI 起不来时退到进程内 ``status_payload()``
    ——仍是同一份 gitlock 合同与同一套判定，不存在第二套解析。
    """
    cmd = [sys.executable, str(OPS / "gitlock.py"), "status", "--json"]
    err = ""
    try:
        proc = P.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                     encoding="utf-8", errors="replace", timeout=GITLOCK_TIMEOUT)
        if proc.returncode != 0:
            err = f"rc={proc.returncode} {(proc.stderr or '').strip()[:120]}"
        else:
            raw = (proc.stdout or "").strip()
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = None
            if isinstance(payload, dict) and "state" in payload:
                return payload, ""
            err = f"stdout 不是 status 合同（应为一行 JSON）：{raw[:120]!r}"
    except (OSError, subprocess.SubprocessError, ValueError) as exc:   # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    try:
        return _load("gitlock").status_payload(), ""
    except Exception as exc:   # noqa: BLE001 —— 两路都失败：锁状态未知，但巡查不许因此崩
        return None, f"{err}｜进程内回落也失败：{type(exc).__name__}: {exc}"


def _git_lock() -> dict:
    """git 写锁现状（只读，不删——回收是 acquire/reclaim 的事）。

    只翻译不判定：state / age / pid / owner / reclaimable / reason / thresholds 原样取自
    gitlock ``status --json``，patrol 不拿 age 跟任何本地阈值比（q-532 删掉的就是第二份口径）。
    返回 held / state / pid / by / age / alive / reclaimable / reason / warn_at / stale / source。
    """
    payload, err = _gitlock_payload()
    if payload is None:
        return {"held": None, "state": "unknown", "error": err,
                "source": "gitlock status --json"}
    th = payload.get("thresholds") or {}
    return {
        "held": bool(payload.get("held")),
        "state": payload.get("state"),
        "pid": payload.get("pid"),
        "by": payload.get("owner"),
        "age": payload.get("age"),
        "alive": payload.get("alive"),
        "reclaimable": bool(payload.get("reclaimable")),
        "reason": payload.get("reason"),
        "warn_at": th.get("warn_at"),
        "stale": th.get("stale"),
        "source": "gitlock status --json",
    }


def _lock_findings(lock: dict) -> dict:
    """把 gitlock 的 state 翻成巡查要说的话：判定权在 gitlock，这里只翻译。

    只有 stale / pid_reused 进 warns（含「僵尸」字样，verdict 据此判需人看）；
    pid_missing / pid_reused_young 只进 notes——patrol 从不 release，喊得再响也没用。
    """
    warns: list[str] = []
    notes: list[str] = []
    state = lock.get("state")
    if state == "unknown":
        warns.append(f"git 写锁状态查不到（gitlock status --json 失败：{lock.get('error')}），"
                     f"本轮无法核对谁在持锁")
        return {"warns": warns, "notes": notes}
    if not lock.get("held"):
        return {"warns": warns, "notes": notes}
    age = lock.get("age")
    age_txt = f"{age:.0f}s" if isinstance(age, (int, float)) else "时长未知"
    pid = lock.get("pid")
    who = f"pid {pid if pid is not None else '?'} by {lock.get('by') or '未署名'}"
    if state in ("stale", "pid_reused"):
        warns.append(f"git 写锁被占 {age_txt}（{who}）：{lock.get('reason') or state}"
                     f"——疑似僵尸（超 {lock.get('stale')}s 回收线，下一次 acquire 会抢）")
    elif state == "pid_reused_young":
        notes.append(f"git 写锁 {age_txt}（{who}）pid 复用但还在 {lock.get('warn_at')}s 宽限内，只观察不抢")
    elif state == "pid_missing":
        notes.append(f"git 写锁 {age_txt}（{who}）持有者已退出；gitlock 不单独抢这类锁，"
                     f"超 {lock.get('stale')}s 才自动回收——期间提交会被挡，只报不抢")
    return {"warns": warns, "notes": notes}


def collect(*, do_fix: bool, dry_run: bool) -> dict:
    now = datetime.now()
    report: dict = {"at": _stamp(), "actions": [], "warns": [], "notes": []}

    # 1. 派工器
    alive = D.alive()
    report["dispatcher"] = {
        "alive": alive,
        "pid": D.read_pid(),
        "heartbeat": D.heartbeat_age(),
    }

    # 2. 槽位（死进程先摘掉；dry-run 只算不写）
    raw_slots = D.load_slots()
    if do_fix:
        slots = D.reap_slots(raw_slots)
    else:
        slots = [s for s in raw_slots if D._pid_alive(int(s.get("pid") or 0))]
    report["slots"] = {"running": len(slots), "max": D.MAX_PARALLEL,
                       "pids": [s.get("pid") for s in slots]}

    # 3. 队列
    st = D.read_state(ROOT)
    report["queue"] = st

    q = _load("queue")
    data = q.load()
    items = data.get("items") or []
    running_items = [i for i in items if i.get("status") == "in_progress"]
    report["running_tasks"] = [i.get("id") for i in running_items]

    # 饥荒告警（b-120）：复用 plan.famine_alert 同一函数；dry-run 不落台账/日志副作用
    try:
        plan = _load("plan")
        fam = plan.famine_alert(warn=do_fix and not dry_run)
        report["famine"] = {
            "famine": fam["famine"], "logged": fam["logged"],
            "claimable": fam["view"]["claimable"], "refillable": fam["view"]["refillable"],
            "ready": fam["view"]["ready"], "floor": fam["view"]["floor"],
        }
    except Exception as exc:  # noqa: BLE001 —— 饥荒判定坏了不能拖垮巡查
        report["famine"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 卡死可疑（只报，不 release）
    for i in running_items:
        age = _age_min(i.get("claimed_at"))
        if age is not None and age > DEAD_MIN:
            report["warns"].append(
                f"{i.get('id')} 认领 {int(age)} 分钟没动静（> {DEAD_MIN}），可能是卡死，但我不会踢——需人看")

    # 远期货占比
    fut = [i for i in items if i.get("status") == "pending"
           and (_age_min(i.get("defer_until")) is not None and _age_min(i.get("defer_until")) < -60 * LONG_DEFER_H)]
    if len(fut) >= 6:
        report["notes"].append(
            f"{len(fut)} 条 pending defer 到 {LONG_DEFER_H} 小时以外，白天供给会断——该拆准备件")

    # 4. 今日预算
    try:
        sdata = D.load_state()
        launches = D.launches_today(sdata, now)
        # 派工器实际用的是 state 里记的 budget_today（可能被 --max-per-day 覆盖成 128）；
        # 没有才回落到自适应公式。
        budget = int(sdata.get("budget_today") or 0) or \
            D._sibling("orchestrator").daily_budget(now, st.get("claimable", 0))
        report["today"] = {"launches": launches, "budget": budget}
    except Exception as exc:  # noqa: BLE001 — 预算算不出来不该让巡查崩
        report["today"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 5. git 锁（只报不抢：回收是 acquire/reclaim 的事；state/阈值全取自 gitlock）
    lock = _git_lock()
    report["git_lock"] = lock
    found = _lock_findings(lock)
    report["warns"].extend(found["warns"])
    report["notes"].extend(found["notes"])

    # ---- 判定与修复 ----
    n_run = len(slots)
    claimable = int(st.get("claimable") or 0)
    maxp = D.MAX_PARALLEL

    if not alive:
        if do_fix and not dry_run:
            ok, msg = D.revive()
            report["actions"].append(("revive", ok, msg))
        else:
            report["warns"].append("派工器心跳停，需要复活")
        # 复活后重新读一次
        if not dry_run:
            alive = D.alive()
            report["dispatcher"]["alive_after"] = alive

    if alive and n_run < maxp and claimable > 0:
        msg = f"有 {claimable} 条可干，只起了 {n_run}/{maxp} 路"
        if do_fix and not dry_run:
            D.WAKE.touch()
            report["actions"].append(("wake", True, msg + " → 已催醒"))
        else:
            report["warns"].append(msg)

    if n_run < maxp and claimable <= 0:
        msg = f"槽位 {n_run}/{maxp} 没满，可干 0"
        if do_fix and not dry_run:
            rc, out = D.do_refill(ROOT)
            st2 = D.read_state(ROOT)
            report["actions"].append(
                ("refill", rc == 0, f"补货 rc={rc}，可干 {claimable}→{st2.get('claimable')}｜{out.splitlines()[-1] if out else ''}"))
            claimable = int(st2.get("claimable") or 0)
            if claimable > 0:
                D.WAKE.touch()
            else:
                report["warns"].append("补货后仍可干 0——池子真空了，今天白天要断供")
        else:
            report["warns"].append(msg + "（dry-run 不补货）")

    if n_run < maxp and claimable > 0 and alive:
        # 补完仍有空槽：可能唤醒刚发出、tick 还在起，标一条 note 不算故障
        report["notes"].append(
            f"空槽 {maxp - n_run} 个、可干 {claimable}，已催醒，等下一轮 FAST_TICK 补位")

    return report


def verdict(rep: dict) -> int:
    bad = False
    if not rep["dispatcher"].get("alive") and not rep["dispatcher"].get("alive_after"):
        bad = True
    n, maxp, claimable = rep["slots"]["running"], rep["slots"]["max"], int(rep["queue"].get("claimable") or 0)
    if n < maxp and claimable > 0:
        bad = True
    if any("卡死" in w for w in rep["warns"]):
        bad = True
    if any("断供" in w or "僵尸" in w for w in rep["warns"]):
        bad = True
    if (rep.get("famine") or {}).get("famine"):
        bad = True
    if bad:
        return 2
    return 1 if rep["actions"] else 0


def render(rep: dict) -> str:
    d = rep["dispatcher"]
    s = rep["slots"]
    q = rep["queue"]
    t = rep.get("today") or {}
    lines = [f"PATROL {rep['at']}"]
    hb = d.get("heartbeat")
    lines.append(f"  派工器   pid {d.get('pid')} 心跳 {int(hb) if hb is not None else '?'}s"
                 f"{'' if d.get('alive') else ' ✗ 已停'}")
    lines.append(f"  槽位     {s['running']}/{s['max']} 路  {s['pids']}")
    lines.append(f"  队列     可干 {q.get('claimable')}｜待办 {q.get('pending')}｜"
                 f"defer {q.get('deferred')}｜完成 {q.get('done')}")
    fm = rep.get("famine") or {}
    if fm.get("famine"):
        lines.append(f"  ✗ 饥荒     claimable=0、ready={fm.get('ready')}/{fm.get('floor')}、"
                     f"refillable={fm.get('refillable')}，供给断供")
    if t.get("launches") is not None:
        bud = int(t.get("budget") or 0)
        over = bud > 0 and int(t.get("launches") or 0) >= bud
        lines.append(f"  今日     唤起 {t.get('launches')} / 预算 {bud}"
                     f"{'（预算已批完，全速续跑）' if over else ''}")
    lock = rep.get("git_lock") or {}
    if lock.get("held") is None:
        lines.append(f"  写锁     状态查不到（{str(lock.get('error') or '')[:80]}）")
    elif lock.get("held"):
        state_txt = LOCK_STATE_LABELS.get(lock.get("state"), lock.get("state"))
        age_txt = f"{lock['age']}s" if isinstance(lock.get("age"), (int, float)) else "?s"
        lines.append("  写锁     持有 %s pid %s by %s（%s；告警 %s / 回收 %s）" % (
            age_txt, lock.get("pid") if lock.get("pid") is not None else "?",
            lock.get("by") or "未署名", state_txt, lock.get("warn_at"), lock.get("stale")))
    else:
        lines.append("  写锁     空闲")
    for a in rep["actions"]:
        lines.append(f"  ✔ {a[0]}: {a[2]}")
    for w in rep["warns"]:
        lines.append(f"  ⚠ {w}")
    for n in rep["notes"]:
        lines.append(f"  · {n}")
    # 逐 tick 决策归口（用户 2026-12-07 要求：每轮把「要我拍板」和「你自动拍」分开摆）
    try:
        import tick_triage as TT
        rows = TT.collect()
        need = [r for r in rows if r["cls"] == "A"]
        auto = [r for r in rows if r["cls"] == "B"]
        lines.append(f"  拍板     需你 {len(need)}｜我自动 {len(auto)}")
        for r in need:
            lines.append(f"    ▲ {r['id']} {r['title']}（{r['why']}）")
    except Exception as exc:  # noqa: BLE001 — 归口失败不能拖垮巡查
        lines.append(f"  拍板     （归口失败：{type(exc).__name__}: {exc}）")
    try:
        DL = _ledger()
        if DL is None:
            lines.append("  决策     台账未就绪")
        else:
            t = DL.tally()
            line = DL.tally_line()
            if int(t.get("open_a") or 0) > 0:
                lines.append(f"  ✗ 决策     {line}")
            else:
                lines.append(f"  决策     {line}")
    except Exception:  # noqa: BLE001 —— 台账坏了降级，不许拖垮巡查
        lines.append("  决策     台账未就绪")
    rc = verdict(rep)
    lines.append(f"结论 {'OK' if rc == 0 else ('已处理' if rc == 1 else '需人看')}")
    return "\n".join(lines)


def _boosted() -> bool:
    """当天预算批完了没。派工器里「今日唤起 >= 预算」＝已进入降速续跑，巡查要加密。"""
    try:
        st = json.loads((OPS / ".dispatcher_state.json").read_text(encoding="utf-8"))
        day = datetime.now().date().isoformat()
        used = int(st.get("launches", {}).get(day) or 0)
        bud = int(st.get("budget_today") or 0)
        return bud > 0 and used >= bud
    except Exception:  # noqa: BLE001 — 读不到状态就当没批完，按常规节奏
        return False


def _gap_ok(now: datetime) -> bool:
    want = GAP_MIN_BOOST if _boosted() else GAP_MIN
    try:
        last = datetime.fromisoformat(json.loads(LAST.read_text(encoding="utf-8"))["at"])
    except Exception:  # noqa: BLE001
        return True
    return (now - last).total_seconds() >= want * 60


def _mark(now: datetime) -> None:
    try:
        LAST.parent.mkdir(parents=True, exist_ok=True)
        LAST.write_text(json.dumps({"at": now.isoformat(timespec="seconds")}, ensure_ascii=False),
                        encoding="utf-8")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="保底巡查：确认槽位真的在干活")
    ap.add_argument("--dry-run", action="store_true", help="只看不修")
    ap.add_argument("--no-fix", action="store_true", help="同 --dry-run")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--force", action="store_true", help="无视节奏闸，立刻跑")
    args = ap.parse_args(argv)

    dry = args.dry_run or args.no_fix
    now = datetime.now()
    if not dry and not args.force and not _gap_ok(now):
        print(f"SKIP 节奏闸：预算{'已批完→每小时' if _boosted() else '未批完→每 3 小时'}，本次不跑")
        return 0

    rep = collect(do_fix=not dry, dry_run=dry)
    if not dry:
        _mark(now)
    rep["rc"] = verdict(rep)

    text = render(rep)
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, default=str, indent=2))
    else:
        print(text)

    try:
        JOURNAL.parent.mkdir(parents=True, exist_ok=True)
        with JOURNAL.open("a", encoding="utf-8") as fh:
            fh.write(text.replace("\n", " | ") + "\n")
    except OSError:
        pass

    try:
        q = _load("queue")
        q.jlog("patrol", f"槽位 {rep['slots']['running']}/{rep['slots']['max']}，可干 "
                         f"{rep['queue'].get('claimable')}，动作 {[a[0] for a in rep['actions']] or '无'}",
               by="patrol")
    except Exception:  # noqa: BLE001
        pass

    return rep["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
