"""scripts/lock_stale_reclaim_audit.py — 僵死写锁回收时延审计 + 副本演练（q-651）

问题（q-651）：pid 已退出的 `ops/.git_write.lock` 该在几秒内可 reclaim？现行是
「pid_missing 只告警、等满 STALE 600s 由下一路强收」。本脚本只读地回答两件事：

  1. 实测分布：每次等锁/持锁多久、pid_missing 在回收原因里占多少、等锁吃掉多少 tick 预算；
  2. 副本演练：在临时目录里造三种锁（pid 活 / pid 已退 / 无 pid），看 acquire 会不会误抢。

**只读**：绝不 unlink `ops/.git_write.lock`。演练一律把 `ASTOCK_GITLOCK_PATH` 指到临时副本，
并把 `ASTOCK_GITLOCK_JOURNAL=off`，既不动真锁也不污染生产 journal。

核心结论（2026-12-07，数据见 reports/lock_stale_reclaim_2026.md）：

    写锁记录里的 holder pid 是 acquire **那条命令**的父外壳，不是整路 tick 的常驻进程：
    同一路（actor=tick）277 次 acquire 出现 **270 个不同 pid**。所以「pid 不在进程表」
    在本机工具链下几乎必然是假阳性——按 pid 快收就是抢活锁（q-503 的代价）。
    现口径「pid_missing 不自动回收」是对的，快路径只能走证据：
    dispatcher 判死一路后 `gitlock.reclaim_dead_holder`（owner 同名或 holder pid 同槽位 +
    探活确定 False），实测 13s / 33s 收锁、0 误伤（q-580）。

口径复用：配对、回收收尾、等待/持有/占用统计全部 import `scripts/gitlock_wait_audit.py`，
本脚本不写第二份正则（那边的 _RE_* 是唯一来源）。

用法：
    python scripts/lock_stale_reclaim_audit.py stats --json
    python scripts/lock_stale_reclaim_audit.py stats --markdown
    python scripts/lock_stale_reclaim_audit.py drill --json
    python scripts/lock_stale_reclaim_audit.py all

退出码：0 正常｜2 journal 读不出｜4 演练里出现「活持有者被误收」
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
from contextlib import redirect_stdout
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
GITLOCK_SRC = ROOT / "ops" / "gitlock.py"
WAIT_AUDIT_SRC = ROOT / "scripts" / "gitlock_wait_audit.py"

# 一轮 tick 的预算（ops/README.md「一次 tick 的标准流程」：40 分钟）
TICK_BUDGET_S = 2400
# pytest 风暴窗口（q-488/q-530 已登记：每次换 pid 的合成 acquire/reclaim，actor 全 manual）
PANDEMIC_WINDOW = ("2026-12-07T12:04", "2026-12-07T12:41")
# pytest 造的哨兵 pid，不是真实持有者
SENTINEL_PIDS = {-1, 999999, 424242, 9999999}
_RE_ACQ = re.compile(r"holder pid (-?\d+)")
# 超过 2×STALE 的「持锁」一定是 pid 复用把两次不相干的 acquire/release 配到了一起
PLAUSIBLE_MAX_S = 2 * 600


def _load_module(path: Path, name: str):
    """按文件路径加载模块（scripts/ 不是包，不能直接 import）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_window(pair: tuple[str, str] | None) -> list[tuple[datetime, datetime]]:
    if not pair:
        return []
    return [(datetime.fromisoformat(pair[0]), datetime.fromisoformat(pair[1]))]


# --- 1. pid_missing 假阳性率：同一路出现多少个不同 holder pid ----------------------

def holder_pid_spread(rows: list[dict]) -> dict:
    """按 actor 统计「一路 acquire 了几次、出现几个不同 holder pid」。

    这是本任务的核心测量：如果一路的每次 acquire 都换一个 holder pid，说明记录的是
    **那条命令的父外壳**而不是常驻进程，probe 到「pid 不在进程表」就是常态假阳性。
    ratio = distinct_pid / acquires；1.0 表示「每次都是新 pid」。
    """
    lanes: dict[str, list[int]] = {}
    for row in rows:
        if row.get("action") != "gitlock":
            continue
        detail = row.get("detail") or ""
        m = _RE_ACQ.search(detail)
        if not m:
            continue
        pid = int(m.group(1))
        if pid in SENTINEL_PIDS:
            continue
        lanes.setdefault(str(row.get("actor") or "(unknown)"), []).append(pid)

    per_lane = {}
    for actor, pids in lanes.items():
        per_lane[actor] = {
            "acquires": len(pids),
            "distinct_pid": len(set(pids)),
            "ratio": round(len(set(pids)) / len(pids), 3) if pids else 0.0,
            "first_ts": None,
        }
    total_acq = sum(v["acquires"] for v in per_lane.values())
    total_pid = sum(v["distinct_pid"] for v in per_lane.values())
    tick_lanes = {k: v for k, v in per_lane.items() if k.startswith("tick")}
    tick_acq = sum(v["acquires"] for v in tick_lanes.values())
    tick_pid = sum(v["distinct_pid"] for v in tick_lanes.values())
    return {
        "lanes": len(per_lane),
        "acquires": total_acq,
        "distinct_pid": total_pid,
        "ratio": round(total_pid / total_acq, 3) if total_acq else 0.0,
        "tick_acquires": tick_acq,
        "tick_distinct_pid": tick_pid,
        "tick_ratio": round(tick_pid / tick_acq, 3) if tick_acq else 0.0,
        # 只有 ratio 明显 < 0.5 的「一路一个 pid」才说明父外壳长留，pid 探测才可信
        "pid_probe_reliable": (tick_pid / tick_acq) < 0.5 if tick_acq else None,
        "worst_lanes": sorted(per_lane.items(), key=lambda kv: -kv[1]["acquires"])[:5],
    }


# --- 2. 回收原因构成（pid_missing 次数与占比） ----------------------------------

def reclaim_profile(reclaim: dict, all_rows_profile: dict | None = None) -> dict:
    """把 reclaim_stats 的 (cat, synthetic) 计数拆成生产/测试两栏，算 pid_missing 占比。

    `all_rows_profile`（不排除风暴窗口的全量）用来交代被排除掉的那批 pid_missing：
    不摆出来，「生产 0 条」会被读成「从来没有 pid_missing」，而实际上是 262 条测试残留
    全被窗口排除——这个数字本身是「本机 pid 探测不可信」的证据，不能藏。
    """
    counts = reclaim["counts"]
    prod = {cat: n for (cat, synth), n in counts.items() if not synth}
    synth = {cat: n for (cat, synth), n in counts.items() if synth}
    prod_total = sum(prod.values())
    missing = prod.get("pid_missing", 0)
    out = {
        "production_total": prod_total,
        "production_by_cat": prod,
        "synthetic_total": sum(synth.values()),
        "synthetic_by_cat": synth,
        "pid_missing": missing,
        "pid_missing_share": round(missing / prod_total, 3) if prod_total else 0.0,
        "age_stale": prod.get("age_stale", 0),
        "manual": prod.get("manual", 0),
        "reap_evidence": prod.get("other", 0),   # 「reap 判死顺手回收」归在 other
        "span": reclaim["span"].get("pid_missing"),
    }
    if all_rows_profile is not None:
        all_counts = all_rows_profile["counts"]
        all_missing = sum(n for (cat, _s), n in all_counts.items() if cat == "pid_missing")
        out["all_pid_missing"] = all_missing
        out["excluded_pid_missing"] = all_missing - sum(
            n for (cat, _s), n in counts.items() if cat == "pid_missing")
    return out


# --- 3. 等锁占 tick 预算比例 ----------------------------------------------------

def budget_share(waits: dict, budget_s: float = TICK_BUDGET_S) -> dict:
    """每条路把「等锁段」的秒数加起来 / 2400s。

    等待段的一手数据是 journal `gitlock_wait` 里的「等锁 Ns」，只在等 ≥
    WAIT_LOG_AT(30s) 的让位/超时写一条——**所以这是下界**，真实等待更长。
    同一次等待既有 YIELD 又有 TIMEOUT 时按段的 max 取，不重复累加。
    """
    per_lane: dict[str, float] = {}
    for ep in waits["episodes"]:
        sec = max((e["wait"] for e in ep["events"]), default=0)
        per_lane[ep["by"]] = per_lane.get(ep["by"], 0.0) + sec
    shares = {k: round(v / budget_s, 4) for k, v in per_lane.items()}
    ordered = sorted(shares.items(), key=lambda kv: -kv[1])
    total = sum(per_lane.values())
    return {
        "budget_s": budget_s,
        "lanes_with_wait": len(per_lane),
        "lane_seconds": round(total, 1),
        "lane_seconds_total_budget": round(len(per_lane) * budget_s, 1),
        "overall_share": round(total / (len(per_lane) * budget_s), 4) if per_lane else 0.0,
        "worst": ordered[:5],
        "lanes_over_10pct": [k for k, v in ordered if v >= 0.10],
        "timeouts": sum(1 for e in waits["events"] if e["kind"] == "timeout"),
        "max_wait": max((e["wait"] for e in waits["events"]), default=0),
    }


# --- 4. 阈值建议（按实测分布） --------------------------------------------------

def recommend(holds: dict, spread: dict, budget: dict, thresholds: dict) -> dict:
    """给回收阈值建议。判据全部来自实测，不拍脑袋：

    - STALE：必须 > 当天最长**正常释放**持有（push 可达 472~600s）。低于它就会抢正在 push 的锁。
    - WARN：正常持有 p90 之上即可，用来让人看见长持有，不动锁。
    - pid_missing 快收：**不建议**。spread.ratio≈1 说明 holder pid 是单命令外壳，
      「pid 不在进程表」是常态假阳性，快收 = 抢活锁。
    - 唯一安全快路径：证据路径（reclaim_dead_holder），实测 13s/33s。
    """
    stale = thresholds["STALE"]
    warn = thresholds["WARN_AT"]
    p90 = holds["p90"]
    legit_max = holds.get("legit_max", holds["max"])
    legit_p99 = holds.get("legit_p99", holds["p99"])
    # 回收线只跟「正常释放」的最长持有比；上限 900，别让单次误配把阈值推到天上
    proposed_stale = int(min(900, max(int(stale), (legit_max * 1.25) // 10 * 10)))
    if legit_max < stale * 0.8:
        proposed_stale = int(stale)   # 余量够（>1.25x），不用动
    proposed_warn = int(max(warn, (p90 * 1.5) // 10 * 10))
    return {
        "current": {"warn_at": int(warn), "stale": int(stale)},
        "observed": {"p90": p90, "p99": legit_p99, "max_hold": legit_max,
                     "max_wait": budget["max_wait"], "timeouts": budget["timeouts"]},
        "proposed": {"warn_at": proposed_warn, "stale": proposed_stale,
                     "pid_missing_fast_reclaim": False,
                     "evidence_path_latency_s": "0~40（实测 reap 13/33s）"},
        "why": {
            "stale": f"最长正常持有 {legit_max:.0f}s（push 尾），现行 {stale}s 余量 "
                     f"{(stale / legit_max if legit_max else 0):.2f}x；低于正常持有就会抢 push",
            "warn": f"正常持有 p90={p90:.0f}s，告警线设 p90*1.5 才不天天误报",
            "pid_missing": f"同路 acquire {spread['tick_acquires']} 次出现 "
                           f"{spread['tick_distinct_pid']} 个不同 holder pid（ratio "
                           f"{spread['tick_ratio']}）→ pid 不在进程表是假阳性，不能据此快收",
        },
        "verdict": ("保持 pid_missing 只告警；快收只走证据路径（reap 判死 + 归属匹配）"
                    if not spread["pid_probe_reliable"] else
                    "pid 探测在本窗口可信，可考虑为 pid_missing 加宽限内快收"),
    }


# --- 5. 副本演练：三种锁 --------------------------------------------------------

def _dead_pid() -> int:
    """起一个立刻退出的子进程，拿一个**确定已死**的 pid（probe 会返回 False）。"""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    pid = proc.pid
    proc.wait(timeout=30)
    time.sleep(0.2)
    return pid


def _load_gitlock(lock_path: Path, name: str):
    """把 ops/gitlock.py 加载到指定副本锁上（env 必须在 exec_module 之前设好：LOCK 在 import 时算）。"""
    os.environ["ASTOCK_GITLOCK_PATH"] = str(lock_path)
    os.environ["ASTOCK_GITLOCK_JOURNAL"] = "off"   # 演练不写生产 journal
    return _load_module(GITLOCK_SRC, name)


def _case(case_id: str, title: str, record: str, *,
          dead_probe: bool | None = None) -> dict:
    """跑一个演练用例：造副本锁 → 只读诊断 → acquire(0) 是否抢 → 证据路径是否收。

    每一步都在独立临时目录里换一个模块实例，互不影响。
    """
    tmp = Path(tempfile.mkdtemp(prefix=f"q651_{case_id}_"))
    lock = tmp / ".git_write.lock"
    lock.write_text(record, encoding="utf-8")
    g = _load_gitlock(lock, f"q651_gitlock_{case_id}")
    diag = g._diagnose()
    age = diag["age"]

    # ① acquire 侧（无证据）：会不会顺手抢掉？抢掉的判据是「锁内容被换成本进程的新记录」，
    #    不能看「文件还在不在」——抢成功后 acquire 自己又建了一个同名文件。
    log = io.StringIO()
    with redirect_stdout(log):
        ok = g.acquire(wait=0, by=f"q-drill-{case_id}")
    try:
        now_record = lock.read_text(encoding="utf-8-sig")
    except OSError:
        now_record = ""
    stolen = bool(ok and now_record.strip() != record.strip())
    if stolen:   # 还原成原始形状，供 ② 复用（副本目录，不影响真锁）
        lock.write_text(record, encoding="utf-8")
        g = _load_gitlock(lock, f"q651_gitlock_{case_id}_b")

    # ② 证据路径：判死 + 归属匹配
    probe = (lambda _pid: dead_probe) if dead_probe is not None else None
    with redirect_stdout(io.StringIO()):
        res = g.reclaim_dead_holder(pid=0, task=f"q-drill-{case_id}", trigger="drill",
                                    by="q-651", probe=probe, quiet=True)
    return {
        "case": case_id,
        "title": title,
        "record": record,
        "pid": diag["pid"],
        "age_s": round(age, 1) if age >= 0 else None,
        "alive": diag["alive"],
        "state": diag["state"],
        "reclaimable": bool(diag["reclaimable"]),
        "acquire_stole_it": stolen,
        "evidence_action": res.get("action"),
        "evidence_reclaimed": res.get("action") == "reclaimed",
        "reason": diag["reason"],
        "acquire_said": " | ".join(x.strip() for x in log.getvalue().splitlines()
                                   if x.strip())[:300],
    }


def drill() -> dict:
    """三例：pid 活着 / pid 已退 / 无 pid，外加一例「超 STALE 且活 pid」的设计内强收。

    演练会把 `ASTOCK_GITLOCK_PATH` / `ASTOCK_GITLOCK_JOURNAL` 指到副本，跑完原样还回去，
    免得同进程里后续调用（含 pytest 别的用例）以为真锁换了位置。
    """
    env_before = {k: os.environ.get(k) for k in ("ASTOCK_GITLOCK_PATH", "ASTOCK_GITLOCK_JOURNAL")}
    try:
        now = datetime.now()
        fresh = now.isoformat(timespec="seconds")
        old = (now - timedelta(seconds=700)).isoformat(timespec="seconds")
        me = os.getpid()
        g_probe = _load_gitlock(Path(tempfile.mkdtemp()) / ".git_write.lock", "q651_probe_only")
        epoch = g_probe._self_epoch(me) or 0.0
        epoch_txt = f"{epoch:.3f} " if epoch > 0 else ""

        dead = _dead_pid()
        cases = [
            _case("alive", "pid 活着（正常持有）",
                  f"{me} {epoch_txt}{fresh} q-drill-alive", dead_probe=True),
            _case("dead", "pid 已退出（无证据）",
                  f"{dead} {epoch_txt}{fresh} q-drill-dead"),
            _case("nopid", "无 pid（坏记录/旧格式）",
                  f"q-drill-nopid {fresh}"),
            _case("stale", "超 STALE 且 pid 活着（设计内强收）",
                  f"{me} {epoch_txt}{old} q-drill-stale", dead_probe=True),
        ]
    finally:
        for k, v in env_before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    named = [f"{c['case']}:{c['state']}" for c in cases]
    misfire = [c["case"] for c in cases
               if c["case"] in ("alive", "dead", "nopid") and c["acquire_stole_it"]]
    return {"cases": cases, "named": named, "misfire": misfire,
            "ok": not misfire,
            "verdict": ("三例僵死锁均未被 acquire 误抢；活持有者完好" if not misfire
                        else f"误收活持有者：{misfire}")}


# --- 6. 汇总与渲染 -------------------------------------------------------------

def collect(journal: Path, exclude: list[tuple[datetime, datetime]]) -> dict:
    audit = _load_module(WAIT_AUDIT_SRC, "q651_wait_audit")
    raw, bad = audit.load_events(journal)
    rows = [r for r in raw if audit.keep(r, None, exclude)]
    thresholds = audit.read_thresholds(GITLOCK_SRC)
    paired = audit.pair_holds(rows)
    closure = audit.reclaim_closure(rows, paired["pairs"], paired["orphans"])
    # pid 复用会把两次不相干的 acquire/release 配成一段「超长持有」（实测 10499s），
    # 这类误配不能进分布：它会把 max 抬到 3 小时、把回收线建议推到天上。
    plausible = [p for p in paired["pairs"] if p["seconds"] <= PLAUSIBLE_MAX_S]
    implausible = [p for p in paired["pairs"] if p["seconds"] > PLAUSIBLE_MAX_S]
    holds = audit.hold_stats(plausible, datetime.now(), thresholds["STALE"],
                             thresholds["WARN_AT"])
    legit = [p["seconds"] for p in plausible if p.get("end_reason") != "reclaim"]
    holds["legit_count"] = len(legit)
    holds["legit_p99"] = audit._percentile(legit, 0.99)
    holds["legit_max"] = max(legit) if legit else 0.0
    holds["implausible"] = len(implausible)
    holds["implausible_top"] = sorted(
        ({"seconds": p["seconds"], "owner": p["owner"], "pid": p["holder_pid"],
          "start": p["start"].isoformat()} for p in implausible),
        key=lambda x: -x["seconds"])[:3]
    waits = audit.wait_stats(rows, thresholds["YIELD_AT"])
    reclaim = audit.reclaim_stats(rows)
    spread = holder_pid_spread(rows)
    profile = reclaim_profile(reclaim, audit.reclaim_stats(raw))
    budget = budget_share(waits)
    busy = audit.busy_ratio(paired["pairs"], datetime.fromisoformat(rows[0]["ts"]),
                            datetime.fromisoformat(rows[-1]["ts"])) if rows else {}
    return {
        "journal": str(journal),
        "rows": len(rows),
        "bad_lines": bad,
        "excluded": len(raw) - len(rows),
        "window": [rows[0]["ts"], rows[-1]["ts"]] if rows else None,
        "thresholds": thresholds,
        "holds": {k: v for k, v in holds.items() if k != "top"} | {
            "top": [{"seconds": p["seconds"], "owner": p["owner"], "pid": p["holder_pid"],
                     "start": p["start"].isoformat()} for p in holds["top"]]},
        "waits": {"events": len(waits["events"]), "episodes": len(waits["episodes"]),
                  "by_kind": dict(waits["by_kind"]), "waiters": waits["waiters"],
                  "median_wait": waits["median_wait"]},
        "reclaim": {"closure": len(closure["closed"]), "unmatched": len(closure["unmatched"]),
                    "profile": profile},
        "spread": spread,
        "budget": budget,
        "busy": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in busy.items()},
        "recommend": recommend(holds, spread, budget, thresholds),
    }


def render_markdown(s: dict, d: dict | None = None) -> str:
    h, p, b, sp, rec = s["holds"], s["reclaim"]["profile"], s["budget"], s["spread"], s["recommend"]
    lines = [
        "# 僵死写锁回收时延与 8 路等锁占比（2026-12-07）",
        "",
        f"> 任务 q-651｜只读审计｜脚本 `scripts/lock_stale_reclaim_audit.py`｜"
        f"用例 `tests/test_lock_stale_reclaim_audit.py`",
        f"> 窗口 `{s['window'][0]} ~ {s['window'][1]}`（{s['rows']} 条事件，坏行 {s['bad_lines']}，"
        f"排除 pytest 风暴 {s['excluded']} 条）",
        "",
        "## 结论",
        "",
        f"1. **pid 已退出的锁不能靠 pid 快收。** 同一路 acquire {sp['tick_acquires']} 次里出现 "
        f"{sp['tick_distinct_pid']} 个不同 holder pid（ratio {sp['tick_ratio']}）——锁记录写的是"
        f"「那条命令的父外壳」，命令一结束 pid 就没了。所以 `pid_missing` 在本机是常态假阳性，"
        f"现行「只告警、等 STALE 回收」是对的；按 pid 快收等于抢活锁。",
        f"2. **唯一安全的快路径是证据路径。** reap 判死 + 归属匹配实测 **13s / 33s** 收锁、0 误伤；"
        f"生产窗口里按 `pid_missing` 自动回收只有 {p['pid_missing']} 条"
        f"（{p['production_total']} 条回收理由的 {p['pid_missing_share']:.1%}），"
        f"另有 {p.get('excluded_pid_missing', 0)} 条全落在 pytest 风暴窗口（被排除），"
        f"它们恰好证明「pid 探测在本机不可信」。",
        f"3. **等锁吃掉的是真预算。** 等锁事件 {s['waits']['events']} 条 / {s['waits']['episodes']} 段，"
        f"中位 {s['waits']['median_wait']:.0f}s、最长 {b['max_wait']}s，"
        f"超时让位 {b['timeouts']} 次；按 2400s/tick 计，{b['lanes_with_wait']} 个 actor 平均吃掉 "
        f"**{b['overall_share']:.1%}** 预算，最重一路 {b['worst'][0][1]:.1%}（{b['worst'][0][0]}）。"
        f"注：`tick` 是对未署名 tick 的合桶，不是单一进程。",
        f"4. **阈值建议：WARN {rec['current']['warn_at']}→{rec['proposed']['warn_at']}s，"
        f"STALE {rec['current']['stale']}→{rec['proposed']['stale']}s，pid_missing 不加宽限。** "
        f"依据是最长**正常释放**持有 {rec['observed']['max_hold']:.0f}s（push 尾）：回收线必须压在它之上。",
        "",
        "## 一、持锁分布（正常释放 vs 回收收尾）",
        "",
        "| 样本 | p50 | p90 | p99 | max | ≥WARN | ≥STALE |",
        "|---|---|---|---|---|---|---|",
        f"| {h['count']} 段 | {h['p50']:.0f}s | {h['p90']:.0f}s | {h['p99']:.0f}s | "
        f"{h['max']:.0f}s | {h['over_warn']} | {h['over_stale']} |",
        "",
        "最长 5 段：" + "、".join(f"{t['seconds']:.0f}s({t['owner']})" for t in h["top"]),
        "",
        "## 二、等锁占 tick 预算",
        "",
        "| 路 | 等锁秒 | 占 2400s |",
        "|---|---|---|",
    ]
    for lane, share in b["worst"]:
        lines.append(f"| {lane} | {share * b['budget_s']:.0f}s | {share:.1%} |")
    if not b["worst"]:
        lines.append("| （无等锁记录） | 0s | 0.0% |")
    lines += [
        "",
        f"锁占用率（合并持锁区间 / 墙钟）：**{s['busy'].get('ratio', 0):.1%}**"
        f"（{s['busy'].get('busy_segments', 0)} 段，覆盖 {s['busy'].get('covered_s', 0):.0f}s）。",
        "",
        "## 三、回收原因构成（pid_missing 次数与占比）",
        "",
        "| 原因 | 生产 | pytest 合成 |",
        "|---|---|---|",
    ]
    for cat in ("pid_missing", "age_stale", "pid_reused", "manual", "other"):
        lines.append(f"| {cat} | {p['production_by_cat'].get(cat, 0)} | "
                     f"{p['synthetic_by_cat'].get(cat, 0)} |")
    lines += [
        "",
        f"生产侧合计 {p['production_total']} 条；`pid_missing` {p['pid_missing']} 条 = "
        f"**{p['pid_missing_share']:.1%}**。全量（含被排除窗口）另有 "
        f"{p.get('all_pid_missing', 0)} 条 `pid_missing`，其中 "
        f"{p.get('excluded_pid_missing', 0)} 条在 pytest 风暴窗口里，合成 {p['synthetic_total']} 条不计入结论。",
        "",
        "## 四、阈值建议",
        "",
        f"- STALE：{rec['current']['stale']}s → **{rec['proposed']['stale']}s**。{rec['why']['stale']}",
        f"- WARN：{rec['current']['warn_at']}s → **{rec['proposed']['warn_at']}s**。{rec['why']['warn']}",
        f"- pid_missing：**不加宽限**。{rec['why']['pid_missing']}",
        f"- 判定：{rec['verdict']}",
        "",
        "## 五、副本演练（3 例 + 1 例边界）",
        "",
        "| 用例 | 造的形状 | 探活 | 判定 state | 可回收 | acquire(0) 抢了吗 | 证据路径 |",
        "|---|---|---|---|---|---|---|",
    ]
    if d:
        for c in d["cases"]:
            lines.append(f"| {c['case']} | {c['title']} | {c['alive']} | {c['state']} | "
                         f"{c['reclaimable']} | {'是' if c['acquire_stole_it'] else '否'} | "
                         f"{c['evidence_action']} |")
        lines += ["", f"点名清单：`{'`、`'.join(d['named'])}`；{d['verdict']}。", ""]
    lines += [
        "## 六、复算",
        "",
        "```powershell",
        "python scripts/lock_stale_reclaim_audit.py stats --markdown",
        "python scripts/lock_stale_reclaim_audit.py drill --json",
        "```",
        "",
        "## 七、局限",
        "",
        "- 等锁秒来自 journal `gitlock_wait`，只在等 ≥30s 的让位/超时写一条，**是下界**；真实等待更长。",
        "- pid 假阳性率是「同路不同 pid」的间接证据：没记录 pid 死亡时刻，只能证明 pid 不常驻，"
        "不能逐把锁证明。",
        "- 演练只覆盖 acquire 侧与证据侧两条路径；`.dispatcher.lock` 不归本工具回收。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="僵死写锁回收时延审计（只读）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stats", "all"):
        p = sub.add_parser(name)
        p.add_argument("--journal", default=str(DEFAULT_JOURNAL))
        p.add_argument("--json", action="store_true", dest="as_json")
        p.add_argument("--markdown", action="store_true")
        p.add_argument("--no-exclude", action="store_true",
                       help="不排除 12:04–12:41 的 pytest 风暴窗口")
    p_dr = sub.add_parser("drill")
    p_dr.add_argument("--json", action="store_true", dest="as_json")

    args = ap.parse_args(argv)
    if args.cmd == "drill":
        d = drill()
        print(json.dumps(d, ensure_ascii=False, indent=2) if args.as_json
              else f"演练：{d['verdict']}\n点名清单 " + "、".join(d["named"]))
        return 0 if d["ok"] else 4

    journal = Path(args.journal)
    if not journal.exists():
        print(f"JOURNAL_MISSING {journal}", file=sys.stderr)
        return 2
    exclude = [] if args.no_exclude else _parse_window(PANDEMIC_WINDOW)
    s = collect(journal, exclude)
    d = drill() if args.cmd == "all" else None
    if args.as_json:
        print(json.dumps({"stats": s, "drill": d}, ensure_ascii=False, indent=2))
    elif args.markdown:
        print(render_markdown(s, d))
    else:
        print(f"窗口 {s['window']}｜事件 {s['rows']}｜坏行 {s['bad_lines']}")
        print(f"持锁 {s['holds']['count']} 段：p50 {s['holds']['p50']:.0f}s / "
              f"p90 {s['holds']['p90']:.0f}s / p99 {s['holds']['p99']:.0f}s / "
              f"max {s['holds']['max']:.0f}s")
        print(f"等锁 {s['waits']['events']} 条：中位 {s['waits']['median_wait']:.0f}s、"
              f"最长 {s['budget']['max_wait']}s、超时 {s['budget']['timeouts']}；"
              f"预算占比 {s['budget']['overall_share']:.1%}")
        print(f"回收 pid_missing {s['reclaim']['profile']['pid_missing']} / "
              f"{s['reclaim']['profile']['production_total']}"
              f"（{s['reclaim']['profile']['pid_missing_share']:.1%}）")
        print(f"阈值建议 {s['recommend']['proposed']}")
    if d and not d["ok"]:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
