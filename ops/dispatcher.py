"""ops/dispatcher.py — 队列派工器：空闲就唤起一次 tick，在跑就等（常驻轮询 / 单次两用）

为什么需要它：
    队列（ops/queue.json）和补货（refill）都已经有了，缺的是「谁去干」。
    两条 cron 只能在 :25 / :55 唤起 agent，粒度 30 分钟，且与队列真实状态无关：
    队列空着它也按时来（白跑一趟），队列满着它干到 50 分钟也得收工。
    本脚本把「有没有活」「有没有人在干」变成可轮询的状态：
    在跑 → 什么都不做，等它结束；空闲 → 先补货，有货就用 `doubao -p` 起一次 tick。

用法：
    python ops/dispatcher.py --status              # 看状态与今日唤起次数
    python ops/dispatcher.py --once --dry-run      # 只打印判断，不动手
    python ops/dispatcher.py --once                # 判断一次并按判断执行
    python ops/dispatcher.py --loop                # 常驻：默认每 60 秒看一次

设计约束：
- 只「唤起」，不「认领」。认领仍由 tick 自己拿 ops/.queue.lock 做，派工器不参与，
  避免两个进程争同一把锁、也避免派工器把任务挂在自己名下却没人干。
- 有在跑就完全不动（既不 refill 也不 launch），等 done/fail 后下一轮自然接上。
- 两次唤起之间至少隔 --min-interval 秒（默认 600，只约束「0 在跑」的空转），每天最多 --max-per-day 次（默认 48→128 自适应），
  防止「队列长期为空 + 每 60 秒轮询」把额度烧成空转。
- 只被 defer_until 挡住的 pending 不算可干，否则凌晨会为一条 07:30 的任务白开一次 run。
- ASTOCK_DISPATCHED=1 是子会话标记：被唤起的 tick 不许再起一个常驻派工器（防套娃）。
- 额度熔断：tick 连续 2 次因额度类错误（quota / 402 / 余额不足）退出，就写
  ops/.dispatcher_off 自动停派并留痕（journal + decisions_log）；恢复靠人充值后删开关 + --revive。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent


def _load_proc_mod():
    """按文件路径加载同目录 proc.py（子进程隐藏窗口统一助手，见 ops/proc.py）。

    不走 ``_sibling``：测试常会把 ``_sibling`` 换成只认识 queue/journal/handoff
    的桩，走桩会拿不到 ``run/Popen``；proc 无状态、启动期加载一次即可。
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ops_proc", Path(__file__).resolve().parent / "proc.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PROC = _load_proc_mod()
STATE = Path(__file__).resolve().parent / ".dispatcher_state.json"
LOCK = Path(__file__).resolve().parent / ".dispatcher.lock"
OFF = Path(__file__).resolve().parent / ".dispatcher_off"
LOGDIR = ROOT / "data" / "logs"
CRASH = LOGDIR / "dispatcher_crash.log"
_CRASH_SEEN: dict[str, float] = {}

MIN_INTERVAL = 600
CLAIM_GRACE_SEC = 240   # 派出后等 tick claim 的宽限：期内队列仍 pending 也不摘槽（见 reconcile_slots）
MAX_PER_DAY = 0   # 0=自适应：按队列可干条数在 48→128 之间伸缩（见 ops/orchestrator.daily_budget）
BASE_PER_DAY = 48
CEILING_PER_DAY = 128
BOOST_PER_ROUND = 8   # 预算批完不再降速：每次判定都把上限抬到「已用 + 一个满槽」（用户 2026-12-07「不要降速跑」）
BOOST_DAILY_CAP = 0   # 0 = 不设日封顶。非 0 时退回老的「降速续跑」逻辑，留给想管住的时候用
POLL_SEC = 10
HEARTBEAT_MIN_GAP_SEC = 60   # 常驻循环空闲心跳的最小间隔：进程活着也最多 60s 一行（audit 正常周期按 70s 判）
GUARD_STALE = 900
FAST_TICK = 2         # 轻量探活间隔：只看「槽位退出了没」「有没有收工提醒」，不读队列、不写盘
WAKE = Path(__file__).resolve().parent / ".dispatcher_wake"
PAUSE = Path(__file__).resolve().parent / ".dispatcher.pause"
STOP = Path(__file__).resolve().parent / ".dispatcher.stop"
_BOOT_TS = time.time()  # 本进程启动时刻：--status 据此判 release_needed（模块是否比进程新）
STOP_MAX_AGE = 900           # stop 信号新鲜度上限：超过 15 分钟视为残留，不触发 drain
DEFAULT_DRAIN_TIMEOUT = 900   # 优雅停机：等子进程收敛的最长秒数；超时不 kill，残留交 B2 守护
FAMINE_RECHECK_INTERVAL = 3600  # FAMINE 告警每小时至多一次
MAX_PARALLEL = 8      # 硬上限；默认按 CPU 核数折半算，见 default_parallel()


def default_parallel() -> int:
    """默认并行度 = 硬上限 MAX_PARALLEL（2026-12-07 用户：派工器默认最大并发）。

    旧实现按 CPU 折半（16 核→8、8 核→4），换台机器默认就悄悄降一半，用户没要求降速
    却被降。现在默认永远顶格，想手动降用 `--max-parallel N`；在弱机上要改默认值，
    设环境变量 `AQS_MAX_PARALLEL=N`（仍夹在 1~MAX_PARALLEL）。
    """
    raw = os.environ.get("AQS_MAX_PARALLEL")
    if raw:
        try:
            return max(1, min(MAX_PARALLEL, int(raw)))
        except (TypeError, ValueError):
            pass
    return MAX_PARALLEL
SLOTS = Path(__file__).resolve().parent / ".dispatcher_slots.json"
# 状态/槽位表的注入口（q-476）：单测与 `--once --dry-run` 演练用环境变量指到临时文件，
# 绝不改生产 .dispatcher_state.json / .dispatcher_slots.json——前者记着当日预算与租约，
# 后者记着别的路正在跑的真实 pid。默认不设变量 = 走生产路径，行为不变。
STATE_ENV = "AQS_DISPATCHER_STATE"
SLOTS_ENV = "AQS_DISPATCHER_SLOTS"


def state_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    raw = os.environ.get(STATE_ENV, "").strip()
    return Path(raw) if raw else STATE


def slots_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    raw = os.environ.get(SLOTS_ENV, "").strip()
    return Path(raw) if raw else SLOTS

TICK_PROMPT = """这是 ops/dispatcher.py 唤起的自动 tick（无人值守，没有人在旁边确认）。
工作目录 D:\\Projects\\a-share-quant-selector。
开工第一件事：跑 `python ops/handoff.py brief`，读上一位留下的交接（他干了什么、卡在哪、下一步该接哪件），
简报里还会列出**同时在跑的另外几路各自在改哪些文件**——先看这个，别捡别人正在做的事。
接着跑 `python ops/worklog.py capsule <你的任务号>`（任务号见派工器注入的 ASTOCK_TASK）：它给的是
**跨平台接手胶囊**（目标/验收/基线/上一棒做到哪/已有测试证据/下一动作），比厂商会话可靠；没有账就先
`python ops/worklog.py open <任务号> --title "..." --goal "..." --accept "..."`。
每完成一个可验证步骤（改完代码、跑完测试、拿到报告数字）立刻
`python ops/worklog.py checkpoint <任务号> --phase <recon|implement|test|review|handoff> --did "<做了什么>" --next "<下一步>"`；
没有 next 不许收工，下一位不猜你的进度。
`python ops/swarm.py audit` 报 critical（单通道/接手缺口）时，先处置或降并发，别硬开新路。
不要重复劳动；如果你这一轮收工时还有没做完的，用 `python ops/handoff.py` 的口径写清在 decisions_log。
然后严格按 ops/README.md「一次 tick 的标准流程」执行：
开工先读 GOAL.md 与 AUTONOMY.md；然后在认领前把这一轮准备动的文件列出来跑
`python ops/board.py check --files a.py,reports/b.md`——rc=1 就是有人正在写，立刻换一条活或换一组文件，别硬上；rc=0 再
python ops/queue.py stats / due / next（q-665：开工第一步是黑板，不是认领）。
一次 run 内一个接一个做，直到队列空或用满 40 分钟——不要只做一条就走（v2：跑得勤不如跑得深）。
多路协作（8 路并行，别人也在改文件，你不做也有人做——但撞了就两边白干）：
- claim 时把你这一轮**实际要动的文件**显式写出来：`python ops/queue.py claim --id q-0xx --by q-0xx --files a.py,reports/b.md`；
  任务登记的 files 太粗（比如整个目录）就更要写细；不声明或声明成目录，会被别人按「独占」避让，整队退化成串行。
- 每推进一步 `python ops/board.py step --task q-0xx --note "<改了什么、测试过没>"`，让别的路看得见你的进度；
  收工 done/fail 时黑板自动摘掉，不用手动 leave。
- 想确认某个文件有没有人在动：`python ops/board.py check --files a.py,reports/b.md`（rc=1 就是撞了，换别的事做）。
供给侧（别让 8 路空转等晚上）：`queue.py stats` 里可干 < 3、而待办有一批 defer 到几小时后的任务时，
先拆「准备件」——把到点才跑的任务里**现在就能做的那一半**拆出来：写核对脚本、造坏样本、
用历史数据干跑一遍，验收口径是「原任务到点后只需要跑一条命令」。准备件必须带 files、不和原任务重叠，
产出是脚本 + 测试 + 一份预演报告（不是又一份分析）。2026-12-07 上午就是靠这个把白天的空槽填上的。
每条都要写代码、跑测试、给出真实输出，不许只写文档充数；测试通过后按自主区提交推送
（规模口径按类目见 AUTONOMY §4.1：业务代码 ≤3 文件/300 行、支撑 ≤12/800、生成物 ≤12/2000、硬顶 15/1200，
提交前跑 `python ops/commit_scale.py check --staged`，rc=3 先拆批，不许拿 --no-verify 蒙混；
推送失败跑 `python ops/push_guard.py`，它临时借 7890 代理、推完只关自己拉起的进程树）；
关闭时 queue.py done --note 写清证据。
然后跑 python ops/plan.py health：低于缓冲线就从 GOAL.md §6 拆 3-8 条可验收待办
（plan.py add，必须带 accept，禁止写空泛任务），补到 ≥8 条再 queue.py refill（现在 8 路并行，槽位比活多就是白等）——
池子空了派工器会一直 idle，断供比跑得慢更贵。
收尾前再读一遍 GOAL.md，并在 reports/decisions_log.md 留一行。
留痕（用户硬要求：谁、什么时候、干了什么，必须可查）：claim/done/fail、每次推送、每次拿放
git 写锁，已经由 queue.py / push_guard.py / gitlock.py 自动写进 `data/logs/journal.jsonl`，
你不用管；机器记不下的是「为什么这么改」，关键抉择补一条
`python ops/journal.py log --action decision --detail "<一句话：改了什么、为什么>"`，
收工前 `python ops/journal.py stats` 看一眼今天有没有你的记录（没有就是漏了）。
并行写盘：现在可能是 8 路同时跑，**git 写操作（add/commit/推送）必须先
`python ops/gitlock.py acquire --wait 600` 拿锁，做完立刻 `python ops/gitlock.py release`**
（失败也要 release）——不拿锁就 commit，多路会撞 .git/index.lock，谁的提交都进不去；
也不许 `git checkout -- .` / `git clean` 清工作区，那会抹掉另一路还没提交的改动。
只读命令（status/log/diff/show）不用锁。
**提交只带本路文件**：暂存区是多路共享的，别的 tick 也会 `git add`；裸 `git commit` 会把别人的活一起带走
（2026-12-07 实测：q-185 的提交吞了 q-182 的 4 个文件，含报告）。一律
`git commit -m "<msg>" -- <本路 files>`（按路径提交，不碰索引里的其他条目）；
判规模用 `python ops/commit_scale.py check --paths <本路 files>`——多路并发时 `--staged` 会把别人的改动算进来而虚高。
红线：不改 strategy/（实验只在 strategy_lab/ 副本，晋升按 AUTONOMY §1.3.1）；不常驻 FlClash（仅推送失败时走 ops/push_guard.py 的 7890 代理，推完只关自己拉起的、不动预设实例）；不创建或修改定时任务；不启动第二个 dispatcher；
不宣称已实现盈利；命中 AUTONOMY §1.3 五条就停手并留痕。到 40 分钟立即收尾，不要硬撑。"""


COORDINATOR_PROMPT = """这是 ops/dispatcher.py 唤起的「统筹车道」tick——你只做全局调度与收口，不是执行工。
工作目录 D:\\Projects\\a-share-quant-selector。
先按派工器注入的任务号 claim 自己这一条；claim 成功后，这一轮只做统筹，不许把研究/运维/数据/审计/文档的活抢过来做。

## 你的边界
- 统筹车道是保留席：只负责看全局、补供给、消冲突、收口轮次；不写业务代码、不跑回测、不替别的车道交付。
- 唯一允许写的文件是本任务登记的 reports/ 统筹报告与 data/rounds/<当前轮>/coordinator.md；不改 strategy/，不改别人的脚本。
- 别的车道正在跑是正常状态：你的职责不是替代它们，而是确认它们在正确的车道、没有超配、没有文件互撞，并给下一轮补活。
- 不许把普通运维/研究任务标成 orchestrate 来占保留席；发现误标，按 COLLAB/ROUND_PROTOCOL 改回原车道（必要时 `python ops/collab.py apply-lanes`，但要说明影响）。
- 不启动第二个 dispatcher，不创建/修改定时任务，不宣称盈利。

## 开工看板（按顺序执行，先读后写）
1. `python ops/collab.py status`：看当前轮、统筹任务、六车道占用、在跑、设备。
2. `python ops/collab.py lanes`、`python ops/collab.py capacity`、`python ops/collab.py devices`：找空车道、超配车道、离线/缺能力设备。
3. `python ops/collab.py assign`：这是本轮供给建议；不要把 assign 没选中的任务硬塞进已满车道。
4. `python ops/queue.py stats`、`python ops/queue.py due`：看可干/待办/defer，别让空车道等活。
5. `python ops/round.py status` 或读 `data/rounds/current.json` / `data/rounds/latest_handoff.json`：以当前轮和 latest_handoff 为准；`round-003/` 的旧 coordinator.md 只能当历史格式参考，绝不当本轮交接。
6. `python ops/worklog.py capsule <你的任务号>`：读上一棒做到哪、下一动作；`python ops/swarm.py audit` 报 critical 时先处置或降并发。

## 判断与动作
- 空车道：从 GOAL §6 拆 3-8 条可验收任务，`python ops/plan.py add` 必须带 files + accept，再 `python ops/queue.py refill`；优先补研究/数据/审计/文档，不要把所有新活都写成统筹。
- 超配车道：只记录并停止继续往该车道派活；不擅自 kill 在跑进程、不改别人任务状态；在报告里写清超配数和建议。
- 文件冲突：用 `python ops/board.py check --files ...` / `collab.py assign` 的 holds 判断；冲突任务不硬派，换文件或换活。
- 统筹保留席被误占：先核对 `is_coordinator_task`，非统筹任务改回 ops/research；统筹槽只能有一个真统筹。
- 跨设备：用 `python ops/collab.py dispatch --device <id> --tasks <task>` 把远端可接的活打包并记租约；没有租约的任务不许假装已派给远端。
- 轮次收口：只在所有终态都满足时 close→converged；未收敛就写预交接和下一动作，不伪造正式 handoff。

## 交付与收尾
- 写 `reports/collab_orchestrate_<日期>.md`（或任务指定报告）：六车道占用、空/超配、设备能力、冲突、下一轮供给 3-8 条（每条带验收口径）。
- 写 `data/rounds/<当前轮>/coordinator.md`：本轮 done/未完成/下一棒/风险，明确标注预交接还是正式交接。
- 只提交本任务报告文件；`git commit` 按路径带本路文件，先拿 gitlock；不夹带别人的代码。
- 收尾 `python ops/queue.py done --id <任务号> --by <任务号> --note "证据..."`，并 `python ops/journal.py log --action decision ...` 留一句为什么这么调度。
- 到 40 分钟立即收尾；没有 next 不许收工。"""


REVIEW_PROMPT = """这是 ops/dispatcher.py 唤起的「每日复核 tick」——只读审计，不是开发 tick。
工作目录 D:\\Projects\\a-share-quant-selector。
第一步：跑 `python ops/review.py packet`，它会把当天（本地日期）的 commits、逐文件增删、工作区状态、
决策日志条数和自动预判写成 reports/reviews/packet_YYYY-MM-DD.md，并打印路径。
第二步：打开 packet，逐条核对，不许只看 commit message：
- 这个 commit 声称的功能，diff 里真的有吗？关键函数/字段/测试是否对得上；
- 它说「测试通过」，handoff/日志里有没有真实 pytest 输出？没证据就记 WARN，发现假话记 FAIL；
- 有没有把样本内/回测数字当成实盘收益写进报告；
- 有没有碰 strategy/ 生产代码（strategy_lab/ 副本不算）；
- 抽查 1-2 个报告数字，和代码输出/JSON 对得上吗。
第三步：写 reports/reviews/review_YYYY-MM-DD.md：开头一行总判定 PASS / FAIL（FAIL 写原因）；
每条 commit 一小节，结论 + 证据（文件:行、命令输出、报告路径）；最后一节「需要人看的一件事」，
只写一件最值得人拍板的事，没有就写「无」。
第四步（必做，这是审计→执行的最后一公里）：在报告末尾追加一个 ```enroll 代码块，把你判定的
**可执行**问题逐行写进去，格式 `key|标题|可验收口径|目类|优先级`（目类默认 t4_infra，优先级默认 1）：
- 已经登记过的用 `@b-030` 开头当 key，只做关联不再新建；
- key 要短且稳定（同一问题明天还在，用同一个 key，脚本靠它去重）；
- 「可验收口径」必须能判定真假，不许写「优化一下」这种。
然后是 `python ops/review.py enroll`：它自动读这个块 + 自动规则，去重写进 ops/backlog.json，
FAIL 级与手写条目直接进 ops/queue.json，派工器下一轮就派人干。别手工 `plan.py add`，会重。
红线：只读。不改任何业务代码（ops/review.py 自身 bug 除外，但要单独说明）；不跑训练/大回测；
不新建或修改定时任务；复核报告可提交推送（≤3 文件），不夹带业务改动。
收尾顺序：`python ops/queue.py done --note "review PASS/FAIL：<一句话> 证据 reports/reviews/review_YYYY-MM-DD.md"`
→ `python ops/review.py mark --result PASS|FAIL --note "..."` → **`python ops/review.py enroll`**
→ `python ops/queue.py refill`。enroll 之后队列里就有活，派工器不用等第二天。
留痕：mark 与 enroll 已自动写 `data/logs/journal.jsonl`（谁、几点、判了什么、登了几条），
不用你手记；但「为什么判 FAIL」的判断依据，补一条
`python ops/journal.py log --action decision --detail "<一句话理由>"`。
并行写盘：可能是 8 路同时跑，**提交与推送前必须先 `python ops/gitlock.py acquire --wait 600`，
做完立刻 `python ops/gitlock.py release`**（失败也要 release）；不拿锁会撞 .git/index.lock，
也不许 `git checkout -- .` / `git clean` 清工作区（会抹掉另一路未提交的改动）。
提交同样只带本路文件：`git commit -m "<msg>" -- <本路 files>`；判规模用
`python ops/commit_scale.py check --paths <本路 files>`（`--staged` 在多路并发时会虚高）。"""


def _now() -> datetime:
    return datetime.now()


def read_state(root: Path = ROOT) -> dict:
    """读队列。queue.json 是 os.replace 原子写的，不拿锁直接读也安全。"""
    store = root / "ops" / "queue.json"
    blank = {"error": "", "busy": "", "busy_count": 0, "busy_ids": [],
             "pending": 0, "claimable": 0, "deferred": 0, "done": 0}
    try:
        data = json.loads(store.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return dict(blank, error="queue.json 不存在")
    except (ValueError, OSError) as exc:
        return dict(blank, error=f"{type(exc).__name__}: {exc}")
    items = data.get("items") or []
    stamp = _now().isoformat(timespec="seconds")
    running = [i for i in items if i.get("status") == "in_progress"]
    pending_raw = [i for i in items if i.get("status") == "pending"]
    # 同一个 task id 在队列里有两条时，只算一条可干——不然 decide 的「N 条可干」
    # 和 plan 实际给出的候选数对不上（2026-12-07 01:21 q-148 三条重复登记即如此）。
    seen: set[str] = set()
    pending = []
    for i in pending_raw:
        tid = str(i.get("id") or "")
        if tid and tid in seen:
            continue
        seen.add(tid)
        pending.append(i)
    # q-332 补：可干口径必须同时认 not_before 与 defer_until。旧实现只看 defer_until，
    # 于是「只有 not_before 挡住」的任务在这里被算成可干、到了 plan() 又被挡回，
    # 每轮白开一次 run；反过来也会让 --status 的「可干 N 条」与实际派得出去的条数不符。
    deferred = [i for i in pending
                if any(str(i.get(f) or "") > stamp for f in ("not_before", "defer_until"))]
    return {
        "error": "",
        "busy": str(running[0].get("id") or "") if running else "",
        # 2026-12-07 q-332：busy 只留第一条是给 decide 的「有人在跑」判断用的，
        # --status 却拿它当全部在跑数——slots 文件一滞后就显示「在跑=无/0 路」。
        # 队列的 in_progress 才是实际在跑，展示口径必须按条数+名单来。
        "busy_count": len(running),
        "busy_ids": [str(i.get("id") or "") for i in running if i.get("id")],
        "pending": len(pending),
        "claimable": len(pending) - len(deferred),
        "deferred": len(deferred),
        "done": len([i for i in items if i.get("status") == "done"]),
    }


_SUPPLY_FALLBACK_WARNED: dict[str, bool] = {"v": False}


def supply_snapshot(root: Path = ROOT) -> dict:
    """可干口径快照：优先 ``plan.supply_view()``，与 plan.py 永久同源，不再保留第二套算法。

    A 线接口未就绪（import 失败 / 无此函数 / 返回结构不对）时回落 :func:`read_state`
    内置旧算法，且只 journal warn 一次，不每轮刷屏。返回字段在旧口径上增补
    ``refillable / verdict / reasons / supply_source``。
    """
    legacy = read_state(root)
    try:
        plan_mod = _sibling("plan")
        sv = plan_mod.supply_view()
        if not isinstance(sv, dict):
            raise TypeError(f"supply_view 返回 {type(sv).__name__}，不是 dict")
        snapshot = dict(legacy)
        snapshot["claimable"] = int(sv.get("claimable"))
        snapshot["refillable"] = int(sv.get("refillable") or 0)
        snapshot["verdict"] = str(sv.get("verdict") or "OK")
        snapshot["reasons"] = sv.get("reasons") or []
        snapshot["supply_source"] = "plan.supply_view"
        return snapshot
    except Exception as exc:  # noqa: BLE001 —— A 线接口未就绪时不能拖住派工
        if not _SUPPLY_FALLBACK_WARNED["v"]:
            _SUPPLY_FALLBACK_WARNED["v"] = True
            msg = (f"plan.supply_view 不可用（{type(exc).__name__}: {exc}），"
                   "本轮回落 dispatcher 内置旧口径；接口就绪后自动切回同源")
            print(f"{_now().strftime('%H:%M:%S')} warn｜{msg}", flush=True)
            try:
                _sibling("journal").log("warn", msg, "", actor_id=f"dispatcher:{os.getpid()}")
            except Exception:  # noqa: BLE001
                pass
        legacy["supply_source"] = "legacy"
        legacy["refillable"] = 0
        legacy["verdict"] = "OK"
        legacy["reasons"] = []
        return legacy


def decision_ledger_line() -> str:
    """--status 只读接线决策台账：``tally_line()`` 返回纯字符串；任何异常降级「台账未就绪」。

    台账模块由另一条线并行新建（ops/decision_ledger.py）；这里不实现台账、不写盘、不加锁。
    tally_line() 自身已带「决策：」前缀，调用方直接整行打印，不再二次加前缀。
    """
    try:
        line = _sibling("decision_ledger").tally_line()
        if isinstance(line, str) and line.strip():
            return line.strip()
    except Exception:  # noqa: BLE001 —— 台账未就绪不许拖垮 --status
        pass
    return "决策：台账未就绪"


def running_text(state: dict) -> str:
    """--status 的「在跑」一行：按队列 in_progress 的实际条数与名单展示。

    q-332：08:09–08:40 队列里明明有 5 条 in_progress，slots 文件却是空的，
    `--status` 只看 `busy`（第一条）和 slots 路数，于是显示「0 路在跑」。
    队列是唯一事实来源，slots 只是派工器自己的记账；两者不一致时先报队列的数。
    """
    ids = list(state.get("busy_ids") or ([state["busy"]] if state.get("busy") else []))
    n = int(state.get("busy_count") or len(ids))
    if not n:
        return "在跑=无"
    shown = "、".join(ids[:8]) + ("…" if len(ids) > 8 else "")
    return f"在跑={n} 条（{shown}）"


def slots_text(state: dict, slots: list[dict]) -> str:
    """--status 的「并发槽位」一行；与「在跑」同一口径：只数仍在 in_progress 的槽位。"""
    busy_ids = {str(x) for x in (state.get("busy_ids") or [])}
    live_slots = [s for s in slots if str(s.get("task") or "") in busy_ids]
    stale_n = len(slots) - len(live_slots)
    pids = ", ".join(str(s.get("pid")) for s in live_slots) or "无"
    n = int(state.get("busy_count") or 0)
    line = f"并发槽位：{len(live_slots)} 路（pid {pids}）"
    if n > len(live_slots):
        line += f"｜队列实有 {n} 条 in_progress（槽位记录滞后，以队列为准）"
    if stale_n > 0:
        line += f"｜{stale_n} 条陈旧槽位待对账摘除"
    return line


def _review_pending(root: Path = ROOT) -> bool:
    """单槽模式用：下一条可领取的待办是不是复核 tick（决定给哪套提示词）。"""
    try:
        items = json.loads((root / "ops" / "queue.json").read_text(encoding="utf-8")).get("items") or []
    except (OSError, ValueError):
        return False
    stamp = _now().isoformat(timespec="seconds")
    return any(
        i.get("status") == "pending"
        and i.get("review")
        and all(str(i.get(f) or "") <= stamp for f in ("not_before", "defer_until"))
        for i in items
    )


def decide(
    state: dict,
    *,
    now: datetime,
    last_launch: datetime | None,
    launches_today: int,
    min_interval: int = MIN_INTERVAL,
    max_per_day: int = MAX_PER_DAY,
    just_refilled: bool = False,
) -> tuple[str, str]:
    """纯函数：输入队列状态与节流参数，输出 (动作, 理由)。

    动作只有五种：wait（有人在干或冷却中）/ refill（空且没补过）/ launch（该干活了）/
    idle（没活可干）/ hold（读不出队列或触到上限）。
    """
    if state.get("error"):
        return "hold", f"队列读不出：{state['error']}"
    if max_per_day <= 0:
        max_per_day = _sibling("orchestrator").daily_budget(now, state.get("claimable", 0))
    if state.get("busy"):
        n = int(state.get("busy_count") or 1)
        if n > 1:
            return "wait", f"在跑 {state['busy']} 等 {n} 条，等它们结束"
        return "wait", f"在跑 {state['busy']}，等它结束"
    if state.get("claimable", 0) > 0:
        if launches_today >= max_per_day:
            return "hold", f"今日已唤起 {launches_today} 次，达上限 {max_per_day}"
        if last_launch is not None:
            gap = (now - last_launch).total_seconds()
            if gap < min_interval:
                return "wait", f"冷却中，还差 {int(min_interval - gap)} 秒"
        return "launch", f"空闲且有 {state['claimable']} 条可干"
    if state.get("pending", 0) == 0 and not just_refilled:
        return "refill", "空闲且无待办"
    if state.get("deferred", 0):
        return "idle", f"可干的 0 条（{state['deferred']} 条被 defer 挡住）"
    return "idle", "补货后仍无待办"


def load_state(path: Path | None = None) -> dict:
    path = state_path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, OSError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("launches", {})
    data.setdefault("assigned", {})
    return data


def save_state(data: dict, path: Path | None = None) -> None:
    path = state_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_runtime_state(
    *,
    phase: str,
    slots: list[dict] | None = None,
    root: Path = ROOT,
    state_path: Path | None = None,
    extra: dict | None = None,
) -> dict:
    """增量合并地写运行态快照（守护探活 / drain 收口用）。

    已有字段（launches / assigned / quota / revive / budget_today ...）一律保留，
    只补 ``pid / phase / started_at / slots / updated_at``；绝不全量覆盖，
    否则今日预算与 assigned 租约台账会丢。
    """
    st = load_state(state_path)
    st["pid"] = os.getpid()
    st["phase"] = phase
    st.setdefault("started_at", _now().isoformat(timespec="seconds"))
    st["slots"] = [
        {k: v for k, v in s.items() if not k.startswith("_")}
        for s in (slots or [])
    ]
    st["updated_at"] = _now().isoformat(timespec="seconds")
    if extra:
        st.update(extra)
    save_state(st, state_path)
    return st


def last_launch_of(state: dict) -> datetime | None:
    try:
        return datetime.fromisoformat(state["last_launch_at"])
    except (KeyError, TypeError, ValueError):
        return None


def launches_today(state: dict, now: datetime) -> int:
    return int(state["launches"].get(now.date().isoformat(), 0) or 0)


def boost_used(state: dict, now: datetime) -> int:
    return int((state.get("boost") or {}).get(now.date().isoformat(), 0) or 0)


def effective_budget(state: dict, now: datetime, base: int) -> tuple[int, str]:
    """预算批完后的续跑口径。返回 (上限, 说明)。

    2026-12-07 两次改口径：
    - 先是「降速续跑」（每小时 +4、日封顶 48），为了别在 8 槽上空等零点；
    - 用户随后明确「不要降速跑」，所以默认改成**全速续跑**：上限抬到「已用 + 一满槽」，
      等于只剩并发上限、没有日上限（BOOST_DAILY_CAP=0）。仍保留封顶能力：把
      BOOST_DAILY_CAP 设成非 0 就退回老的每小时 +BOOST_PER_ROUND 降速逻辑。
    跨天换 key，boost 计数自然归零。
    """
    if int(base) <= 0:
        return base, ""
    launched = launches_today(state, now)
    if launched < int(base):
        return base, ""
    used = boost_used(state, now)
    if BOOST_DAILY_CAP and used >= BOOST_DAILY_CAP:
        return base, f"续跑额度已用尽（{used}/{BOOST_DAILY_CAP}），明天零点恢复"
    if BOOST_DAILY_CAP:
        return (launched + BOOST_PER_ROUND,
                f"预算已用尽（{launched}/{base}），续跑 +{BOOST_PER_ROUND}/轮（日封顶 {BOOST_DAILY_CAP}）")
    return (launched + BOOST_PER_ROUND,
            f"预算已用尽（{launched}/{base}），全速续跑（不设日封顶）")


_LAST_BEAT: dict[str, datetime] = {}


def record(action: str, reason: str, state: dict, *, root: Path = ROOT,
           min_gap: float = 0.0, now: datetime | None = None) -> bool:
    """一行 JSONL 心跳 + 覆盖式状态文件，方便事后查「它到底为什么没干活」。

    ``min_gap>0`` 时按 root 做进程内节流：距上次落行不足 ``min_gap`` 秒就跳过并返回
    False。节流是给常驻循环的**空闲心跳**用的——循环 2 秒一轮、10 秒一次体检，
    不节流会把 dispatcher.jsonl 刷到每天数万行（q-557 前它干脆一行都不写）。
    """
    ts = now or _now()
    logdir = Path(root) / "data" / "logs"
    key = str(logdir.resolve())
    if min_gap > 0:
        last = _LAST_BEAT.get(key)
        if last is not None and (ts - last).total_seconds() < float(min_gap):
            return False
    _LAST_BEAT[key] = ts
    logdir.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": ts.isoformat(timespec="seconds"),
        "action": action,
        "reason": reason,
        "busy": state.get("busy", ""),
        "claimable": state.get("claimable", 0),
        "pending": state.get("pending", 0),
    }
    with (logdir / "dispatcher.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return True


def idle_heartbeat(state: dict, *, root: Path = ROOT, now: datetime | None = None) -> bool:
    """常驻循环的空闲心跳：本轮没有唤起决策时也落一行 ``action=idle``。

    为什么有这行（q-557）：真正常驻的是 :func:`multi_loop`，而 ``record`` 原先只在
    ``run_once``（--once / 单路）里调，于是派工器活着的时候 dispatcher.jsonl 也一行不写，
    ``heartbeat_sampling_audit`` 把「在跑且闲着」的分钟全算成没有观测，连续覆盖只有 4.9%。
    这里复用同一行格式（claimable 仍是 plan.supply_view 的口径，不许瞎填 0），
    只按 :data:`HEARTBEAT_MIN_GAP_SEC` 节流到 ≤1 行/分钟。
    """
    if not state:
        return False  # 没拿到本轮供给快照就不写：缺 claimable 的假 0 会被算成供断分钟
    return record("idle", "常驻循环心跳（本轮无唤起决策）", state, root=root,
                  min_gap=HEARTBEAT_MIN_GAP_SEC, now=now)


def do_refill(root: Path = ROOT, timeout: int = 180) -> tuple[int, str]:
    proc = _PROC.run(
        [sys.executable, str(root / "ops" / "queue.py"), "refill"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        stdin=subprocess.DEVNULL,  # 无人值守必须关标准输入，否则子进程可能一直等输入
    )
    return proc.returncode, (proc.stdout or "").strip()


def build_launch_cmd(cli: str, root: Path, prompt: str, mode: str = "always_allow") -> list[str]:
    """把 CLI 路径翻译成可被 subprocess 直接执行的命令。

    .cmd/.bat 必须经 cmd.exe、.ps1 必须经 powershell，CreateProcess 不能直接起脚本；
    .exe 与无扩展名入口原样执行。
    """
    suffix = Path(cli).suffix.lower()
    if suffix in (".cmd", ".bat"):
        base = [os.environ.get("COMSPEC", "cmd.exe"), "/c", cli]
    elif suffix == ".ps1":
        base = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", cli]
    else:
        base = [cli]
    # 2026-12-07（q-430 卡审批 43 分钟的根因）：`-p <提示词>` 走 argv 时，CLI 把这次
    # 调用当成可交互会话，写文件/改文件会弹「请允许写入」并一直等人点——无人值守必死。
    # 实测 `-p -`（提示词走 stdin、写完即 EOF）走批处理路径：Write/Edit 直接执行不弹审批。
    # 另：`--permission-mode` 等 Native 选项必须放在 `-p` 之前，放后面会被吞进提示词。
    return base + [
        "-C",
        str(root),
        "--permission-mode",
        mode,
        "--output-format",
        "text",
        "-p",
        "-",
    ]


def find_cli(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    # 多后端路由壳（2026-12-07 限流事故后加的）：ASTOCK_CLI 指到 ops/win/doubao_multi.cmd 时，
    # 派工器仍按 doubao 的老参数调用，由壳负责换后端。缺省不设 = 行为完全不变。
    routed = os.environ.get("ASTOCK_CLI")
    if routed:
        return routed
    for name in ("doubao.cmd", "doubao"):
        cand = Path(os.environ.get("APPDATA", "")) / ".." / "Local" / "Programs" / "nodejs" / name
        cand = cand.resolve()
        if cand.exists():
            return str(cand)
    found = _PROC.run(
        ["where.exe", "doubao"], capture_output=True, text=True, errors="replace"
    )
    lines = [ln.strip() for ln in (found.stdout or "").splitlines() if ln.strip()]
    for ln in lines:
        if ln.lower().endswith(".cmd"):
            return ln
    if lines:
        return lines[0]
    raise FileNotFoundError("找不到 doubao CLI，用 --cli 指定")


def do_launch(
    root: Path, cli: str, prompt: str, mode: str, timeout: int
) -> tuple[int, Path]:
    """同步唤起一次 tick 并等它结束（这就是「等执行完再接下一轮」）。

    踩过的坑：不关 stdin 时 `doubao -p` 会当成交互式会话在等键盘输入，
    进程 0 CPU 挂 10 分钟以上也不报错——必须显式 DEVNULL。
    2026-12-07 修正：改为 `-p -` 从 stdin 喂提示词（写完立刻 EOF），既满足「关 stdin」
    又走批处理路径，写文件/改文件不再弹「请允许写入」。
    """
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log = LOGDIR / f"dispatcher_launch_{_now().strftime('%Y%m%d_%H%M%S')}.log"
    cmd = build_launch_cmd(cli, root, prompt, mode)
    env = dict(os.environ, ASTOCK_DISPATCHED="1")
    with log.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("$ " + " ".join(cmd) + "\n\n")
        fh.flush()
        proc = _PROC.run(
            cmd,
            cwd=str(root),
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=timeout,
            input=prompt.encode("utf-8"),
        )
    return proc.returncode, log


# ── 额度熔断（quota breaker，q-287；2026-12-07 用户点名） ─────────────────────
# 余额耗尽时派工器会一直起 tick、每个 tick 又秒退，把余额烧成空转，日志里只剩一堆
# 「quota/402」。所以这里只数**额度类**失败（不是所有失败）：连续 QUOTA_STREAK_LIMIT 次
# 就写 ops/.dispatcher_off 拉闸，watchdog 也不会再复活（revive 见 OFF 就让路）。
# 判定是「rc 非 0 且日志尾部命中额度关键词」，rc=0 的自述（tick 自己说余额不够但正常收工）
# 一律不算——避免某份报告正文写着「余额不足」就把整个派工器关掉。
QUOTA_OFF_TAG = "quota_breaker"
QUOTA_STREAK_LIMIT = 2
QUOTA_TAIL_BYTES = 24000
QUOTA_REGEXES = (
    re.compile(r"insufficient[ _-]?quota"),
    re.compile(r"quota[ _-]?(?:exceeded|exhausted|reached|insufficient)"),
    re.compile(r"exceeded\s+(?:your|the)?\s*(?:current\s+)?quota"),
    re.compile(r"(?:http|status|error|code)[ _:]*402\b"),
    re.compile(r"\b402[ _-]?(?:payment\s+required|insufficient|quota)"),
    re.compile(r"payment\s+required"),
    re.compile(r"insufficient\s+(?:balance|credit|funds)"),
    re.compile(r"(?:balance|credit)\s+(?:is\s+)?(?:too\s+)?(?:low|insufficient)"),
    re.compile(r"余额(?:不足|已?用尽|用完)"),
    re.compile(r"额度(?:不足|已?用尽|用完|超限)"),
)

# ── 429 全局退避（用户 2026-12-07「1+2」路线②的一半） ─────────────────────
# 账号级限流（Too many requests / 710022004）不是余额耗尽：写硬停机开关要人去删，
# 一小时级限流却会在几十分钟后自己恢复。所以这类失败只做**退避**——停派一段时间
# （300s 起、按连击翻倍，封顶 3600s），且这一次 launch 不计日预算（失败不烧额度）。
RATE_REGEXES = (
    re.compile(r"too many requests", re.I),
    re.compile(r"710022004"),
    re.compile(r"rate[ _-]?limit(?:ed|ing)?", re.I),
)
RATE_BASE_BACKOFF = int(os.environ.get("ASTOCK_RATE_BACKOFF_BASE", "300"))
RATE_MAX_BACKOFF = int(os.environ.get("ASTOCK_RATE_BACKOFF_MAX", "3600"))

# ── launch 错峰（q-668） ────────────────────────────────────────────────────
# 同一轮计划里有多条可派时，spawn 挨着起会把 8 个 CLI 子进程在 1s 内同时打出去，
# 账号级限流更容易被连击命中。默认相邻两条间隔 3s；ASTOCK_LAUNCH_GAP / --launch-gap
# 可配，0 = 关闭。只影响同一轮内的多条 launch，不改变单条任务的正常路径。
LAUNCH_GAP_SEC = 3.0


def launch_gap_seconds() -> float:
    """同轮多条 launch 的最小间隔（秒）；非法值/未设置回落默认 3s，0 = 关闭。"""
    raw = os.environ.get("ASTOCK_LAUNCH_GAP")
    if raw in (None, ""):
        return LAUNCH_GAP_SEC
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return LAUNCH_GAP_SEC


def stagger_delay(last_spawn: float | None, now_mono: float | None = None,
                  gap: float | None = None) -> float:
    """距上一条 launch 还差多少秒才够 ``gap``；不需要等就返回 0。

    时间轴用 ``time.monotonic()``：墙钟被校时/回拨时不会把间隔算成负数或超长。
    """
    g = launch_gap_seconds() if gap is None else max(0.0, float(gap))
    if last_spawn is None or g <= 0:
        return 0.0
    cur = time.monotonic() if now_mono is None else float(now_mono)
    return max(0.0, g - (cur - float(last_spawn)))


def rate_backoff_hold(st: dict, now_ts: float | None = None) -> dict:
    """429 全局退避窗口是否仍生效：是则 ``hold=True``（只停派，不动 OFF/额度熔断）。"""
    rb = (st or {}).get("rate_backoff") or {}
    cur = time.time() if now_ts is None else float(now_ts)
    until = _ts_epoch(rb.get("until")) if rb.get("until") else None
    if until and until > cur:
        left = int(until - cur)
        streak = int(rb.get("streak") or 0)
        return {
            "hold": True,
            "remaining": left,
            "until": rb.get("until"),
            "streak": streak,
            "reason": (f"reason=rate_limit_backoff｜429 退避中，还剩 {left}s"
                       f"（连击 {streak}，至 {rb.get('until')}）"),
        }
    return {"hold": False, "remaining": 0, "until": "", "streak": 0, "reason": ""}


def multi_cli_mode() -> bool:
    """派工器是不是挂在路由壳上跑（多后端）。

    多后端时某一家的 429 由 cli_router 冷却换手解决，不该把整个派工器停掉——
    否则 dsh 明明可用，却因为 doubao 限流全局退避而干等（2026-12-07 实测）。
    """
    if os.environ.get("ASTOCK_MULTI_CLI") == "1":
        return True
    return "doubao_multi" in (os.environ.get("ASTOCK_CLI") or "").lower()


def _log_tail(path, limit: int = QUOTA_TAIL_BYTES) -> str:
    """只读日志尾部：额度报错出现在开头或结尾都算，但没必要时时读几十 MB。"""
    if not path:
        return ""
    try:
        p = Path(path)
        size = p.stat().st_size
        with p.open("rb") as fh:
            if size > limit:
                fh.seek(size - limit)
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def quota_marker(rc, log) -> str | None:
    """这次 tick 退出是不是额度类失败；是则返回命中的关键词。"""
    if rc is None or rc == 0:
        return None
    text = _log_tail(log)
    if not text:
        return None
    for rx in QUOTA_REGEXES:
        m = rx.search(text)
        if m:
            return m.group(0)
    return None


def rate_marker(rc, log) -> str | None:
    """这次 tick 退出是不是账号级限流（429）；是则返回命中的关键词。"""
    if rc is None or rc == 0:
        return None
    text = _log_tail(log)
    if not text:
        return None
    for rx in RATE_REGEXES:
        m = rx.search(text)
        if m:
            return m.group(0)
    return None


def off_switch_info(off: Path | None = None) -> dict:
    """停机开关现状：在不在、是不是额度熔断拉下的闸。"""
    p = off or OFF
    try:
        head = ((p.read_text(encoding="utf-8").splitlines() or [""])[0] if p.exists() else "")
    except OSError:
        head = ""
    return {"exists": p.exists(), "quota": head.startswith(QUOTA_OFF_TAG), "line": head}


def pause_status(root: Path = ROOT) -> dict:
    """人工暂停文件（协议 v2 §11）：存在且未过期 → ``paused``；到点 → ``expired``。

    与故障停机开关 ``OFF`` 分开：pause 是人工暂时不派新活，进程存活、心跳照写，
    不是故障、不许自己消失。agent 不写/删这个文件，只能人操作。读盘失败按未暂停，
    不拖住主循环。
    """
    res = {"paused": False, "expired": False, "by": "", "until": "", "reason": ""}
    try:
        if not PAUSE.exists():
            return res
        data = json.loads(PAUSE.read_text(encoding="utf-8"))
        res["by"] = str(data.get("by") or "")
        res["until"] = str(data.get("until") or "")
        res["reason"] = str(data.get("reason") or "")
        if res["until"]:
            ts = _ts_epoch(res["until"])
            if ts is not None and time.time() >= ts:
                res["expired"] = True
                return res
        res["paused"] = True
    except Exception:  # noqa: BLE001 —— 暂停文件读坏不影响主流程
        return res
    return res


def release_needed(root: Path = ROOT) -> tuple[bool, str]:
    """协议 v2 §9.0：是否需要发布重启。比对核心模块 mtime 与本进程启动时刻。

    任一被管模块在进程启动后被改过（mtime > ``_BOOT_TS``）→ ``(True, 原因)``；
    否则 ``(False, 原因)``。只读本地文件，不触网。供人判断要不要统一启动，派工器不自重启。
    """
    managed = ["dispatcher.py", "queue.py", "plan.py", "orchestrator.py", "proc.py"]
    changed: list[str] = []
    here = Path(__file__).resolve().parent
    for name in managed:
        p = here / name
        try:
            if p.exists() and p.stat().st_mtime > _BOOT_TS:
                changed.append(name)
        except OSError:
            continue
    if changed:
        return True, "模块较进程启动更新：" + "、".join(changed)
    return False, "核心模块均不新于本进程启动时刻"


def note_quota_outcome(
    rc,
    log,
    task: str = "",
    *,
    state_path: Path | None = None,
    off: Path | None = None,
    root: Path | None = None,
) -> dict:
    """记一路 tick 的退出结果；连续额度类失败达阈值就拉闸 + 留痕。

    返回 {"quota": bool, "marker": str, "streak": int, "tripped": bool}。
    非额度类退出会把连击清零——熔断只认「连续」。
    """
    sp = Path(state_path or STATE)
    st = load_state(sp)
    q = dict(st.get("quota") or {})
    marker = quota_marker(rc, log)
    now = _now().isoformat(timespec="seconds")
    res = {"quota": bool(marker), "marker": marker or "", "streak": 0, "tripped": False}
    if marker:
        streak = int(q.get("streak") or 0) + 1
        q.update({"streak": streak, "marker": marker, "task": task, "rc": rc, "at": now})
        res["streak"] = streak
        if streak >= QUOTA_STREAK_LIMIT:
            op = Path(off or OFF)
            res["tripped"] = True
            q["tripped_at"] = now
            created = False
            if not op.exists():
                try:
                    op.parent.mkdir(parents=True, exist_ok=True)
                    op.write_text(
                        f"{QUOTA_OFF_TAG}\t{now}\t连续 {streak} 次额度类失败\t"
                        f"最后一路 {task or '?'} rc={rc} 命中「{marker}」\n"
                        "恢复：充值/换额度后删掉本文件，再 python ops/dispatcher.py --revive\n",
                        encoding="utf-8",
                    )
                    created = True
                except OSError as exc:
                    res["tripped"] = False
                    print(f"{_now().strftime('%H:%M:%S')} error｜写停机开关失败：{exc}", flush=True)
            if created or off_switch_info(op)["quota"]:
                msg = (
                    f"额度熔断：连续 {streak} 次额度类失败（最后 {task or '?'} rc={rc} 命中「{marker}」），"
                    f"已写 {op.name} 停派；恢复：删开关 + python ops/dispatcher.py --revive"
                )
                print(f"{_now().strftime('%H:%M:%S')} OFF｜{msg}", flush=True)
            if created:
                try:
                    _sibling("journal").log("warn", msg, task,
                                            actor_id=f"dispatcher:{os.getpid()}")
                except Exception:  # noqa: BLE001 —— 留痕失败不许拦住拉闸
                    pass
                try:
                    _sibling("decisions").append(
                        decision=f"额度熔断：连续 {streak} 次 tick 因额度类错误退出，自动写 {op.name} 停派",
                        evidence=(f"阈值 {QUOTA_STREAK_LIMIT} 次；最后一路 {task or '?'} rc={rc}，"
                                  f"日志 {Path(log).name if log else '?'} 命中「{marker}」"),
                        impact="派工器不再唤起新 tick，watchdog 也不复活（revive 见开关即让路）；已在跑的槽位跑完即止",
                        rollback=f"充值/换额度后删 ops/{op.name}，再 python ops/dispatcher.py --revive",
                        path=Path(root or ROOT) / "reports" / "decisions_log.md",
                    )
                except Exception:  # noqa: BLE001 —— 同理
                    pass
    else:
        q["streak"] = 0
        if marker is None and rc not in (None, 0):
            q["reset_at"] = now
    st["quota"] = q
    # 429：全局退避 + 这次 launch 不计预算（余额熔断的硬开关不在这里动）
    rate = rate_marker(rc, log)
    if rate:
        day = _now().date().isoformat()
        if int((st.get("launches") or {}).get(day, 0)) > 0:
            st["launches"][day] = int(st["launches"][day]) - 1
        if int((st.get("boost") or {}).get(day, 0)) > 0:
            st["boost"][day] = int(st["boost"][day]) - 1
        if multi_cli_mode():
            # 多后端：只把这一家交给路由壳冷却换手，派工器继续派下一路
            st["rate_backoff"] = {"streak": 0, "until": "", "handoff_at": now, "marker": rate}
            res.update({"rate": True, "handoff": True})
            print(f"{_now().strftime('%H:%M:%S')} rate_handoff｜{task or '?'} 命中「{rate}」，"
                  f"交路由壳换手（不做全局退避，本次不计预算）", flush=True)
            try:
                _sibling("journal").log(
                    "warn", f"429 换手（命中「{rate}」，本次不计预算，多后端模式）", task,
                    actor_id=f"dispatcher:{os.getpid()}",
                )
            except Exception:  # noqa: BLE001 —— 留痕失败不许拦住回收
                pass
        else:
            rb = dict(st.get("rate_backoff") or {})
            streak = int(rb.get("streak") or 0) + 1
            delay = min(RATE_MAX_BACKOFF, RATE_BASE_BACKOFF * (2 ** min(streak - 1, 5)))
            until = (_now() + timedelta(seconds=delay)).isoformat(timespec="seconds")
            rb.update({"streak": streak, "marker": rate, "until": until,
                       "at": now, "task": task, "rc": rc})
            st["rate_backoff"] = rb
            res.update({"rate": True, "rate_streak": streak, "rate_until": until})
            print(f"{_now().strftime('%H:%M:%S')} rate_backoff｜{task or '?'} 命中「{rate}」，"
                  f"全局退避 {delay}s 至 {until}（连击 {streak}，本次不计预算）", flush=True)
            try:
                _sibling("journal").log(
                    "warn",
                    f"reason=rate_limit_backoff｜429 退避 {delay}s"
                    f"（连击 {streak}，命中「{rate}」，本次不计预算）",
                    task,
                    actor_id=f"dispatcher:{os.getpid()}",
                )
            except Exception:  # noqa: BLE001 —— 留痕失败不许拦住回收
                pass
    elif rc == 0 and int((st.get("rate_backoff") or {}).get("streak") or 0) > 0:
        st["rate_backoff"] = {"streak": 0, "until": "", "cleared_at": now}
    save_state(st, sp)
    return res


_SIBLING_MODS: dict[str, object] = {}
_SIBLING_MTIME: dict[str, float] = {}


def _sibling(name: str):
    """按文件路径加载同目录模块。

    dispatcher 既可能被 `python ops/dispatcher.py` 直接跑，也可能被测试用
    spec_from_file_location 加载，`import handoff` 不是两种情形都成立。

    常驻派工器是启动时把代码读进内存的：改完 `ops/orchestrator.py` 不重启就还在跑旧逻辑
    —— 2026-12-07 01:00 的 q-131、01:04 的 q-141、01:21 的 q-148 三次双开都发生在
    「槽位去重」与「600s 租约」两个修复提交之后，就是这个原因。所以这里按 mtime
    热加载：只要文件变了，下一次取用就重新 exec 一遍，不用等人重启进程。
    """
    path = Path(__file__).resolve().parent / f"{name}.py"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    mod = _SIBLING_MODS.get(name)
    if mod is not None:
        if not mtime or not _SIBLING_MTIME.get(name) or mtime == _SIBLING_MTIME[name]:
            return mod
        _SIBLING_MODS.pop(name, None)
        print(f"{_now().strftime('%H:%M:%S')} reload｜{name}.py 已更新，热加载新逻辑", flush=True)
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"ops_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _SIBLING_MODS[name] = mod
    if mtime:
        _SIBLING_MTIME[name] = mtime
    return mod


def dedupe_launch(jobs: list[dict], taken: set[str] | None = None) -> tuple[list[dict], list[dict]]:
    """派工前的最后一道闸门：同一个 task id 本轮只许起一路。

    `orchestrator.plan()` 已经筛过槽位/在跑/租约，但那是内存里的纯函数：
    1) 常驻进程可能还跑着旧版（见 _sibling 的热加载说明）；
    2) plan 的输入是队列快照，派完一路到下一路 spawn 之间队列可能已经变了。
    所以这里再按 id 去一次重——重复的那条改成 hold，不起进程、不烧日预算。
    """
    keep: list[dict] = []
    held: list[dict] = []
    seen: set[str] = set()
    occupied = {str(t) for t in (taken or ()) if str(t).strip()}
    for job in jobs:
        tid = str(job.get("id") or "")
        if not tid:
            continue
        if tid in occupied or tid in seen:
            held.append({"id": tid, "reason": "同一 task id 本轮已有一路（槽位/同轮候选），不再起第二路"})
            continue
        seen.add(tid)
        keep.append(job)
    return keep, held


def read_items(store: Path) -> list[dict] | None:
    """重读队列快照；读不出返回 None（让调用方保守处理，而不是当成空队列）。"""
    try:
        data = json.loads(store.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    items = data.get("items") if isinstance(data, dict) else None
    return items if isinstance(items, list) else None


def scheduled_field(item: dict, now: datetime) -> str | None:
    """这条任务此刻是否被执行时点挡着；挡住就返回字段名（``not_before``/``defer_until``）。

    不另写一份比较逻辑：直接用 ``queue.not_yet``，免得两个入口各漂各的
    （q-208 给 pick/next 装闸、q-241 给 claim 装闸，这里再补 spawn 这一处）。
    """
    try:
        return _sibling("queue").not_yet(item, at=now.isoformat(timespec="seconds"))
    except Exception:  # noqa: BLE001 —— queue.py 读不出就退回本文件的保守比较
        stamp = now.isoformat(timespec="seconds")
        for field in ("not_before", "defer_until"):
            value = item.get(field)
            if not value:
                continue
            s = str(value).strip()
            if len(s) <= 10:
                s += "T00:00:00"
            if s > stamp:
                return field
        return None


def gate_fresh(
    jobs: list[dict],
    items: list[dict] | None,
    *,
    now: datetime,
    assigned: dict | None = None,
    min_interval: int = MIN_INTERVAL,
) -> tuple[list[dict], list[dict]]:
    """spawn 前的第三道闸：按「刚重读的队列」逐条判还能不能起。

    为什么 plan/dedupe 都挡不住：plan 吃的是循环开头那份快照，从「决定」到
    「spawn」之间隔着若干次写盘。2026-12-07 06:36:59 一次起 5 路、06:37:16 才被
    defer 到 07:55，06:38:22 仍被认领去抢 GPU——排期只防「机器发号」，
    防不住「号发出去之后世界变了」。

    三道检查，先到先挡：
    1) 队列里没这条 / 已不是 pending —— 手上候选过期了；
    2) not_before / defer_until 未到点 —— 看的是「开工这一刻」，不是「决定那一刻」；
    3) 同一 id 在 min_interval 内被派过 —— 崩退→再派 的循环靠这条止住。
    """
    if items is None:
        return [], [{"id": str(j.get("id") or ""), "reason": "起跑前重读队列失败，本轮不派"}
                   for j in jobs]
    by_id = {str(i.get("id") or ""): i for i in items}
    lease = assigned or {}
    keep: list[dict] = []
    held: list[dict] = []
    for job in jobs:
        tid = str(job.get("id") or "")
        if not tid:
            continue
        item = by_id.get(tid)
        if item is None:
            held.append({"id": tid, "reason": "起跑前重读队列：这条已经不在了"})
            continue
        status = str(item.get("status") or "")
        if status != "pending":
            held.append({"id": tid, "reason": f"起跑前重读队列：已不是 pending（{status or '?'}），不再派"})
            continue
        field = scheduled_field(item, now)
        if field:
            held.append({"id": tid, "reason": f"起跑前重读队列：{field}={item.get(field)} 未到点，不唤起"})
            continue
        stamp = str(lease.get(tid) or "").strip()
        if stamp:
            try:
                gap: float | None = (now - datetime.fromisoformat(stamp)).total_seconds()
            except ValueError:
                gap = None
            if gap is not None and gap < min_interval:
                held.append({"id": tid,
                             "reason": f"同 id 冷却中：还差 {int(min_interval - gap)} 秒，不再起第二路"})
                continue
        keep.append(job)
    return keep, held


CAPACITY_HOLD_SEC = 600   # claim 撞「并发已满」后的退避窗：10 分钟，与 MIN_INTERVAL 同口径
CAPACITY_HOLD_MAX = 40    # 状态文件别无限长，只留最近几十条
REFUSE_RE = re.compile(r"REFUSE:\s*并发已满\s*(\d+)\s*/\s*(\d+)")


def claim_capacity_refused(text: str) -> bool:
    """launch 日志里出现“REFUSE: 并发已满 N/M”= 这一路压根没认领成功。

    q-462 的根因：claim 被 queue.py 的容量闸拒掉（rc=7）的那一路，在队列里仍显示
    pending、槽位又会被 reconcile 当成“外壳存活不算在跑”摘掉，派工器转脸再派一路
    ——同一个任务被两路并行（q-445 实测 11:43:43 与 11:53:46 两路）。
    """
    return bool(REFUSE_RE.search(str(text or "")))


def read_log_tail(path, limit: int = 8000) -> str:
    """读 launch 日志尾部；读不出返回空串（判不出就按“没被拒”处理，不误锁任务）。"""
    if not path:
        return ""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return ""
    return data[-limit:].decode("utf-8", "replace")


def note_capacity_refusal(task: str, log_path, *, root: Path = ROOT,
                          now: datetime | None = None) -> dict:
    """一路收口时判它是不是被容量闸拒掉的：是就记 hold + journal warn，别再重派。"""
    tid = str(task or "")
    if not tid or not claim_capacity_refused(read_log_tail(log_path)):
        return {"refused": False}
    now = now or _now()
    until = (now + timedelta(seconds=CAPACITY_HOLD_SEC)).isoformat(timespec="seconds")
    try:
        st = load_state()
        holds = dict(st.get("capacity_hold") or {})
        holds[tid] = until
        if len(holds) > CAPACITY_HOLD_MAX:
            st["capacity_hold"] = dict(
                sorted(holds.items(), key=lambda kv: str(kv[1]))[-CAPACITY_HOLD_MAX:]
            )
        else:
            st["capacity_hold"] = holds
        save_state(st)
    except (OSError, ValueError) as exc:  # noqa: BLE001 —— 记账失败不许拦住回收
        print(f"{now.strftime('%H:%M:%S')} error｜容量退避写盘失败：{type(exc).__name__}: {exc}",
              flush=True)
    _journal_warn(f"容量闸｜{tid} claim 撞「并发已满」rc=7，进 hold 至 {until}，不再重派"
                  f"（日志 {Path(log_path).name if log_path else '-'}）")
    return {"refused": True, "until": until}


def hold_repushed(
    jobs: list[dict],
    *,
    slots: list[dict] | None = None,
    assigned: dict | None = None,
    holds: dict | None = None,
    now: datetime,
    window: int = CAPACITY_HOLD_SEC,
) -> tuple[list[dict], list[dict]]:
    """第四道闸（q-462）：同号还在「已派未认领」或刚派过/刚被容量闸退避，就别再起第二路。

    与 dedupe/gate_fresh 的分工：
    - dedupe 只比「同一批候选」；gate_fresh 只比「队列状态 + 租约」；
    - 本闸补的是两类漏网：槽位里 pending_claim 的同号（队列看是 pending，容易被当没人在干），
      以及 claim 撞 8/8 后固定退避窗内的同号。
    """
    by_hold = {str(k): str(v) for k, v in (holds or {}).items()}
    lease = {str(k): str(v) for k, v in (assigned or {}).items()}
    pending_slots = {
        str(s.get("task") or "") for s in (slots or [])
        if s.get("pending_claim") and str(s.get("task") or "")
    }
    stamp = now.isoformat(timespec="seconds")
    keep: list[dict] = []
    held: list[dict] = []
    for job in jobs:
        tid = str(job.get("id") or "")
        if not tid:
            continue
        if tid in pending_slots:
            held.append({"id": tid, "reason": "槽位里已有同号 pending_claim（已派未认领），不再起第二路"})
            continue
        until = by_hold.get(tid)
        if until and until > stamp:
            held.append({"id": tid, "reason": f"容量闸退避中：{tid} 曾撞并发已满，hold 到 {until}"})
            continue
        sent = lease.get(tid)
        if sent:
            try:
                gap = (now - datetime.fromisoformat(sent)).total_seconds()
            except ValueError:
                gap = None
            if gap is not None and gap < window:
                held.append({"id": tid,
                             "reason": f"{window} 秒内派过同一 id（{int(gap)} 秒前），不再重派"})
                continue
        keep.append(job)
    return keep, held


def log_holds(held: list[dict], task_tag: str = "起跑闸") -> None:
    """把被闸掉的候选打印 + 落 journal，不静默丢弃。"""
    for held_one in held:
        print(f"{_now().strftime('%H:%M:%S')} hold｜{task_tag} {held_one['id']} {held_one['reason']}",
              flush=True)
        try:
            _sibling("journal").log(
                "hold", held_one["reason"], held_one["id"],
                actor_id=f"dispatcher:{os.getpid()}", task_id=held_one["id"],
            )
        except Exception:  # noqa: BLE001 —— 留痕失败不许拦住派工
            pass


def _alnum_key(text: Any) -> str:
    """ claimed_by 写法不统一（tick:q-A / tick-qA / q-A），去掉非字母数字再比包含。"""
    return re.sub(r"[^0-9a-z]", "", str(text or "").lower())


def slot_task_mismatches(slots: list[dict], items: list[dict]) -> list[tuple[str, str | None]]:
    """槽位登记的任务号 vs 实际认领：返回 ``[(派出的任务号, 实际认领到的任务号|None)]``。

    派工器的槽位只记「我派了 q-A」，真正 claim 的是 tick 自己；提示词没钉死顺序时，
    多路会互相抢（2026-12-07 02:02~02:06 实测：q-175 被 tick:q-176 认领、q-177 被 tick:q-169
    认领、q-183 被 tick:q-168 认领）。这条纯函数只回答「谁没干自己那条」，写不写日志由调用方决定。

    自判口径：队列里同 id 的在跑条目，其 claimed_by 只要引用了本任务号（兼容冒号/连字符/
    无前缀等写法）就算自领，不再因前缀写法不同误报「实际认领 无」。
    """
    in_prog = [i for i in items if str(i.get("status") or "") == "in_progress"]
    out: list[tuple[str, str | None]] = []
    for slot in slots:
        task = str(slot.get("task") or "")
        if not task:
            continue
        self_item = next((i for i in in_prog if str(i.get("id")) == task), None)
        if self_item is not None and _alnum_key(task) in _alnum_key(self_item.get("claimed_by")):
            continue                     # 认领的就是自己那条，正常
        cross = next((str(i.get("id")) for i in in_prog
                      if str(i.get("id")) != task
                      and _alnum_key(task) in _alnum_key(i.get("claimed_by"))), None)
        out.append((task, cross))
    return out


# 错配告警节流：跨对账周期保留（槽位字典每轮重建，不能再挂槽位内标记）。
# 同一任务一小时内至多告一次；认领到的对象变了才重告。
_MISMATCH_STATE: dict[str, dict] = {}
MISMATCH_THROTTLE_SEC = 3600


def note_slot_mismatches(slots: list[dict], items: list[dict],
                         *, now: datetime | None = None) -> tuple[list[dict], list[str]]:
    """错配告警按 (task, 认领到的对象) 节流，不每轮重打。"""
    messages: list[str] = []
    actual = {task: got for task, got in slot_task_mismatches(slots, items)}
    ts = (now or _now()).timestamp()
    for slot in slots:
        task = str(slot.get("task") or "")
        if task not in actual:
            continue
        got = actual[task]
        prev = _MISMATCH_STATE.get(task)
        if prev and prev["got"] == got and ts - float(prev["at"]) < MISMATCH_THROTTLE_SEC:
            continue
        _MISMATCH_STATE[task] = {"got": got, "at": ts}
        holder = next((str(i.get("claimed_by")) for i in items
                       if str(i.get("id")) == task and str(i.get("status")) == "in_progress"), "")
        extra = f"（{task} 现由 {holder} 拿着）" if got is None and holder else ""
        messages.append(
            f"slot_task_mismatch｜派出 {task}，实际认领 {got or '无'}{extra}"
        )
    return slots, messages


def _default_alive(pid: int, slot: dict) -> bool:
    return _pid_tree_alive(int(pid), not_before=slot.get("ts_start"))


def reconcile_slots(
    slots: list[dict],
    items: list[dict],
    *,
    alive_check=None,
) -> tuple[list[dict], list[str]]:
    """以队列 in_progress 为唯一事实来源重建槽位账目。

    背景：历史上 slots 文件只记派出时的 pid/task，tick 认领延迟、进程崩退、
    多实例交错都会让账目少记（2026-12-07 实测 slots 5~6 条而队列 8 条 in_progress，
    旧代码靠 ``max(slots, live_ids)`` 兜）。这里把兜底换成真正的对账：

    - 队列每条 in_progress 都必有一条槽位：有实际子进程句柄（``_proc``）的写真实 pid，
      没有句柄的写 ``pid=null`` 且 ``source="queue"``；
    - 槽位记了 pid 但进程已不存活、队列仍 in_progress：标 ``stale=true`` 并留痕，
      **不**自行把任务改回 pending（收口交给 queue / 守护）；
    - 槽位里有、队列已不在 in_progress 的条目：摘除；仅当还带着存活句柄（刚派出、
      尚未 claim 的极短窗口）时保留为 ``pending_claim``，避免误丢句柄导致重复派工。

    返回 ``(new_slots, notes)``；``notes`` 是逐条对账留痕文案（调用方写 journal）。
    """
    alive_check = alive_check or _default_alive
    in_prog = [i for i in items if str(i.get("status") or "") == "in_progress"]
    item_by_id = {str(i.get("id") or ""): i for i in items}
    by_task: dict[str, dict] = {}
    for s in slots:
        tid = str(s.get("task") or "")
        if tid and tid not in by_task:
            by_task[tid] = s

    new_slots: list[dict] = []
    notes: list[str] = []
    in_tasks: set[str] = set()

    for item in in_prog:
        tid = str(item.get("id") or "")
        if not tid:
            continue
        in_tasks.add(tid)
        old = by_task.get(tid)
        if old is None:
            new_slots.append({
                "task": tid,
                "pid": None,
                "source": "queue",
                "claimed_by": item.get("claimed_by"),
                "ts_start": None,
                "log": None,
            })
            notes.append(f"reconcile｜队列在跑 {tid} 但槽位缺记，已补登（pid=null, source=queue）")
            continue
        kept = {k: v for k, v in old.items() if not k.startswith("_")}
        proc = old.get("_proc")
        if proc is not None:
            kept["pid"] = getattr(proc, "pid", kept.get("pid"))
            kept["source"] = "handle"
        else:
            pid = kept.get("pid")
            if pid and alive_check(int(pid), old):
                kept["source"] = "handle"
            else:
                if pid:
                    kept["stale"] = True
                    notes.append(
                        f"reconcile｜{tid} 槽位 pid {pid} 已不存活，但队列仍 in_progress"
                        "（stale；不自行改回 pending）")
                kept["pid"] = None
                kept["source"] = "queue"
        if proc is not None:
            kept["_proc"] = proc  # 句柄只留在内存；落盘时 save_slots 会剥掉下划线键
        new_slots.append(kept)

    for old in slots:
        tid = str(old.get("task") or "")
        if not tid or tid in in_tasks:
            continue
        proc = old.get("_proc")
        pid = proc.pid if proc is not None else old.get("pid")
        queued = item_by_id.get(tid)
        if queued is not None:
            # 队列已有非在跑结论（done/failed/…）：启动外壳 cmd.exe 可能仍挂着，
            # 但外壳存活不算在跑——队列是唯一事实来源，陈旧槽位一律摘除，不看 pid 死活。
            qstatus = str(queued.get("status") or "?")
            if qstatus == "pending":
                # 例外（2026-12-07 12:37 实测 13 路 vs 上限 8）：刚派出的 tick 要 10~30s
                # 才 claim 落盘，这期间队列仍是 pending。按「已 pending = 陈旧」摘槽，派工器
                # 下一轮就重派同一条，旧 tick 还在跑——并发被偷偷放大、同任务双跑。
                # 派出后 CLAIM_GRACE_SEC 内且进程还活着，一律按 pending_claim 保留。
                started = _ts_epoch(old.get("ts_start"))
                age = (_now().timestamp() - started) if started else None
                if age is not None and 0 <= age <= CLAIM_GRACE_SEC:
                    alive = proc is not None or (bool(pid) and alive_check(int(pid), old))
                    if alive:
                        retained = {k: v for k, v in old.items() if not k.startswith("_")}
                        retained["source"] = "handle" if proc is not None else "pid"
                        retained["pending_claim"] = True
                        if proc is not None:
                            retained["_proc"] = proc
                        new_slots.append(retained)
                        notes.append(
                            f"reconcile｜{tid} 队列仍 pending（派出 {int(age)}s，未到 claim 宽限 "
                            f"{CLAIM_GRACE_SEC}s），槽位暂留 pending_claim，不重派")
                        continue
            notes.append(
                f"reconcile｜{tid} 已 {qstatus}，移除陈旧槽位（pid {pid or 'null'} 为启动外壳，"
                "外壳存活不算在跑）")
            continue
        # 队列里还没有这条任务：刚派出、claim 未落盘的极短窗口，存活句柄暂留 pending_claim。
        pid_alive = bool(pid) and alive_check(int(pid), old)
        proc_alive = proc is not None and pid_alive
        if proc_alive or pid_alive:
            retained = {k: v for k, v in old.items() if not k.startswith("_")}
            retained["source"] = "handle" if proc is not None else "pid"
            retained["pending_claim"] = True
            if proc is not None:
                retained["_proc"] = proc
            new_slots.append(retained)
            notes.append(f"reconcile｜{tid} 进程仍存活但队列尚未 in_progress，暂留 pending_claim")
        else:
            notes.append(f"reconcile｜槽位 {tid} 已不在队列 in_progress，账目摘除（不改队列状态）")

    return new_slots, notes


def busy_count(items: list[dict], slots: list[dict], alive_check=None) -> int:
    """在跑条数：队列 ``in_progress`` 为事实源，加槽位中尚未 claim 的存活句柄（pending_claim）。

    不再用 ``len(slots)`` 兜：旧槽位残留会把空槽占满（2026-12-07 10:26 实测 7 条在跑
    被算成 8/8 已满，白闲 1 路）。

    pending_claim 残留必须探 pid 存活（2026-12-07 16:36 实测槽位账 9 vs 队列 in_progress 6）：
    重启后 ``_proc`` 句柄丢失，只凭布尔标记会把已死残留算成一路幻影，占着容量挡死真候选。
    """
    busy_ids = {
        str(i.get("id")) for i in items if str(i.get("status") or "") == "in_progress"
    }
    extra = sum(
        1 for s in slots
        if s.get("pending_claim") and str(s.get("task") or "") not in busy_ids
        and _slot_holds_claim(s, alive_check=alive_check)
    )
    return len(busy_ids) + extra


def _slot_holds_claim(slot: dict, alive_check=None) -> bool:
    """槽位是否占着 claim 容量：已派未 claim（pending_claim），或本轮刚起的活句柄。

    只认 ``pending_claim`` 不够（q-476）：reconcile 要等下一轮才给新槽位打这个标记，
    而同一轮里刚 spawn 的槽位此刻既不在队列 in_progress、也没标记——批量派活时
    容量闸对它们视而不见（2026-12-07 10:56 实测 9/8 超卖就是这么来的）。

    落盘残留（无 ``_proc``）重启后句柄已丢：``pending_claim`` 布尔不能证明进程活着，
    必须探 pid；探死的残留不占 claim 容量。探活抛异常按占着算，宁可少派不许超卖。
    """
    proc = slot.get("_proc")
    if proc is not None:
        try:
            return proc.poll() is None
        except Exception:  # noqa: BLE001 —— 判不出就按占着算，宁可少派不许超卖
            return True
    if not slot.get("pending_claim"):
        return False
    pid = slot.get("pid")
    if not pid:
        return True
    check = alive_check or _default_alive
    try:
        return check(int(pid), slot)
    except Exception:  # noqa: BLE001 —— 探活失败按占着算，避免把真在跑误判成空槽
        return True


def capacity_view(items: list[dict], slots: list[dict], max_parallel: int,
                   alive_check=None) -> dict:
    """按 ``queue.claim`` 容量闸的**同源口径**数在跑，返回空槽与口径差（q-476）。

    queue.py 的闸是 ``len([i for i in items if status == 'in_progress'])``——按**行**数，
    不按 task id 去重；而本文件旧口径（``busy_count``）按 id 去重、且只认 pending_claim 槽位。
    两侧不同源时会出现「派工器判有空槽 → 派出去 → tick 一 claim 就 8/8 REFUSE」：
    2026-12-07 12:43–12:49 的 q-475/q-476/q-477 连拒就是这么白烧的。

    所以这里取两侧**较紧**的那个数：
    - 队列侧：in_progress 行数（同 id 重复残条一行算一条，和 claim 一致）；
    - 槽位侧：队列里还不是 in_progress、但句柄仍活着的槽（已派未 claim，10~30s 后就会占闸）。
    """
    maxp = max(1, int(max_parallel))
    rows = [i for i in items if str(i.get("status") or "") == "in_progress"]
    row_ids = {str(i.get("id") or "") for i in rows} - {""}
    slot_only: list[str] = []
    for s in slots:
        tid = str(s.get("task") or "")
        if not tid or tid in row_ids or tid in slot_only:
            continue
        if _slot_holds_claim(s, alive_check=alive_check):
            slot_only.append(tid)
    dup_rows = len(rows) - len(row_ids)
    inflight = max(len(rows), len(row_ids) + len(slot_only))
    free = max(0, maxp - inflight)
    note = ""
    if dup_rows > 0 or slot_only:
        parts: list[str] = []
        if dup_rows > 0:
            parts.append(f"队列 in_progress {len(rows)} 行、{len(row_ids)} 个 id（{dup_rows} 行同 id 重复）")
        if slot_only:
            parts.append(f"槽位另有 {len(slot_only)} 路已派未 claim（{','.join(slot_only[:4])}）")
        note = "；".join(parts)
    return {
        "inflight": inflight,
        "queue_rows": len(rows),
        "queue_unique": len(row_ids),
        "slot_only": slot_only,
        "dup_rows": dup_rows,
        "free": free,
        "max_parallel": maxp,
        "note": note,
    }


def capacity_note(view: dict) -> str:
    """口径差文案：两侧计数不同源时打印差集并按较紧的那个判（空串=没差集）。"""
    note = str((view or {}).get("note") or "")
    if not note:
        return ""
    return (f"口径差｜{note}；按较紧的 "
            f"{view.get('inflight')}/{view.get('max_parallel')} 判")


def capacity_open(items: list[dict], slots: list[dict], max_parallel: int) -> bool:
    """容量是否还有空槽：按 claim 同源口径（in_progress 行数 ∪ 活槽位）判。"""
    return capacity_view(items, slots, max_parallel)["free"] > 0


def _item_files(item: dict[str, Any]) -> set[str]:
    return {str(f) for f in (item.get("files") or []) if str(f).strip()}


def conflict_pairs(candidates: list[dict], running: list[dict]) -> list[tuple[str, str, str]]:
    """只按队列条目的真实 files 算重叠对；不读 slots 文件、不看陈旧槽位。

    返回 ``[(候选 id, 在跑 id, 重叠文件)]``，供理由留痕，让「文件冲突」可证伪。
    """
    pairs: list[tuple[str, str, str]] = []
    running_files = [(str(i.get("id") or ""), _item_files(i)) for i in running]
    for cand in candidates:
        cid = str(cand.get("id") or "")
        cf = _item_files(cand)
        for rid, rf in running_files:
            for f in sorted(cf & rf):
                pairs.append((cid, rid, f))
    return pairs


def annotate_conflict_reason(pl: dict[str, Any], items: list[dict]) -> str:
    """把「捞到候选却没派发」的原因落到每条候选 + 具体闸 + 输入值，不再用黑洞文案。

    旧实现：算不出文件冲突对就返回「未派因独占/租约/其他闸」一句，把静默熄火包装成
    正常 idle（2026-12-07 16:07–16:10 全队卡 1/8，日志看着却像正常空闲）。现在：
    - hold 非空 → 逐条列 id 与拦截原因（原因自带重叠文件 / 上限数等输入值）；
    - 理由确为文件冲突时，再补算真实冲突对作为可证伪证据；
    - 无候选可干时才回落到 idle 类原由。
    """
    reason = str(pl.get("reason") or "")
    holds = pl.get("hold") or []
    # 冲突对证据：只在理由指向文件冲突时算，取队列 in_progress 真实 files。
    pairs: list[tuple[str, str, str]] = []
    if "冲突" in reason:
        running = [i for i in items if str(i.get("status") or "") == "in_progress"]
        held_ids = [str(h.get("id") or "") for h in holds]
        by_id = {str(i.get("id") or ""): i for i in items}
        cands = [by_id[c] for c in held_ids if c in by_id]
        pairs = conflict_pairs(cands, running)
    if holds:
        detail = "；".join(f"{h.get('id')}：{h.get('reason')}" for h in holds[:5])
        more = f"；等 {len(holds) - 5} 条" if len(holds) > 5 else ""
        suffix = ""
        if pairs:
            suffix = "｜冲突对：" + "；".join(f"{a}×{b}（{f}）" for a, b, f in pairs[:3])
        return f"{reason}｜候选未派：{detail}{more}{suffix}"
    return reason


def _strip_busy_count(reason: str) -> str:
    """剥掉统筹理由里内嵌的旧在跑计数（如「（8/8 在跑）」），避免同屏两个口径打架。"""
    reason = re.sub(r"（\s*\d+\s*/\s*\d+\s*在跑\s*）", "", reason or "")
    reason = re.sub(r"（\s*在跑\s*\d+\s*/\s*\d+\s*）", "", reason)
    return reason.strip()


def _clean_title(title: str) -> str:
    """清洗任务标题用于会话首行前缀：去换行、压空白、剔掉会破坏【】｜结构的符号，
    按 28 字符截断（中英文都按字符算），超出加 `…`。空标题返回空串。
    """
    if not title:
        return ""
    t = str(title).replace("\n", " ").replace("\r", " ")
    for ch in "｜【】":
        t = t.replace(ch, "-")
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > 28:
        t = t[:28] + "…"
    return t


#: 车道中文映射（固定词，不许自换）；队列 lane 字段由另一条线加，这里只读容错。
_LANE_LABEL = {
    "orchestrate": "统筹", "research": "研究", "ops": "运维",
    "data": "数据", "audit": "审计", "docs": "文档",
}


def _lane_label(lane: str) -> str:
    """车道值 → 首行前缀中文标签。缺失按 research 显示「研究」；未知值归「其他」并打 warn。"""
    lane = (lane or "").strip()
    if not lane:
        return "研究"
    if lane in _LANE_LABEL:
        return _LANE_LABEL[lane]
    _journal_warn(f"unknown_lane｜{lane}｜按其他处理")
    return "其他"


def _job_lane(job: dict) -> str:
    """派工前统一归一候选车道；队列还没写 lane 时也要按标题推断，避免统筹被标成研究。

    q-864 实测：任务刚 add、lane 还没落盘就被派工器捞到，提示词首行变成
    「【研究 q-864｜统筹车道...】」；实际队列随后是 orchestrate，窗口名却已经错了。
    """
    try:
        from ops import collab as _collab
        # 法定统筹任务必须显示「统筹」：即使队列快照里还是旧的 research（q-864
        # 就是 add 后 lane 未落盘/被旧快照带成 research），也不能把保留席标错。
        if _collab.is_coordinator_task(job):
            return "orchestrate"
        return _collab.infer_lane(job)
    except Exception:  # noqa: BLE001 —— 推断失败退回原字段，不拦派工
        return str((job or {}).get("lane") or "")


def _remote_leased(root: Path) -> set[str]:
    """已派给远端设备的任务号：本机派工器不许再起一路，否则跨设备双开。"""
    try:
        from ops import collab as _collab
        return _collab.active_remote_tasks(root)
    except Exception:  # noqa: BLE001 —— 租约读不出时退回旧行为
        return set()


def _prompt_for_job(job: dict, lane: str) -> str:
    """按车道选提示词：统筹走专用调度提示，复核只读，其余走通用执行提示。"""
    if job.get("review"):
        return REVIEW_PROMPT
    try:
        from ops import collab as _collab
        if lane == "orchestrate" or _collab.is_coordinator_task(job):
            return COORDINATOR_PROMPT
    except Exception:  # noqa: BLE001 —— 车道判断失败也不能把统筹当普通执行工
        if lane == "orchestrate":
            return COORDINATOR_PROMPT
    return TICK_PROMPT


def identity_prompt(task: str, title: str = "", lane: str = "") -> str:
    """派工器给每一路的开场白：身份 + **先认领自己那条**的硬指令。

    为什么顺序要钉死：派工器只负责「派」，认领仍是 tick 自己做。提示词只说身份、
    不说先 claim，多路就会各自 `next` 去抢同一条（2026-12-07 02:02~02:06 实测：
    q-175 被 tick:q-176 认领、q-177 被 tick:q-169、q-183 被 tick:q-168，
    而有些路 next=EMPTY 白烧一次日预算）。

    `title` 进首行前缀（`【车道 任务号｜标题】`）：CLI 从 stdin 喂提示词、没有标题参数，
    会话标题由提示词开头自动生成；旧版首行全是同一句「自动 tick」，8 个窗口同名分不清。
    首行之后的 claim-first 硬指令逐字不动。
    """
    label = _lane_label(lane)
    clean = _clean_title(title)
    head = f"【{label} {task}｜{clean}】" if clean else f"【{label} {task}】"
    return (
        f"{head}你是这一路的自动 tick（派工器 pid {os.getpid()} 唤起）。\n"
        f"派工器已经给你派好任务号，**先认领它再干别的**：\n"
        f"1. 第一件事跑 `python ops/queue.py claim --id {task} --by tick:{task}`；\n"
        f"2. claim 返回 0（认领成功）→ 这一轮就先做 {task}，不要再去 claim 队列里更早的别家任务；\n"
        f"3. claim 非 0（TAKEN_BY / NOT_CLAIMABLE / NOT_FOUND）→ **禁止自己偷偷 `next` 拿别家活**：\n"
        f"   要回落只能在同一条命令里显式带 `--fallback`：`python ops/queue.py claim --id {task} --by tick:{task} --fallback`，\n"
        f"   成功会打印 `FALLBACK_CLAIMED: <id>` 并留 fallback 痕；确需单独选活时才跑 `next --by tick:{task}`，\n"
        f"   且只能做 next 当场给你的那一条；回落前后都要在 decisions_log 写一句为什么回落；\n"
        f"4. claim 与 next 都拿不到活 → 直接结束本次 tick（写一行说明空转），"
        f"不许为了「看起来在忙」去改没必要的代码。\n"
        f"（2026-12-07 实测：三路同起时 q-175 被 q-176 路抢走、q-176 又被 q-169 抢走，"
        f"本路 next=EMPTY 白烧一次日预算——就是没先认领自己那条。）\n"
        f"留痕必须自报，否则事后查不出是谁干的：\n"
        f"- 所有 `python ops/queue.py done|fail|progress` 都要加 `--by {task}`；\n"
        f"- 每条 `python ops/journal.py log` 都要加 `--actor tick:{task}`；\n"
        f"- `python ops/gitlock.py acquire|release` 也加 `--by {task}`。\n"
    )


def _ensure_worklog_at_spawn(root: Path, task: str, title: str = "") -> None:
    """派工前补齐最小接手胶囊：新任务从队列自动开账，旧任务补 goal/accept/next。

    为什么放在 spawn 而不是等 tick 自己开：tick 可能一上来就被限流踢掉，下一路
    换平台接手时连「这条任务要什么」都读不到（q-387 实测 6 条失败退出、0 条目标）。
    这里只写队列里已有的 title/accept/files，不伪造上一棒做过什么。
    """
    if not task:
        return
    try:
        W = _sibling("worklog")
        packet = W.resume_packet(task)
        if packet.get("goal") and packet.get("accept") and packet.get("next_actions"):
            return
        item: dict[str, Any] = {}
        try:
            data = json.loads((root / "ops" / "queue.json").read_text(encoding="utf-8"))
            for row in data.get("items") or []:
                if str((row or {}).get("id") or "") == task:
                    item = row if isinstance(row, dict) else {}
                    break
        except (OSError, ValueError):
            return
        if not item:
            return
        clean = _clean_title(title or str(item.get("title") or ""))
        accept = item.get("accept")
        if isinstance(accept, str):
            accept = [accept]
        if not packet.get("goal") or not packet.get("accept"):
            W.open_task(task, title=clean, goal=clean,
                        accept=[str(x) for x in (accept or []) if str(x).strip()])
        if not packet.get("next_actions"):
            W.append(task, platform="dispatcher",
                     did="派工自动开账（此前没有可读的接手记录）",
                     next_step="先读胶囊里的验收口径与相关文件，产出第一个可验证产物并 checkpoint",
                     files=[])
    except Exception:  # noqa: BLE001 —— 补账失败绝不许拦住派工
        return


def spawn_tick(root: Path, cli: str, prompt: str, mode: str, hint: str = "",
               task: str = "", title: str = "", lane: str = "") -> tuple[subprocess.Popen, Path]:
    """异步唤起一次 tick，立刻返回进程句柄（多槽并行用）。

    日志名带微秒：同一秒派两路时，秒级时间戳会互相覆盖。
    `task` 用于留痕署名，两条腿一起走：
    1) 注入 ASTOCK_ACTOR/ASTOCK_TASK 给子进程环境（能继承到就自动生效）；
    2) 在提示词最前面写明身份，并要求关键命令自报 `--by <task>`——Windows 上
       CLI → PowerShell 的环境继承并不可靠（实测被清洗），自报是兜底的那条腿。
    """
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log = LOGDIR / f"dispatcher_launch_{_now().strftime('%Y%m%d_%H%M%S_%f')}.log"
    if task:
        _ensure_worklog_at_spawn(root, task, title=title)
        prompt = identity_prompt(task, title=title, lane=lane) + "\n" + prompt
    cmd = build_launch_cmd(cli, root, prompt, mode)
    env = dict(os.environ, ASTOCK_DISPATCHED="1")
    if task:
        env["ASTOCK_ACTOR"] = f"tick:{task}"
        env["ASTOCK_TASK"] = task
    started = _now().isoformat(timespec="seconds")
    with log.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("$ " + " ".join(cmd) + "\n\n")
        fh.flush()
        # 隐藏窗口启动：CREATE_NO_WINDOW + STARTUPINFO 双保险（见 ops/proc.py）。
        # 这里 stdin=PIPE 要回写提示词，不开 DETACHED_PROCESS，避免切断管道句柄。
        proc = _PROC.Popen(
            cmd,
            cwd=str(root),
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE,
            env=env,
        )
        # `-p -`：提示词从 stdin 喂，写完立刻 EOF（CLI 当批量任务跑，不弹「请允许写入」）。
        # 子进程秒退时管道可能已断，写失败不算派工失败。
        try:
            proc.stdin.write(prompt.encode("utf-8"))
            proc.stdin.close()
        except (BrokenPipeError, ValueError):
            pass
    # 起与停都在这里成对记账：不依赖调用方记得写 start
    _sibling("handoff").record(
        {
            "event": "start",
            "pid": proc.pid,
            "ts_start": started,
            "log": str(log),
            "trigger": "dispatcher",
            "hint": hint,
        }
    )
    return proc, log


def _boot_log(msg: str) -> None:
    """关键启动行额外落确定文件，防止哑巴进程。

    无论被 guard / 手工 / 计划任务以何种方式拉起，stdout 都可能没人接（手工
    Start-Process 不重定向时整个进程一条日志都没有，2026-12-07 曾因此误判卡死
    8 分钟）。启动与兜底行除了 print 到 stdout，再追加到
    ``data/logs/dispatcher_stdout.log``，事后永远有落点可查。
    """
    try:
        LOGDIR.mkdir(parents=True, exist_ok=True)
        with (LOGDIR / "dispatcher_stdout.log").open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(f"[{_now().isoformat(timespec='seconds')}] {msg}\n")
    except OSError:
        pass


def _abandon_residual(residual: list[dict]) -> list[dict]:
    """drain 超时残留槽位 → 审计条目：标 ``abandoned``，保留 task/pid/log/起时备查。

    残留不进在跑账；队列租约交 queue/守护回收。纯函数，便于单测钉住「不留 pid=None
    空壳让下一任误判」这条语义（2026-12-07 q-600 换血残留事故）。
    """
    return [
        {"task": t.get("task"), "pid": t.get("pid"), "log": t.get("log"),
         "ts_start": t.get("ts_start"), "abandoned": True}
        for t in residual
    ]


def _filter_abandoned(slots: list[dict]) -> list[dict]:
    """启动接管时摘除历史 drain 超时遗留的 abandoned 空壳槽位。"""
    return [s for s in slots if not s.get("abandoned")]


def load_slots(path: Path | None = None) -> list[dict]:
    p = slots_path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [s for s in data if isinstance(s, dict)] if isinstance(data, list) else []


def _lock_owner_pid(path: Path | None = None) -> int:
    """读派工器锁里的 pid（读不出返回 0）。快照归属校验用。"""
    return read_pid(path or LOCK)


def save_slots(slots: list[dict], path: Path | None = None, *, require_lock: bool = True) -> bool:
    """写槽位账目；**只有持锁的那个派工器实例**能写，其余一律拒写并留痕。

    2026-12-07（q-392）：现场实测两个实例同时在跑（7:33 的 pythonw 与 9:15 的
    python，各占一棵进程树），旧实例内存里 slots 早空了，每 2 秒把账目写成 `[]`，
    新实例再写回 3 条——文件在 407/4 字节之间每 5 秒翻转。派工器因此一会儿以为
    0 路（超并发）一会儿虚占（不补位）。锁是唯一裁判：锁里不是自己就别写。
    """
    p = slots_path(path)
    explicit = path is not None or bool(os.environ.get(SLOTS_ENV, "").strip())
    try:
        # 显式路径 / 环境变量注入（测试、演练）用同目录锁；默认走生产锁。
        lock = (p.parent / LOCK.name) if explicit else LOCK
        owner = _lock_owner_pid(lock)
        if require_lock and owner and owner != os.getpid():
            _warn_snapshot_refused(owner, p)
            return False
    except Exception:  # noqa: BLE001 —— 归属校验失败时按旧行为写，不许静默丢账
        pass
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    clean = [{k: v for k, v in s.items() if not k.startswith("_")} for s in slots]
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return True


_SAVE_REFUSED_AT = [0.0]


def _warn_snapshot_refused(owner: int, path: Path) -> None:
    """拒写留痕限流：每 60 秒最多一条 journal，避免僵尸实例把日志刷爆。"""
    now = time.time()
    if now - _SAVE_REFUSED_AT[0] < 60:
        return
    _SAVE_REFUSED_AT[0] = now
    try:
        _sibling("journal").log(
            "warn",
            f"槽位账目拒写：本进程 pid {os.getpid()} 不是持锁实例（锁属 pid {owner}），"
            f"{path.name} 保持不动——防僵尸派工器把在跑槽位清成 []",
            "",
            actor_id=f"dispatcher:{os.getpid()}",
        )
    except Exception:  # noqa: BLE001
        pass
    print(f"{_now().strftime('%H:%M:%S')} warn｜非持锁实例拒写槽位账目（锁属 pid {owner}）",
          flush=True)


REAP_LOG_THROTTLE_SEC = 60
_REAP_LOG_STATE: dict[str, dict] = {}


def _log_reap(slot: dict, rc, confirm_dead: float) -> None:
    """槽位回收留痕，同一任务 ``REAP_LOG_THROTTLE_SEC`` 内重复回收只记一条。

    reap↔reconcile 一旦打架，逐次记 reap 能把 journal 刷到 2.4MB/h（q-470 实测 1.5 小时
    2434 条 reap）。留痕要留「回收了什么」，不需要留「同一件事第 1200 次」——被压掉的
    次数在下次落笔时合并成「期间又回收 N 次」。
    """
    task = str(slot.get("task") or "")
    now = time.time()
    st = _REAP_LOG_STATE.setdefault(task, {"at": 0.0, "repeat": 0})
    if now - float(st["at"]) < REAP_LOG_THROTTLE_SEC:
        st["repeat"] = int(st["repeat"]) + 1
        return
    merged = f"（期间又回收 {st['repeat']} 次，已合并）" if st.get("repeat") else ""
    st["at"] = now
    st["repeat"] = 0
    _sibling("journal").log(
        "reap",
        f"槽位回收 task={task or '?'} pid={slot.get('pid')} rc={rc}"
        f"（cmd 包装与后代均无存活，二次确认 {confirm_dead:g}s）{merged}",
        task,
        actor_id=f"dispatcher:{os.getpid()}",
        task_id=task,
    )


def _slot_has_host(slot: dict) -> bool:
    """槽位有没有可探宿主：子进程句柄，或一个能用的 pid。

    ``reconcile_slots`` 按队列 in_progress 补登的账目行没有宿主（``pid=null, source=queue``）。
    这种行**判不了死活**：旧实现把它交给 ``_pid_tree_alive(0)`` → False，于是
    reap 回收 → reconcile 补登 → 再 reap，2026-12-07 实测 8 条 null 槽位 5 秒一轮
    刷 journal（2.4MB/h，q-470），顺带给每一路记假 finish、把槽位里的真 pid 抹掉——
    队列认领时 ``resolve_holder_pid`` 拿不到宿主，租约变成 holder_pid=0、按 120 分钟硬线
    占着并发闸，新认领 rc=7。这类行的生死归队列管：队列一旦不在 in_progress，
    ``reconcile_slots`` 就会摘除它。
    """
    if slot.get("_proc") is not None:
        return True
    try:
        return int(slot.get("pid") or 0) > 0
    except (TypeError, ValueError):
        return False


def reap_slots(
    slots: list[dict], *, root: Path = ROOT, on_finish=None, confirm_dead: float = 2.0
) -> list[dict]:
    """回收已结束的槽位，给每一路写一条 finish 交接记录；返回还活着的。

    2026-12-07（q-392）：槽位里记的 pid 是 `cmd.exe /c doubao.cmd` 的**包装进程**，
    真正干活的是它拉起的 node。旧实现只问 `_pid_alive(pid)`（甚至直接 `_proc.poll()`），
    包装退出、后代还在时就会把活槽位判死：写一条假 finish、slots 被清空，派工器以为
    0 路，转头再派一遍同样的活，同一条任务被两路并行（预算白烧、文件互踩）。
    现在按**进程树**判活（cmd 或其后代任一存活即算活，见 `_pid_tree_alive`），
    并且判死要等 `confirm_dead` 秒二次确认后才回收，回收时在 journal 记一行 reap。

    `on_finish(slot, rc)` 是收口回调（额度熔断用）：只在一路真正结束时调一次，
    异常当场吞掉并打印——收口记账失败不许拦住槽位回收。
    """
    handoff = _sibling("handoff")
    alive: list[dict] = []
    suspects: list[tuple[dict, int | None, object]] = []

    def _still_alive(slot: dict) -> bool:
        # 包装进程没了不算死：沿父子链看还有没有后代在跑（cmd → node）
        return _pid_tree_alive(int(slot.get("pid") or 0), not_before=slot.get("ts_start"))

    for slot in slots:
        if not _slot_has_host(slot):
            # 无宿主可探：判不了死活，不回收、不记 finish（生死交给队列/对账，见 _slot_has_host）
            alive.append(slot)
            continue
        proc = slot.get("_proc")
        rc = None
        if proc is not None:
            rc = proc.poll()
            if rc is None:
                alive.append(slot)
                continue
        if _still_alive(slot):
            alive.append(slot)  # 包装退出但后代还在：任务没完，别收
            continue
        suspects.append((slot, rc, proc))

    # 二次确认：一次快照可能刚好撞上退出/句柄回收的瞬间；多路同死也只等一次，不逐个 sleep。
    if suspects and confirm_dead > 0:
        time.sleep(confirm_dead)
        leftovers: list[tuple[dict, int | None, object]] = []
        for slot, rc, proc in suspects:
            if _still_alive(slot):
                alive.append(slot)
            else:
                leftovers.append((slot, rc, proc))
        suspects = leftovers

    for slot, rc, proc in suspects:
        if proc is None:
            rc = slot.get("rc")
        end = _now().isoformat(timespec="seconds")
        start = str(slot.get("ts_start") or end)
        try:
            handoff.record(
                {
                    "event": "finish",
                    "pid": slot.get("pid"),
                    "ts_start": start,
                    "ts_end": end,
                    "rc": rc,
                    "log": slot.get("log"),
                    "trigger": "dispatcher",
                    "commits": handoff.git_commits(start, end, root),
                }
            )
        except Exception:  # noqa: BLE001 — 记账失败不能把常驻进程拖死
            pass
        # 回收留痕：判死 → 二次确认 → 回收这条链必须可查，否则「槽位被谁清掉的」又是黑箱。
        # 同一任务 60 秒内重复回收已合并成一条（见 _log_reap），避免账目打架时刷爆 journal。
        try:
            _log_reap(slot, rc, confirm_dead)
        except Exception:  # noqa: BLE001 — 留痕失败不许拦住槽位回收
            pass
        # reap 判死顺手收写锁（q-580）：tick 被终止时没有命令能 release，acquire 侧又按
        # pid_missing 只告警不抢，旧路径要等满 STALE 600s 才由下一路强收。这里证据最硬
        # （进程树 + 二次确认），就地收掉；判定在 gitlock.reclaim_dead_holder（只认本路）。
        try:
            reclaim_dead_lock(slot)
        except Exception:  # noqa: BLE001 — 收锁是附加动作，失败不许拦住槽位回收
            pass
        if on_finish is not None:
            try:
                on_finish(slot, rc)
            except Exception as exc:  # noqa: BLE001
                print(f"{_now().strftime('%H:%M:%S')} error｜收口回调失败：{type(exc).__name__}: {exc}",
                      flush=True)
    return alive


DEAD_LOCK_TRIGGER = "reap"


def reclaim_dead_lock(slot: dict, *, gmod=None) -> dict | None:
    """reap 已确认这一路死透后，把它还握着的 git 写锁当场收掉（q-580）。

    为什么放在 reap 这里（reports/dead_tick_lock_2026.md）：写锁是跨命令持有的——acquire
    子进程写完记录就退出，真正持锁的是同一路 tick 的常驻进程；tick 被 Ctrl+C / 控制台
    终止时，没有任何命令有机会执行 release。acquire 侧遇到 pid_missing 按设计只告警不抢
    （q-503：没有死亡证据时凭探测猜，猜错就是抢活锁），于是最坏路径固定成「等满
    STALE=600s 由下一路强收」。12-07 q-515 pid 28144 那条就占满 600s，7 路为此让位/超时
    合计 1689 路·秒。reap 手上的证据（进程树 + 二次确认）比探测硬得多，所以在收槽位的
    同一处顺手收锁。

    判定全在 `gitlock.reclaim_dead_holder`：只认「这一路」（owner 同任务号或 holder pid
    同槽位 pid）、持有者必须**确实探死**（活 pid / 探测未知一律不动）。本函数只做搬运，
    失败静默——收锁是附加动作，不许拦住槽位回收（也不许让没装 gitlock 的测试炸掉）。

    `gmod` 是测试注入口（传已加载的 gitlock 模块），不传走 `_sibling("gitlock")` 热加载。
    """
    task = str(slot.get("task") or "")
    if not task:
        return None
    try:
        pid = int(slot.get("pid") or 0)
    except (TypeError, ValueError):
        pid = 0
    try:
        g = gmod or _sibling("gitlock")
        stale = getattr(g, "STALE", 600)
        res = g.reclaim_dead_holder(pid, task=task, trigger=DEAD_LOCK_TRIGGER, by="dispatcher")
    except Exception:  # noqa: BLE001 —— 收锁失败只记账不影响回收（gitlock 侧自己会打印失败）
        return {"action": "unavailable", "task": task}
    if res.get("action") == "reclaimed":
        print(f"{_now().strftime('%H:%M:%S')} reap→lock｜{task} 的写锁已当场回收"
              f"（holder pid {res.get('holder_pid')} 已退出，免等 {stale}s 强制回收线）",
              flush=True)
    return res


DEAD_LEASE_REASON = "reap 二次确认进程树已死，死租约还回队列（q-470）"


def release_dead_leases(dead_slots: list[dict], *, qmod=None) -> list[str]:
    """把「持有进程已死」的槽位对应的队列租约还回 pending，返回真正还回的 task 列表。

    传进来的两类槽位都算候选：
    - reap 刚回收掉的（``pid`` 有值、进程树＋二次确认判死）——最强的死亡证据；
    - ``reconcile_slots`` 标了 ``stale`` 或补登成 ``pid=null, source=queue`` 的——槽位这行
      判不了死活，真证据在队列的 ``holder_pid``（见 ``queue.release_dead_lease``）。

    q-470 的第三段：reap 判死之后，队列里那条 ``in_progress`` 还挂着——holder_pid 为空
    的（认领时探不到宿主）只能等 120 分钟硬线，期间并发闸被死租约占满、新认领全 rc=7。
    「进程已经没了」这个事实在 reap 这里最清楚（进程树 + 二次确认），所以由它触发还锁，
    而不是让每一条路各自等时间线。

    只管「这一路自己的租约」：判定在 ``queue.release_dead_lease`` 里（holder_pid 与槽位
    pid 相同，或该条 holder 已探死，或压根没有可探宿主且 claimed_by 就是本任务号）。
    抢单时 holder 记的是抢单方，被回收的受害路不替别人放锁。
    """
    rows = [s for s in dead_slots if str(s.get("task") or "")]
    if not rows:
        return []
    q = qmod or _sibling("queue")
    released: list[str] = []
    for slot in rows:
        task = str(slot.get("task") or "")
        try:
            pid = int(slot.get("pid") or 0)
        except (TypeError, ValueError):
            pid = 0
        # 无宿主槽位（reconcile 补登的 pid=null）不是「进程死了」，是「这一行判不了死活」：
        # 真正的证据在队列那侧的 holder_pid（有值就探活，没有就只能认 claimed_by），
        # 所以 expect_pid 传 0，让 queue.release_dead_lease 按它的三条证据判。
        try:
            if q.release_lease(task, expect_pid=pid, reason=DEAD_LEASE_REASON):
                released.append(task)
        except Exception as exc:  # noqa: BLE001 —— 还锁失败只告警，不拦住派工
            print(f"{_now().strftime('%H:%M:%S')} warn｜死租约还回失败 {task}："
                  f"{type(exc).__name__}: {exc}", flush=True)
    if released:
        msg = f"reap→release｜{', '.join(released)} 的持有进程已死，租约还回队列（把容量还出来）"
        print(f"{_now().strftime('%H:%M:%S')} {msg}", flush=True)
        try:
            _sibling("journal").log("release", msg, "",
                                    actor_id=f"dispatcher:{os.getpid()}")
        except Exception:  # noqa: BLE001 —— 留痕失败不许拦住派工
            pass
    return released


_FAMINE_WARN_AT: dict[str, float] = {"v": 0.0}


def maybe_alarm_famine(snapshot: dict, root: Path, *, now: datetime | None = None) -> bool:
    """FAMINE（claimable==0 且 refillable==0）且有空槽时喊一次；每小时至多一次。

    先尝试 ``plan.py famine --warn``（A 线 CLI）；子命令不存在 / 失败时只 journal warn，
    文案注明「依赖 A 线未就绪」，本路不替 plan 实现告警。节流时间戳落 state 文件，
    进程重启后一小时内也不重复喊。
    """
    now = now or _now()
    st = load_state()
    last = float((st.get("famine") or {}).get("last_warn_at") or 0)
    if last and time.time() - last < FAMINE_RECHECK_INTERVAL:
        return False
    if _FAMINE_WARN_AT["v"] and time.time() - _FAMINE_WARN_AT["v"] < FAMINE_RECHECK_INTERVAL:
        return False

    reasons = snapshot.get("reasons") or []
    msg = (f"FAMINE｜可干 0 且可补 0（claimable=0, refillable=0），有空槽待活"
           f"｜原因：{'; '.join(str(r) for r in reasons) or '无'}")
    print(f"{now.strftime('%H:%M:%S')} warn｜{msg}", flush=True)
    try:
        _sibling("journal").log("warn", msg, "", actor_id=f"dispatcher:{os.getpid()}")
    except Exception:  # noqa: BLE001
        pass

    cli_note = ""
    try:
        proc = _PROC.run(
            [sys.executable, str(root / "ops" / "plan.py"), "famine", "--warn"],
            cwd=str(root), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60, stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            cli_note = (f"plan.py famine --warn rc={proc.returncode}："
                        f"{(proc.stderr or proc.stdout or '').strip()[:120]}")
    except (OSError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        cli_note = f"plan.py famine --warn 不可用（{type(exc).__name__}: {exc}）"
    if cli_note:
        note = f"依赖 A 线未就绪：{cli_note}；本路仅 journal 记录 FAMINE"
        print(f"{now.strftime('%H:%M:%S')} warn｜{note}", flush=True)
        try:
            _sibling("journal").log("warn", note, "", actor_id=f"dispatcher:{os.getpid()}")
        except Exception:  # noqa: BLE001
            pass

    st = load_state()
    st.setdefault("famine", {})["last_warn_at"] = time.time()
    save_state(st)
    _FAMINE_WARN_AT["v"] = time.time()
    return True


def _journal_warn(msg: str) -> None:
    print(f"{_now().strftime('%H:%M:%S')} warn｜{msg}", flush=True)
    try:
        _sibling("journal").log("warn", msg, "", actor_id=f"dispatcher:{os.getpid()}")
    except Exception:  # noqa: BLE001 —— 留痕失败不许拦住主流程
        pass


def stop_file_active(path: Path = STOP) -> tuple[bool, str]:
    """停止信号是否新鲜有效。

    空壳 / 无时间戳 / 超过 ``STOP_MAX_AGE``(15min) / 记录 pid 已不存活 → 视为残留，
    清除并留 journal；避免历史 stop 文件让新实例一启动就 drain 自杀。
    返回 ``(active, reason)``。
    """
    if not path.exists():
        return False, "无停止信号"
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return False, f"停止信号读不出：{type(exc).__name__}"
    if not raw:
        _retire_or_clear(path, "stop 空壳文件视为无效，已清除")
        return False, "空壳已清除"
    try:
        meta = json.loads(raw)
        at = datetime.fromisoformat(str(meta.get("at")))
        pid = meta.get("pid")
    except (ValueError, TypeError, AttributeError):
        _retire_or_clear(path, "stop 文件无有效时间戳，视为陈旧并清除")
        return False, "陈旧已清除"
    age = (_now() - at).total_seconds()
    if age > STOP_MAX_AGE:
        _retire_or_clear(path, f"stop 文件陈旧 {age:.0f}s（超 {STOP_MAX_AGE}s），已清除")
        return False, "陈旧已清除"
    if pid and not _pid_alive(int(pid)):
        _retire_or_clear(path, f"stop 记录 pid {pid} 已不存活，已清除")
        return False, "失效已清除"
    return True, "新鲜 stop 信号"


def _retire_or_clear(path: Path, reason: str) -> None:
    _journal_warn(reason)
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def retire_stop_file(path: Path = STOP) -> None:
    """drain 收口后不留空壳：改名为 ``.dispatcher.stopped.<时间戳>`` 留痕。"""
    if not path.exists():
        return
    target = path.parent / f".dispatcher.stopped.{_now().strftime('%Y%m%d_%H%M%S')}"
    try:
        path.rename(target)
    except OSError:
        try:
            path.unlink()
        except OSError:
            pass


def drain_wait(
    slots: list[dict],
    *,
    timeout: float,
    root: Path,
    on_finish=None,
    poll: float = FAST_TICK,
) -> tuple[list[dict], list[dict], bool]:
    """优雅停机：不再 claim，等子进程自行收敛；超时不 kill，残留交 B2 守护后续。

    返回 ``(alive_slots, residual, timed_out)``；``residual`` 是超时未收敛的
    ``{task, pid, log}`` 清单。
    """
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        slots = reap_slots(slots, root=root, on_finish=on_finish, confirm_dead=2.0)
        if not slots:
            return slots, [], False
        if time.monotonic() >= deadline:
            residual = [
                {"task": s.get("task"), "pid": s.get("pid"), "log": s.get("log"),
                 "ts_start": s.get("ts_start")}
                for s in slots
            ]
            return slots, residual, True
        time.sleep(poll)


def cmd_reconcile_slots(
    root: Path, *, dry_run: bool = False, slots_path: Path | None = None
) -> int:
    """``--reconcile-slots``：以队列 in_progress 为事实来源重建槽位账目并落盘。

    dry-run 只复算打印、不写盘；队列读不出返回 2。
    """
    store = root / "ops" / "queue.json"
    sp = slots_path or SLOTS
    items = read_items(store)
    if items is None:
        print("hold｜队列读不出：queue.json，无法对账", flush=True)
        return 2
    old_slots = load_slots(sp)
    new_slots, notes = reconcile_slots(old_slots, items)
    in_prog = [i for i in items if str(i.get("status") or "") == "in_progress"]
    for note in notes:
        print(f"{_now().strftime('%H:%M:%S')} {note}", flush=True)
    print(f"对账：槽位 {len(old_slots)} 条 → {len(new_slots)} 条｜"
          f"队列 in_progress {len(in_prog)} 条", flush=True)
    if not dry_run:
        save_slots(new_slots, sp)
        try:
            _sibling("journal").log(
                "reconcile",
                f"槽位对账：{len(old_slots)} → {len(new_slots)}（in_progress {len(in_prog)}）",
                "", actor_id=f"dispatcher:{os.getpid()}")
        except Exception:  # noqa: BLE001
            pass
    return 0


def log_crash(where: str, exc: BaseException, *, tb: str = "") -> str:
    """把常驻循环的崩溃写进 data/logs/dispatcher_crash.log，并按签名限流进 journal。

    stdout 那个窗口一滚就看不见了；要能事后回答「为什么挂、挂了几次、是不是同一个错」。
    同一签名 1 小时内只写一行 journal，避免每 2 秒刷屏把台账淹掉。
    """
    sig = f"{where}:{type(exc).__name__}:{exc}"[:300]
    try:
        LOGDIR.mkdir(parents=True, exist_ok=True)
        with CRASH.open("a", encoding="utf-8") as fh:
            fh.write(f"[{_now().isoformat(timespec='seconds')}] {sig}\n")
            if tb:
                fh.write(tb if tb.endswith("\n") else tb + "\n")
    except OSError:
        pass
    last = _CRASH_SEEN.get(sig)
    if last is None or time.time() - last > 3600:
        _CRASH_SEEN[sig] = time.time()
        try:
            _sibling("journal").log("error", sig, "", actor_id=f"dispatcher:{os.getpid()}")
        except Exception:  # noqa: BLE001 —— 留痕失败不许拦住重启
            pass
    return sig


def _run_forever(args: argparse.Namespace) -> int:
    """在 multi_loop 外面再套一层「崩了原地起来」的保护。

    multi_loop 内部只兜住单轮异常；循环最前面的 reap_slots / _sibling 懒加载一旦抛错，
    进程还是会退出——watchdog 每 5 分钟用同一个坏文件重起，5 次失败后整天熄火。
    这里改成：进程永不退出，崩溃按 5→300 秒退避原地重启，并写 crash log。
    真正没救的（ops 下模块语法错、缺依赖）由 ops/dispatcher_guard.py 体检、修依赖并报告。
    """
    backoff = 5
    while True:
        try:
            return multi_loop(args)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 —— 常驻进程不许因为任何异常退出
            import traceback as _tb

            sig = log_crash("multi_loop", exc, tb=_tb.format_exc())
            print(f"{_now().strftime('%H:%M:%S')} crash｜{sig}｜{backoff}s 后原地重启（进程不退）",
                  flush=True)
            time.sleep(backoff)
            backoff = min(300, backoff * 2)


def multi_loop(args: argparse.Namespace) -> int:
    """多槽轮询：最多 max_parallel 路同时跑，槽位释放后按统筹计划补位。"""
    root = Path(args.root).resolve()
    orchestrator = _sibling("orchestrator")
    slots = load_slots()
    # 防御历史脏账：drain 超时遗留的 abandoned 空壳不进在跑账（q-600 换血残留事故）。
    abandoned = [s for s in slots if s.get("abandoned")]
    slots = _filter_abandoned(slots)
    if abandoned:
        print(f"{_now().strftime('%H:%M:%S')} reconcile｜启动摘除 {len(abandoned)} 条 "
              f"drain 超时 abandoned 槽位：{[str(s.get('task')) for s in abandoned]}", flush=True)
    if slots:
        print(f"接管上次遗留的 {len(slots)} 个槽位（按 pid 探活）", flush=True)
    with guard() as g:
        daily = (
            f"每日 ≤{args.max_per_day} 次" if args.max_per_day and args.max_per_day > 0
            else f"每日自适应 {BASE_PER_DAY}→{CEILING_PER_DAY} 次（按可干条数伸缩）"
        )
        boot_msg = (
            f"INFO｜pid={os.getpid()} 开始接管，日志={LOGDIR / 'dispatcher_stdout.log'}｜"
            f"多槽：每 {args.interval}s 完整体检，补位走 {FAST_TICK}s 轻量探活"
            f"（槽位一退或收到收工提醒就立即补），最多 {args.max_parallel} 路并行，"
            f"唤起间隔 ≥{args.min_interval}s，{daily}"
        )
        print(boot_msg, flush=True)
        _boot_log(boot_msg)
        write_runtime_state(phase="running", slots=slots, root=root)
        last_cycle = 0.0
        last_queue_mtime = 0.0
        while True:
            beat_state: dict = {}
            try:
                # 停机开关随时生效：人中途 touch 一个，或额度熔断刚写的，都不许再派新活。
                if OFF.exists():
                    print(f"{_now().strftime('%H:%M:%S')} off｜停机开关 {OFF.name} 存在，派工器退出"
                          f"（删掉该文件即恢复）", flush=True)
                    return 0
                # 2 秒级轻探活：reap 只做 pid 存活查询（微秒级），不读队列、不写状态文件。
                # 「一个 agent 停了没有后续接着」的根因是补位要等完整体检周期，
                # 这里把感知延迟从 interval 压到 FAST_TICK。
                before = len(slots)
                tripped = {"v": False}

                def _on_finish(slot, rc, _root=root):
                    """一路收口：先判额度类失败，够了就拉闸；再判它是不是被容量闸拒掉的。"""
                    note_capacity_refusal(str(slot.get("task") or ""), slot.get("log"), root=_root)
                    res = note_quota_outcome(rc, slot.get("log"), str(slot.get("task") or ""),
                                             root=_root)
                    if res.get("quota"):
                        print(f"{_now().strftime('%H:%M:%S')} slot｜{slot.get('task') or '?'} "
                              f"rc={rc} 额度类失败（连击 {res['streak']}）", flush=True)
                    if res.get("tripped"):
                        tripped["v"] = True

                slots_before = slots
                slots = reap_slots(slots, root=root, on_finish=_on_finish)
                # reap 判死的那几条，把它们的队列租约当场还回 pending（q-470 ③）：
                # 死租约占着并发闸是「新认领全 rc=7」的直接原因，等 120 分钟硬线太贵。
                dead = [s for s in slots_before if not any(s is a for a in slots)]
                if dead:
                    try:
                        release_dead_leases(dead)
                    except Exception as exc:  # noqa: BLE001 —— 还容量失败不许停派工
                        print(f"{_now().strftime('%H:%M:%S')} warn｜死租约还回失败："
                              f"{type(exc).__name__}: {exc}", flush=True)
                if tripped["v"]:
                    print(f"{_now().strftime('%H:%M:%S')} OFF｜额度熔断已拉闸，常驻派工器退出"
                          f"（恢复：删 {OFF.name} → python ops/dispatcher.py --revive）", flush=True)
                    save_slots(slots)
                    return 0
                # 优雅停机：收到新鲜 .dispatcher.stop 后不再 claim，等在跑子进程自行收敛；
                # 超时也绝不 kill 子进程，残留交 B2 守护后续。空壳/陈旧 stop 在此被清除。
                stop_active, stop_reason = stop_file_active(STOP)
                if stop_active:
                    drain_timeout = getattr(args, "drain_timeout", DEFAULT_DRAIN_TIMEOUT)
                    print(f"{_now().strftime('%H:%M:%S')} drain｜收到 {STOP.name}，停止认领，"
                          f"等待 {len(slots)} 路收敛（超时 {drain_timeout}s）", flush=True)
                    write_runtime_state(phase="draining", slots=slots, root=root)
                    alive, residual, timed_out = drain_wait(
                        slots, timeout=drain_timeout, root=root, on_finish=_on_finish,
                    )
                    if timed_out:
                        # 残留槽位判不了死活：明确标 abandoned 并从在跑账摘除，不留
                        # pid=None 空壳让下一任实例误判（2026-12-07 q-600 换血残留事故）。
                        # 队列租约交 queue/守护回收；这里只清派工器自己的槽位账，审计行
                        # （task/pid/log/起时）留在 state.residual 备查。
                        audited = _abandon_residual(residual)
                        for t in audited:
                            try:
                                _sibling("handoff").record({
                                    "event": "abandon", "pid": t.get("pid"),
                                    "ts_start": t.get("ts_start"), "log": t.get("log"),
                                    "trigger": "dispatcher:drain_timeout",
                                })
                            except Exception:  # noqa: BLE001 — 审计失败不拦退出
                                pass
                        msg = (f"drain 超时 {drain_timeout}s 未收敛，残留 {len(audited)} 路已标 "
                               f"abandoned 摘账：{[t['task'] for t in audited]}"
                               "（不 kill 子进程，交 B2 守护后续）")
                        print(f"{_now().strftime('%H:%M:%S')} warn｜{msg}", flush=True)
                        try:
                            _sibling("journal").log("warn", msg, "",
                                                   actor_id=f"dispatcher:{os.getpid()}")
                        except Exception:  # noqa: BLE001
                            pass
                        write_runtime_state(phase="stopped", slots=[], root=root,
                                            extra={"drain_timed_out": True, "residual": audited})
                    else:
                        msg = "drain 收敛：全部子进程结束，派工器退出"
                        print(f"{_now().strftime('%H:%M:%S')} drain｜{msg}", flush=True)
                        try:
                            _sibling("journal").log("drain", msg, "",
                                                    actor_id=f"dispatcher:{os.getpid()}")
                        except Exception:  # noqa: BLE001
                            pass
                        write_runtime_state(phase="stopped", slots=[], root=root)
                    retire_stop_file(STOP)  # 收口后不留空壳，改名 .stopped.<ts> 留痕
                    return 0
                released = len(slots) < before
                woke = WAKE.exists()
                if woke:
                    try:
                        WAKE.unlink()
                    except OSError:
                        pass
                # 队列 mtime 一变（refill 灌入新活、tick 收口改状态），下一轮 2s 探活
                # 立即进完整体检，不等 wake 文件、不等周期节流——避免「活已进队列、
                # 派工器还按旧快照空槽干等」。dispatcher 侧不缓存队列条目，只记上次 mtime。
                store = root / "ops" / "queue.json"
                try:
                    queue_mtime = store.stat().st_mtime if store.exists() else 0.0
                except OSError:
                    queue_mtime = 0.0
                queue_changed = queue_mtime != last_queue_mtime
                if not (released or woke or queue_changed
                        or (time.time() - last_cycle) >= max(FAST_TICK, args.interval)):
                    g.beat()
                    time.sleep(FAST_TICK)
                    continue
                last_cycle = time.time()
                last_queue_mtime = queue_mtime
                save_slots(slots)
                try:
                    items = json.loads(store.read_text(encoding="utf-8")).get("items") or []
                except (OSError, ValueError) as exc:
                    items = []
                    print(f"{_now().strftime('%H:%M:%S')} hold｜队列读不出：{exc}", flush=True)
                # 槽位账目对账：以队列 in_progress 为唯一事实来源重建 slots（缺记补登、
                # 死 pid 标 stale、多余摘除）；不自行把任务改回 pending。
                slots, reconcile_notes = reconcile_slots(slots, items)
                for msg in reconcile_notes:
                    print(f"{_now().strftime('%H:%M:%S')} {msg}", flush=True)
                    try:
                        _sibling("journal").log("warn", msg, "",
                                               actor_id=f"dispatcher:{os.getpid()}")
                    except Exception:  # noqa: BLE001 —— 留痕失败不许拦住派工
                        pass
                # 无宿主槽位（pid=null 且 source=queue / 已被标 stale）判不了死活，但队列那头的
                # holder_pid 能判：持有进程已死就把租约还回 pending，别让死租约把并发闸占到
                # 120 分钟硬线（q-470 ③）。release_lease 内部有锁＋只认「这一路自己」的租约。
                suspects = [s for s in slots
                            if s.get("stale")
                            or (not s.get("pid") and s.get("source") == "queue")]
                if suspects:
                    try:
                        if release_dead_leases(suspects):
                            items = json.loads(store.read_text(encoding="utf-8")).get("items") or []
                    except Exception as exc:  # noqa: BLE001 —— 还容量失败不许停派工
                        print(f"{_now().strftime('%H:%M:%S')} warn｜死租约还回失败："
                              f"{type(exc).__name__}: {exc}", flush=True)
                save_slots(slots)
                # 供给口径：与 plan.py 同源（plan.supply_view）；回落旧算法只 warn 一次。
                snap = supply_snapshot(root)
                # 人工暂停（§11）：paused 时不补货、不派新活，但进程存活、心跳照写；
                # 这是人工暂停不是故障，不许自行消失。agent 不写/删该文件。
                pause = pause_status(root)
                if pause["expired"]:
                    print(f"{_now().strftime('%H:%M:%S')} pause_expired｜"
                          "暂停 until 已到点，恢复派活", flush=True)
                paused = bool(pause["paused"])
                if paused:
                    print(f"{_now().strftime('%H:%M:%S')} paused｜"
                          f"until={pause['until']} by={pause['by']}", flush=True)
                claimable_now = int(snap.get("claimable") or 0)
                refillable_now = int(snap.get("refillable") or 0)
                # 在跑口径以队列 in_progress 为准；刚派出、还没 claim 的 pending_claim
                # 槽位也算在跑。不能用 len(slots)：旧槽位残留会把空槽占满（10:26 实测
                # 在跑 7 条却被判 8/8 已满，白闲 1 路）。
                cap_view = capacity_view(items, slots, args.max_parallel)
                busy_now = int(cap_view["inflight"])
                free_now = int(cap_view["free"])
                # 心跳状态与 plan.supply_view 同源（claimable 必须真值，缺了宁可不写行）
                beat_state = {
                    "busy": f"{busy_now}/{args.max_parallel}",
                    "claimable": claimable_now,
                    "pending": sum(1 for _it in items if _it.get("status") == "pending"),
                }
                # FAMINE：可干 0 且可补 0、又有空槽 = 断供，每小时至多喊一次。
                if claimable_now == 0 and refillable_now == 0 and free_now > 0 and items:
                    maybe_alarm_famine(snap, root)
                # 供给自愈（2026-12-07）：可干 0 但还有空槽 = 白天断档，别再等 watchdog 的 5 分钟。
                # 只补货、不抢跑：refill 只从 backlog 拿真任务（有 accept、过时点闸）；
                # 900 秒冷却，避免每 2 秒扫一次盘。补完就地重读 items，本轮就能派。
                if not paused and claimable_now == 0 and free_now > 0 and items:
                    st_supply = load_state()
                    last_fill = str(st_supply.get("last_supply_refill_at") or "")
                    gap_ok = True
                    if last_fill:
                        try:
                            gap_ok = (_now() - datetime.fromisoformat(last_fill)).total_seconds() >= 900
                        except ValueError:
                            gap_ok = True
                    if gap_ok:
                        rc, out = do_refill(root)
                        st_supply["last_supply_refill_at"] = _now().isoformat(timespec="seconds")
                        save_state(st_supply)
                        tail = (out.splitlines()[-1][:90] if out else "")
                        print(f"{_now().strftime('%H:%M:%S')} supply｜可干 0、空槽 {free_now}，"
                              f"主动补货 rc={rc}｜{tail}", flush=True)
                        try:
                            items = json.loads(store.read_text(encoding="utf-8")).get("items") or []
                        except (OSError, ValueError):
                            pass
                # 槽位错配留痕：派出 q-A 的这一路却在干 q-B（或什么都没认领），写一行 journal warn，
                # 「槽位空转」从此可查，不用靠人翻日志猜。每槽位只告一次。
                slots, mismatch_msgs = note_slot_mismatches(slots, items)
                for msg in mismatch_msgs:
                    print(f"{_now().strftime('%H:%M:%S')} warn｜{msg}", flush=True)
                    try:
                        _sibling("journal").log(
                            "warn", msg, "", actor_id=f"dispatcher:{os.getpid()}",
                        )
                    except Exception:  # noqa: BLE001 —— 留痕失败不许拦住派工
                        pass
                save_slots(slots)
                # 周期刷新运行态快照（守护探活用）；增量合并，不动既有台账字段。
                write_runtime_state(phase="running", slots=slots, root=root)
                st = load_state()
                # 把本次启动的并发配置落进状态：queue.claim 的容量闸以它为准。
                # 2026-12-07 之前 queue 拿 .dispatcher_slots.json 的**在跑路数**当上限，
                # cap 永远等于 in_progress，稳态下新认领全被 5/5 拒（q-440 路实测 rc=7）。
                st["max_parallel"] = max(1, int(getattr(args, "max_parallel", 8) or 8))
                now = _now()
                # 预算耗尽 → 降速续跑（用户 2026-12-07 要求：批完就自适应，别停摆）
                maxpd, boost_note = effective_budget(st, now, int(getattr(args, 'max_per_day', 0) or 0) or 1000)
                # 在跑口径以「队列 in_progress」为唯一事实源；槽位里刚派出、还没 claim 的
                # （队列仍是 pending）也算在跑，避免同一任务被重复派。
                # 不能再拿 len(slots) 兜：槽位账目里会留已收口任务的旧条目，
                # 2026-12-07 10:16 实测 8 条 in_progress 被算成 9/8「槽位已满」，
                # 空着的 1 路白白闲置（max(len(slots), len(live_ids)) 的旧写法）。
                by_id = {str(i.get("id") or ""): i for i in items}
                live_ids: list[str] = []
                for _i in items:
                    if _i.get("status") == "in_progress":
                        _tid = str(_i.get("id") or "")
                        if _tid and _tid not in live_ids:
                            live_ids.append(_tid)
                for _s in slots:
                    _tid = str(_s.get("task") or "")
                    _it = by_id.get(_tid) or {}
                    if _it.get("status") == "pending" and _tid not in live_ids:
                        live_ids.append(_tid)
                # q-476：派活前按 claim 同源口径重算空槽（in_progress 按行数 ∪ 活槽位）。
                # 旧口径按 id 去重、只认 pending_claim，会比 claim 少算一路，于是「判有空槽
                # → 派出去 → tick 一 claim 就 8/8 REFUSE」，白烧一次日预算。两侧计数不同源时
                # 只打印差集并按较紧的那个判，不许硬起。
                cap_view = capacity_view(items, slots, args.max_parallel)
                running_count = max(len(live_ids), int(cap_view["inflight"]))
                diff_msg = capacity_note(cap_view)
                if diff_msg:
                    print(f"{now.strftime('%H:%M:%S')} capacity｜{diff_msg}", flush=True)
                    try:
                        _sibling("journal").log("warn", diff_msg, "",
                                               actor_id=f"dispatcher:{os.getpid()}")
                    except Exception:  # noqa: BLE001 —— 留痕失败不许拦住派工
                        pass
                pl = orchestrator.plan(
                    items,
                    running_count=running_count,
                    now=now,
                    last_launch=last_launch_of(st),
                    launches_today=launches_today(st, now),
                    max_parallel=args.max_parallel,
                    min_interval=args.min_interval,
                    max_per_day=maxpd,
                    slot_tasks=live_ids,
                    assigned_at=st.get("assigned") or {},
                )
                # 预算当天单调不减（2026-12-07）：原先每次 plan 都用「当前可干条数」
                # 重算 budget_today，白天供给补上后从 128 掉到 88，而当天已烧 111，
                # 派工器提前 hold——晚上 22:30 前瞻链要唤起时反而没预算。
                # 预算的意思是「今天最多烧多少」，定下之后只能向上调，不能随池子变浅回撤。
                # 降速续跑时不动 budget_today：那是额外额度，别把上限越推越高。
                if not boost_note:
                    day_key = now.date().isoformat()
                    if st.get("budget_day") != day_key:
                        st["budget_day"] = day_key
                        st["budget_today"] = 0
                    st["budget_today"] = max(
                        int(st.get("budget_today") or 0), int(pl.get("budget") or 0)
                    )
                # 429 全局退避：退避窗口内一律不派新活（只 hold launch，不写硬停机开关，
                # 也不走 402 额度熔断；到点自动恢复）。
                rb_hold = rate_backoff_hold(st)
                if rb_hold["hold"]:
                    pl = {
                        "verdict": "idle",
                        "reason": rb_hold["reason"],
                        "launch": [],
                        "budget": int(st.get("budget_today") or 0),
                    }
                assigned = st.get("assigned") or {}
                if len(assigned) > 40:       # 状态文件别无限长：只留最近 40 条租约
                    st["assigned"] = dict(
                        sorted(assigned.items(), key=lambda kv: str(kv[1]))[-40:]
                    )
                if not paused and pl["verdict"] == "launch":
                    cli = find_cli(args.cli)
                    # 第二道闸门：槽位里已有 / 本轮计划里重复的 task id 一律不起第二路。
                    # （2026-12-07 01:00 q-131、01:04 q-141 双开就是这么来的：旧逻辑照单全收。）
                    taken = {str(s.get("task") or "") for s in slots} | {
                        str(i.get("id") or "") for i in items if i.get("status") == "in_progress"
                    }
                    jobs, dup_held = dedupe_launch(pl["launch"], taken - {""})
                    # 第三道闸（q-249）：起跑前重读 queue.json，不拿循环开头那份快照直接 spawn。
                    jobs, stale_held = gate_fresh(
                        jobs,
                        read_items(store),
                        now=_now(),
                        assigned=st.get("assigned") or {},
                        min_interval=args.min_interval,
                    )
                    jobs, repushed_held = hold_repushed(
                        jobs,
                        slots=slots,
                        assigned=st.get("assigned") or {},
                        holds=st.get("capacity_hold") or {},
                        now=_now(),
                    )
                    log_holds(dup_held + stale_held + repushed_held)
                    last_spawn_mono: float | None = None
                    launch_gap = getattr(args, "launch_gap", None)
                    remote_leased = _remote_leased(root)
                    for job in jobs:
                        tid = str(job.get("id") or "")
                        if tid in remote_leased:
                            log_holds([{"id": tid,
                                        "reason": "已有远程设备租约，本机不再起第二路"}])
                            continue
                        # 容量硬闸（check-then-act 收口）：每条 spawn 前重读队列，
                        # 在跑已达上限就本轮不再起路，避免批量候选把并发顶破（10:56 实测
                        # 9/8 超卖）。跨进程手工 claim 的最终原子性由 queue.py 的锁保证。
                        fresh_items = read_items(store) or []
                        # 车道硬闸（collab 统一入口）：配额 0 / 已满不许起路。
                        # 2026-12-07 实测 q-644 在 audit 配额 0 时被派出去；这里在 spawn 前
                        # 读同一份 slot_policy/queue，把车道配额接进真实派发路径。
                        # 显式 lane 也要过 infer_lane 归一：非统筹任务写 orchestrate 会被改判。
                        lane = _job_lane(job)
                        try:
                            from ops import collab as _collab
                            lane_ok, lane_why = _collab.lane_open(
                                fresh_items, lane, root=root, item=job)
                        except Exception:  # noqa: BLE001 —— 协作层异常不许拦住派工
                            lane_ok, lane_why = True, ""
                        if not lane_ok:
                            log_holds([{"id": str(job.get("id") or ""),
                                        "reason": lane_why}])
                            continue
                        if not capacity_open(fresh_items, slots, args.max_parallel):
                            log_holds([{"id": str(job.get("id") or ""),
                                        "reason": "容量已满，本轮不再起路"}])
                            break
                        # q-668：同轮多条 launch 错开（默认 3s，--launch-gap / ASTOCK_LAUNCH_GAP
                        # 可配）。只错开启动时刻，不改任务的 claim/预算语义。
                        wait = stagger_delay(last_spawn_mono, gap=launch_gap)
                        if wait > 0:
                            print(f"{_now().strftime('%H:%M:%S')} stagger｜距上一条 launch "
                                  f"不足 {launch_gap if launch_gap is not None else launch_gap_seconds()}s，"
                                  f"等 {wait:.1f}s 再起 {job.get('id') or '?'}", flush=True)
                            time.sleep(wait)
                        key = _now().date().isoformat()
                        st["launches"][key] = int(st["launches"].get(key, 0)) + 1
                        if boost_note:
                            st["boost"] = dict(st.get("boost") or {})
                            st["boost"][key] = int(st["boost"].get(key, 0)) + 1
                        st["last_launch_at"] = _now().isoformat(timespec="seconds")
                        st["last_action"] = "launching"
                        # 租约：记下「这条任务刚被派出去」。槽位只能证明进程活着，
                        # 派出去几秒就崩退（claim BUSY rc=3）的循环要靠这个挡住。
                        st.setdefault("assigned", {})[str(job.get("id") or "")] = (
                            _now().isoformat(timespec="seconds")
                        )
                        save_state(st)
                        proc, log = spawn_tick(
                            root,
                            cli,
                            _prompt_for_job(job, lane),
                            args.permission_mode,
                            hint=job.get("id", ""),
                            task=job.get("id", ""),
                            title=str(job.get("title") or ""),
                            lane=lane,
                        )
                        last_spawn_mono = time.monotonic()
                        slot = {
                            "pid": proc.pid,
                            "ts_start": _now().isoformat(timespec="seconds"),
                            "log": str(log),
                            "task": job.get("id"),
                            "_proc": proc,
                        }
                        slots.append(slot)
                        save_slots(slots)
                        try:
                            _sibling("journal").log(
                                "launch",
                                f"{str(job.get('title') or '')[:40]} → pid {proc.pid} 日志 {log.name}",
                                job["id"],
                                actor_id=f"dispatcher:{os.getpid()}",
                                task_id=job["id"],
                            )
                        except Exception:  # noqa: BLE001 —— 留痕失败不许拦住派工
                            pass
                        print(
                            f"{_now().strftime('%H:%M:%S')} launch｜{job['id']} "
                            f"{str(job.get('title') or '')[:40]} → pid {proc.pid} 日志 {log.name}",
                            flush=True,
                        )
                    st["last_action"] = "launch"
                    st["last_reason"] = pl["reason"]
                    save_state(st)
                else:
                    st["last_action"] = pl["verdict"]
                    st["last_reason"] = pl["reason"]
                    st["last_check_at"] = now.isoformat(timespec="seconds")
                    save_state(st)
                    reason_disp = annotate_conflict_reason(pl, items)
                    print(
                        f"{now.strftime('%H:%M:%S')} {pl['verdict']}｜{_strip_busy_count(reason_disp)}"
                        f"（在跑 {busy_now}/{args.max_parallel}）",
                        flush=True,
                    )
                # 本路这一轮跑完了：没有唤起决策也留一行心跳（≤1 行/分钟），
                # 否则「活着但闲着」的分钟在供断采样里等于没观测（q-557）。
                idle_heartbeat(beat_state, root=root, now=now)
            except SystemExit:
                raise
            except Exception as exc:  # noqa: BLE001 — 常驻进程不能因为一次异常就死掉
                print(f"{_now().strftime('%H:%M:%S')} error｜{type(exc).__name__}: {exc}", flush=True)
            g.beat()
            # 锁归属自检（2026-12-07）：还跑着但没有锁 = 有更新的实例接管了。
            # 这种「无锁僵尸」最坏：它会照常派 tick（重复唤起）、照常写 state（把
            # status 的上次判断改成 hold 48 这种旧口径），退出时还会把别人的锁删掉。
            # 发现锁不是自己就安静退出，且不要动锁文件（__exit__ 已按 pid 判归属）。
            holder = read_pid()
            if holder and holder != os.getpid():
                print(f"{_now().strftime('%H:%M:%S')} yield｜锁已归 {holder}（本进程 {os.getpid()}），"
                      "无锁实例退出、不删锁", flush=True)
                return 0
            time.sleep(FAST_TICK)


def read_pid(lock: Path | None = None) -> int:
    try:
        return int((lock or LOCK).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def _pid_alive(pid: int) -> bool:
    """只查询不杀。Windows 上绝不能用 os.kill(pid, 0) —— 那是 TerminateProcess。

    2026-12-07（q-392）：改用显式 `WinDLL` + restype/argtypes。`ctypes.windll` 默认把
    HANDLE 当 c_int，64 位下句柄高位一旦非零就会把 OpenProcess/GetExitCodeProcess 的
    调用打偏，活进程被判死（谁碰上谁背「槽位凭空消失」的锅）。
    """
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def _windows_process_parents() -> list[tuple[int, int]]:
    """Windows 进程表 `(pid, ppid)`，只走 kernel32 Toolhelp32，不引第三方库。

    仓里没有 psutil，也不该为一个探活去装依赖；快照方式一次拿全表，
    调用方自己按 ppid 建树。
    """
    if os.name != "nt":
        return []
    import ctypes
    from ctypes import wintypes

    class _PE32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PE32W)]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PE32W)]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]

    snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    if not snap or int(snap) == int(wintypes.HANDLE(-1).value):
        return []
    rows: list[tuple[int, int]] = []
    try:
        entry = _PE32W()
        entry.dwSize = ctypes.sizeof(_PE32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            rows.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID)))
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return rows


def _pid_create_epoch(pid: int) -> float | None:
    """进程创建时间（epoch 秒）。读不到返回 None —— 「无从判龄」不等于「已死」。"""
    if os.name != "nt" or pid <= 0:
        return None
    import ctypes
    from ctypes import wintypes

    class _FT(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(_FT)] * 4
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]

    handle = k32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return None
    try:
        parts = [_FT(), _FT(), _FT(), _FT()]  # creation / exit / kernel / user
        if not k32.GetProcessTimes(handle, *[ctypes.byref(p) for p in parts]):
            return None
        c = parts[0]
        return ((c.dwHighDateTime << 32) | c.dwLowDateTime) / 1e7 - 11644473600.0
    finally:
        k32.CloseHandle(handle)


def _ts_epoch(value) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def _pid_tree_alive(pid: int, not_before=None) -> bool:
    """pid **或它的任一后代**还活着就算活。

    槽位里记的是 `cmd.exe /c doubao.cmd` 的包装 pid；包装先退、node 还在跑是常态。
    只问 pid 本身会把活槽位判死（q-392：slots 被清空，派工器以为 0 路，再派一遍）。
    `not_before`（槽位 ts_start）用来排除 pid 回收后复用造成的误判：
    创建时间明显早于这一路启动的进程不是它的后代。
    """
    if not pid or pid <= 0:
        return False
    if _pid_alive(int(pid)):
        return True
    rows = _windows_process_parents()
    if not rows:
        return False
    children: dict[int, list[int]] = {}
    for child, parent in rows:
        children.setdefault(parent, []).append(child)
    cutoff = _ts_epoch(not_before)
    seen = {int(pid)}
    queue = [int(pid)]
    while queue:
        cur = queue.pop()
        for child in children.get(cur, []):
            if child in seen:
                continue
            seen.add(child)
            queue.append(child)  # 继续往下找（cmd → 中间壳 → node）
            if _pid_alive(child):
                started = _pid_create_epoch(child)
                if cutoff is None or started is None or started >= cutoff - 300:
                    return True
    return False


def heartbeat_age(lock: Path | None = None) -> float | None:
    """心跳文件多新（秒）。文件不存在返回 None —— 那是「没起来过」，不是「刚死」。"""
    p = lock or LOCK
    try:
        return time.time() - p.stat().st_mtime
    except OSError:
        return None


def alive(stale: int = GUARD_STALE, lock: Path | None = None) -> bool:
    """真活着 = 锁里的 pid 还在，或（pid 读不出时）心跳还没过期。

    只按 mtime 判断会把「刚崩、锁还新」误判成活着，白白把复活挡在门外。
    """
    p = lock or LOCK
    if not p.exists():
        return False
    pid = read_pid(p)
    if pid:
        return _pid_alive(pid)
    age = heartbeat_age(p)
    return age is not None and age < stale


def spawn_loop(root: Path = ROOT) -> int:
    """后台起一个常驻派工器（不带控制台窗口），返回 pid。"""
    LOGDIR.mkdir(parents=True, exist_ok=True)
    py = Path(sys.executable)
    pythonw = py.with_name("pythonw.exe")
    exe = pythonw if pythonw.exists() else py
    env = dict(os.environ)
    env.pop("ASTOCK_DISPATCHED", None)  # 复活出来的必须是干净的常驻进程，不能继承子会话标记
    with (LOGDIR / "dispatcher_stdout.log").open("ab") as fh:
        proc = _PROC.Popen(
            [str(exe), str(root / "ops" / "dispatcher.py"), "--loop", "--root", str(root)],
            cwd=str(root),
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            detach=True,
            start_new_session=(os.name != "nt"),
            env=env,
        )
    return proc.pid


def revive(
    root: Path = ROOT,
    *,
    stale: int = GUARD_STALE,
    min_gap: int = 600,
    max_fails: int = 5,
    wait_s: int = 8,
    spawn=None,
) -> tuple[bool, str]:
    """复活：心跳停了就把常驻派工器重新拉起来。幂等，可被 watchdog 每 5 分钟调用。

    四条不复活：停机开关在（那是人主动关的）、心跳还新、刚试过（min_gap 冷却）、
    今天已经失败太多次（不许变成每 5 分钟一次的进程风暴）。
    """
    if OFF.exists():
        return False, f"停机开关 {OFF.name} 存在，不复活"
    if alive(stale=stale):
        age = heartbeat_age()
        return False, f"还活着（pid {read_pid()}，心跳 {int(age) if age is not None else '?'}s）"
    st = load_state()
    rv = dict(st.get("revive") or {})
    day = _now().date().isoformat()
    if rv.get("day") != day:
        rv = {"day": day, "count": 0, "fails": 0}
    try:
        gap = (_now() - datetime.fromisoformat(rv["last_at"])).total_seconds()
        if gap < min_gap:
            return False, f"复活冷却中，还差 {int(min_gap - gap)} 秒"
    except (KeyError, TypeError, ValueError):
        pass
    if int(rv.get("fails", 0)) >= max_fails:
        return False, f"今日复活已失败 {rv['fails']} 次，停手等人工（AUTONOMY §4）"

    rv["count"] = int(rv.get("count", 0)) + 1
    rv["last_at"] = _now().isoformat(timespec="seconds")
    try:
        pid = (spawn or spawn_loop)(root)
    except Exception as exc:  # noqa: BLE001 — 拉起失败要记账，不能把 watchdog 拖崩
        rv["fails"] = int(rv.get("fails", 0)) + 1
        st["revive"] = rv
        save_state(st)
        return False, f"拉起失败：{type(exc).__name__}: {exc}"

    for _ in range(max(1, wait_s) * 2):
        time.sleep(0.5)
        if alive(stale=60):
            rv["fails"] = 0
            st["revive"] = rv
            st["last_revive_at"] = rv["last_at"]
            save_state(st)
            return True, f"已复活（pid {read_pid() or pid}）"
    rv["fails"] = int(rv.get("fails", 0)) + 1
    st["revive"] = rv
    save_state(st)
    return False, f"拉起后 {wait_s}s 内没有心跳（pid {pid}）"


class guard:
    """单实例心跳锁：另一个派工器还活着就拒绝启动。

    不探 pid（Windows 上判断进程存活要么依赖第三方库、要么误杀），只看心跳文件多新。

    加固理由（2026-12-07 01:38 补，注意诊断口径）：旧实现是「先 exists() 再 write_text()」，
    中间有一段 TOCTOU 窗口，理论上同秒启动的两个进程都能穿过去。**当天实际观测到的
    「两个派工器」是误判**：`.venv\\Scripts\\python.exe` 只是启动器，会再 exec 一个
    `Python314\\python.exe` 子进程，父子各占一个 pid（19264→27528、18380→28376 都是这种），
    锁里写的是子进程。所以真因始终是「常驻进程内存里跑着启动时的旧代码」，不是双实例；
    锁改原子创建只是把那个理论窗口一并关掉，代价为零。以后数派工器个数要看父子关系或锁，
    不能数 pid。
    """

    def __init__(self, path: Path = LOCK, stale: int = GUARD_STALE):
        self.path = path
        self.stale = stale

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                pid = read_pid(self.path)
                if pid and _pid_alive(pid):
                    raise SystemExit(f"已有派工器在跑（pid {pid}），本次退出")
                age = heartbeat_age(self.path)
                # 文件刚被对手创建、pid 还没写进去：也按「有人正在抢」处理，不放行。
                if not pid and age is not None and age < self.stale:
                    raise SystemExit(f"已有派工器在跑（心跳 {int(age)}s 前，阈值 {self.stale}s），本次退出")
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise SystemExit(f"锁文件回收失败（{type(exc).__name__}: {exc}），本次退出")
                continue
            try:
                os.write(fd, str(os.getpid()).encode("utf-8"))
            finally:
                os.close(fd)
            return self
        raise SystemExit(f"抢锁 {self.path.name} 三次都失败，本次退出")

    def beat(self) -> None:
        # 只给「锁里写着我自己 pid」的那一路续心跳。抢锁失败却还活着的重复进程若也 touch，
        # 会把僵尸心跳续成「还活着」，watchdog 的复活就被永久挡住。
        try:
            if read_pid(self.path) != os.getpid():
                return
            self.path.touch()
        except OSError:
            pass

    def __exit__(self, *exc):
        # 只删「写着自己 pid」的锁（2026-12-07）：无锁僵尸实例退出时把新实例的锁删掉，
        # 会让下一个 watchdog 周期再起一个第三实例——三开就是从这儿来的。
        try:
            if read_pid(self.path) != os.getpid():
                return False
        except OSError:
            return False
        # Windows 上「别的进程正在读锁文件」时 unlink 会 WinError 32；重试几次，
        # 实在删不掉就留着——里面写着已经没有的 pid，下一次启动会按僵尸锁回收。
        for _ in range(3):
            try:
                self.path.unlink()
                return False
            except FileNotFoundError:
                return False
            except OSError:
                time.sleep(0.02)
        return False


def cycle(args: argparse.Namespace, *, state: dict | None = None) -> tuple[str, str]:
    root = Path(args.root).resolve()
    now = _now()
    st = load_state()
    cur = state if state is not None else supply_snapshot(root)
    # 预算耗尽 → 降速续跑（用户 2026-12-07 要求：批完就自适应加密，别停摆）
    maxpd, boost_note = effective_budget(st, now, int(getattr(args, 'max_per_day', 0) or 0) or 1000)
    action, reason = decide(
        cur,
        now=now,
        last_launch=last_launch_of(st),
        launches_today=launches_today(st, now),
        min_interval=args.min_interval,
        max_per_day=maxpd,
    )
    if boost_note:
        reason = f"{reason}｜{boost_note}"
    if action == "refill" and not args.dry_run:
        rc, out = do_refill(root)
        reason = f"{reason} → refill rc={rc} {' '.join(out.split())[:120]}"
        cur = supply_snapshot(root)
        action, reason = decide(
            cur,
            now=now,
            last_launch=last_launch_of(st),
            launches_today=launches_today(st, now),
            min_interval=args.min_interval,
            max_per_day=maxpd,
            just_refilled=True,
        )
        reason = f"补货后：{reason}"
    if action == "launch":
        # 单路 --once / 单槽也要先问一遍统筹：槽位里已有的 task、队列在跑的 task、
        # 刚派出去还在租约内的 task，都不许再起一路。
        # decide() 只看「队列里有没有在跑/可干」，看不见槽位里刚派出去还没 claim 的那几路，
        # 所以这里用同一个 orchestrator.plan 做候选过滤（--once --dry-run 也走，便于复现）。
        pl = None
        slots: list[dict] = []
        try:
            slots = load_slots(root / "ops" / ".dispatcher_slots.json")
            items = json.loads((root / "ops" / "queue.json").read_text(encoding="utf-8")).get("items") or []
            # 在跑口径以队列 in_progress 为准；槽位里不在队列的任务视为刚派出未 claim。
            # q-476：与 multi_loop 同一口径（claim 同源，in_progress 按行数 ∪ 活槽位），
            # 单路 --once 也不许按「去重后的 busy_count」派出第 9 路。
            maxp = max(1, int(getattr(args, "max_parallel", 1) or 1))
            pl = _sibling("orchestrator").plan(
                items,
                running_count=max(busy_count(items, slots),
                                  capacity_view(items, slots, maxp)["inflight"]),
                now=now,
                last_launch=last_launch_of(st),
                launches_today=launches_today(st, now),
                max_parallel=maxp,
                min_interval=getattr(args, "min_interval", MIN_INTERVAL),
                max_per_day=maxpd,
                slot_tasks=[str(s.get("task") or "") for s in slots],
                assigned_at=st.get("assigned") or {},
            )
        except Exception as exc:  # noqa: BLE001 — 统筹算不出来就退回 decide，但不能吞掉原因
            reason = f"{reason}｜统筹读不出（{type(exc).__name__}: {exc}），按 decide 走"
        if pl is not None:
            if pl.get("verdict") != "launch":
                action, reason = "wait", f"统筹口径不发放：{pl.get('reason')}"
            else:
                ids = [str(j.get("id") or "") for j in (pl.get("launch") or []) if str(j.get("id") or "")]
                if ids:
                    reason = f"{reason}｜候选 {','.join(ids)}"
        # 第三道闸（q-249）：候选算出来到真 spawn 之间可能隔了几次写盘，动手指令前
        # 必须按「此刻的队列」重判一次——defer/已认领/同 id 冷却，任何一条都别再起。
        cand = list((pl or {}).get("launch") or [])
        jobs, held = gate_fresh(
            cand,
            read_items(root / "ops" / "queue.json"),
            now=now,
            assigned=st.get("assigned") or {},
            min_interval=getattr(args, "min_interval", MIN_INTERVAL),
        )
        jobs, repushed_held = hold_repushed(
            jobs,
            slots=slots,
            assigned=st.get("assigned") or {},
            holds=st.get("capacity_hold") or {},
            now=now,
        )
        remote_leased = _remote_leased(root)
        if remote_leased:
            remote_held = [{"id": str(j.get("id") or ""),
                            "reason": "已有远程设备租约，本机不再起第二路"}
                           for j in jobs if str(j.get("id") or "") in remote_leased]
            jobs = [j for j in jobs if str(j.get("id") or "") not in remote_leased]
            repushed_held = list(repushed_held) + remote_held
        log_holds(held + repushed_held)
        if cand and not jobs:
            action = "wait"
            reason = (f"起跑前重读队列：{len(held) + len(repushed_held)} 条已不该起"
                      f"（{(held + repushed_held)[0]['reason'] if (held + repushed_held) else '候选没有 id'}）")
    if action == "launch" and not args.dry_run:
        # 先把「已发起」记账，再等子进程。理由有两条：
        # 1) tick 跑 40 分钟后 --status 才看得见「正在跑」；2) 冷却是按发起时间算的，
        #    如果 tick 把派工器一起拖崩，重启后不能立刻再起一次（否则就是崩溃循环）。
        key = _now().date().isoformat()
        st["launches"][key] = int(st["launches"].get(key, 0)) + 1
        if boost_note:
            st["boost"] = dict(st.get("boost") or {})
            st["boost"][key] = int(st["boost"].get(key, 0)) + 1
        st["last_launch_at"] = _now().isoformat(timespec="seconds")
        st["last_action"] = "launching"
        save_state(st)
        cli = find_cli(args.cli)
        log = None
        try:
            prompt = REVIEW_PROMPT if _review_pending(root) else TICK_PROMPT
            rc, log = do_launch(root, cli, prompt, args.permission_mode, args.timeout)
            reason = f"{reason} → 唤起 rc={rc}，日志 {log.name}"
        except subprocess.TimeoutExpired:
            rc = -1
            reason = f"{reason} → 唤起超时 {args.timeout}s，已强制结束子进程"
        except (OSError, FileNotFoundError) as exc:
            rc = -2
            reason = f"{reason} → 唤起失败：{type(exc).__name__}: {exc}"
        st["last_launch_rc"] = rc
        if rc >= 0:
            st["last_launch_log"] = str(log)
        # 单路模式也要数额度类失败：rc 非 0 且日志命中额度关键词，连击到阈值就拉闸。
        # 熔断连击是 note_quota_outcome 自己读盘写盘的，这里必须重新 load 一次，
        # 否则本轮开头那份旧快照会把刚写上的 streak 覆盖回去（连击永远数不到 2）。
        qres = note_quota_outcome(rc, log, root=root)
        st = load_state()
        st["last_launch_rc"] = rc
        if rc >= 0:
            st["last_launch_log"] = str(log)
        if qres.get("quota"):
            reason = f"{reason}｜额度类失败（连击 {qres['streak']}）"
        if qres.get("tripped"):
            action = "off"
            reason = f"{reason}｜额度熔断已拉闸，派工器退出（删 {OFF.name} 后 --revive 恢复）"
        cur = supply_snapshot(root)
    st["last_action"] = f"dry:{action}" if args.dry_run else action
    st["last_reason"] = reason
    st["last_check_at"] = now.isoformat(timespec="seconds")
    # 单路模式也要把并发配置写进状态（queue.claim 的容量闸读这个字段）
    st["max_parallel"] = max(1, int(getattr(args, "max_parallel", 8) or 8))
    st["budget_today"] = (
        int(args.max_per_day) if args.max_per_day and args.max_per_day > 0
        else _sibling("orchestrator").daily_budget(now, cur.get("claimable", 0))
    )
    save_state(st)
    record(action, reason, cur, root=root)
    return action, reason


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="队列派工器：空闲唤起 tick，在跑就等")
    ap.add_argument("--once", action="store_true", help="只判断并执行一次")
    ap.add_argument("--loop", action="store_true", help="常驻轮询")
    ap.add_argument("--revive", action="store_true", help="心跳停了就把常驻派工器拉起来（幂等）")
    ap.add_argument("--status", action="store_true", help="打印状态")
    ap.add_argument("--dry-run", action="store_true", help="只打印判断，不 refill 不唤起")
    ap.add_argument("--interval", type=int, default=POLL_SEC, help="完整体检间隔秒（补位另走 2 秒轻探活，不受它限制）")
    ap.add_argument("--min-interval", type=int, default=MIN_INTERVAL, help="两次唤起最小间隔秒")
    ap.add_argument("--launch-gap", type=float, default=launch_gap_seconds(),
                    help="同一轮多条 launch 的最小间隔秒（默认 3s，0=关闭；也可用 ASTOCK_LAUNCH_GAP）")
    ap.add_argument("--max-per-day", type=int, default=MAX_PER_DAY,
                    help="每日唤起上限；0=自适应（48→128，按队列可干条数伸缩）")
    ap.add_argument(
        "--max-parallel", type=int, default=default_parallel(),
        help=f"最多同时几路 worker（默认={default_parallel()}，即硬上限；1 = 旧的单路同步模式）",
    )
    ap.add_argument("--permission-mode", default="always_allow", help="传给 doubao 的权限模式")
    ap.add_argument("--timeout", type=int, default=3600, help="单次 tick 硬超时秒（兜底，正常靠 prompt 自控）")
    ap.add_argument("--cli", default=None, help="doubao CLI 路径")
    ap.add_argument("--reconcile-slots", action="store_true",
                    help="以队列 in_progress 为准重建槽位账目后退出（配合 --dry-run 只复算）")
    ap.add_argument("--drain-timeout", type=int, default=DEFAULT_DRAIN_TIMEOUT,
                    help="优雅停机等子进程收敛的最长秒数（默认 900s；超时不 kill，残留交守护）")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    if args.max_parallel > MAX_PARALLEL:
        print(f"--max-parallel {args.max_parallel} 超过硬上限，夹到 {MAX_PARALLEL}（再多核也抢不过来）",
              flush=True)
        args.max_parallel = MAX_PARALLEL
    if args.max_parallel < 1:
        args.max_parallel = 1

    if args.reconcile_slots:
        return cmd_reconcile_slots(root, dry_run=args.dry_run)

    if args.status:
        st = load_state()
        cur = supply_snapshot(root)
        age = heartbeat_age()
        if not LOCK.exists():
            live = "未运行"
        elif alive():
            live = f"存活（pid {read_pid()}，心跳 {int(age or 0)}s）"
        else:
            live = f"心跳停了（{int(age or 0)}s）"
        off = off_switch_info()
        mark = "（额度熔断）" if off["quota"] else ""
        print(f"派工器：{live}｜停机开关={'有' + mark if off['exists'] else '无'}")
        print(f"并发上限：{args.max_parallel} 路（默认 {default_parallel()}，硬上限 {MAX_PARALLEL}）")
        if off["quota"]:
            q = st.get("quota") or {}
            print(f"额度熔断：连续 {q.get('streak') or 0} 次额度类失败（最后 {q.get('task') or '?'} "
                  f"rc={q.get('rc')} 命中「{q.get('marker') or '?'}」@ {q.get('at') or '?'}）")
            print("恢复：充值/换额度后删掉 ops/.dispatcher_off，再 python ops/dispatcher.py --revive")
        print(f"队列：{running_text(cur)}｜可干={cur['claimable']}｜可补={cur.get('refillable', 0)}"
              f"｜待办={cur['pending']}｜defer={cur['deferred']}｜完成={cur['done']}")
        print(f"今日唤起：{launches_today(st, _now())} 次｜预算：{st.get('budget_today') or '自适应'}｜"
              f"上次：{st.get('last_launch_at') or '从未'}")
        print(f"上次判断：{st.get('last_action') or '-'}｜{st.get('last_reason') or '-'}")
        print(decision_ledger_line())
        live_slots = load_slots()
        print(slots_text(cur, live_slots))
        rel, rel_why = release_needed(root)
        print(f"release_needed｜{'yes' if rel else 'no'}｜{rel_why}")
        pause = pause_status(root)
        if pause["paused"]:
            print(f"paused｜until={pause['until']} by={pause['by']}")
        elif pause["expired"]:
            print("pause_expired｜暂停 until 已到点")
        return 0

    if args.revive:
        ok, why = revive(root)
        print(("REVIVED｜" if ok else "SKIP｜") + why)
        return 0 if ok or "还活着" in why else 1

    if args.loop and os.environ.get("ASTOCK_DISPATCHED") == "1":
        print("当前进程本身是被派工器唤起的 tick，拒绝再起一个常驻派工器（防套娃）")
        return 2

    if args.loop and OFF.exists():
        print(f"发现停机开关 {OFF.name}，派工器不启动（删掉该文件即恢复）")
        return 0

    if args.loop and stop_file_active(STOP)[0]:
        print(f"发现新鲜停机信号 {STOP.name}，派工器不启动（删掉该文件即恢复）")
        return 0

    if not args.loop:
        action, reason = cycle(args)
        print(f"{action}｜{reason}")
        return 0

    if args.max_parallel > 1:
        return _run_forever(args)

    with guard() as g:
        daily = (
            f"每日 ≤{args.max_per_day} 次" if args.max_per_day and args.max_per_day > 0
            else f"每日自适应 {BASE_PER_DAY}→{CEILING_PER_DAY} 次"
        )
        print(f"派工器启动：每 {args.interval}s 轮询，唤起间隔 ≥{args.min_interval}s，{daily}", flush=True)
        while True:
            if stop_file_active(STOP)[0]:
                write_runtime_state(phase="stopped", slots=[], root=root)
                print(f"{_now().strftime('%H:%M:%S')} drain｜收到 {STOP.name}，"
                      "单路模式停止认领并退出", flush=True)
                retire_stop_file(STOP)
                return 0
            try:
                action, reason = cycle(args)
            except SystemExit:
                raise
            except Exception as exc:  # 常驻进程不能因为一次异常就死掉
                action, reason = "error", f"{type(exc).__name__}: {exc}"
            print(f"{_now().strftime('%H:%M:%S')} {action}｜{reason}", flush=True)
            if action == "off" or OFF.exists() or stop_file_active(STOP)[0]:
                if action != "off":
                    print(f"{_now().strftime('%H:%M:%S')} off｜停机开关 {OFF.name} 出现，派工器退出",
                          flush=True)
                return 0
            g.beat()
            time.sleep(max(10, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
