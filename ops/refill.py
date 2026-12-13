"""ops/refill.py — 队列补货探测器

为什么单独一个文件：探测器是"从仓库现状推导该干什么"的纯逻辑，要能被单测直接调；
塞在 ops/queue.py 里既不好测，也容易把 CLI 层越写越厚。

设计要点：
- 7 天冷却 + 单次 ≤3 条：做完的事不重复补货，真问题一周后再出现，避免队列变成垃圾场。
- 去重键 refill_key：标题里带"35 条""停滞 30h"这类波动数字时按标题去重会失效。
- 只做零成本本地扫描：读文件、探端口；不联网、不跑测试、不加载模型。
"""

from __future__ import annotations

import hashlib
import json
import re
import socket
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


REFILL_COOLDOWN_DAYS = 7
REFILL_MAX_ADD = 8     # 对齐 8 路并行：一次补够，别让空槽等供给

# distill-pace 三个分支各用独立键（q-850）。此前三支共用裸键 `distill-pace`：
# - pending/in_progress 的去重只看键，任一支在队列里就会挡住另外两支；
# - 审计按 key 归桶，q-278（停滞）与 q-677（manifest 缺失）被算成同一条复燃链。
# 老账仍带裸键，所以每支候选带 legacy 键做**同标题**冷却兜底，7 天冷却不断档。
DISTILL_PACE_LEGACY_KEY = "distill-pace"
DISTILL_PACE_KEYS = {
    "manifest": "distill-pace:manifest",
    "parse": "distill-pace:parse",
    "stale": "distill-pace:stale",
}


def _closed_recently(data: dict[str, Any], key: str, days: int = REFILL_COOLDOWN_DAYS,
                     title: str | None = None,
                     alt_keys: tuple[str, ...] = ()) -> bool:
    """同一去重键在冷却期内关闭过就不再补货。

    键优先取 refill_key（标题里带"35 条""停滞 30h"这类波动数字时，按标题去重会失效，
    每小时都会当成新活再补一条）；没有 refill_key 的历史条目退回用标题。
    只认 closed_at 存在的条目；还在 pending/in_progress 的由调用方的 existing 集合挡。

    `title` 传入时再核一层标题：backlog id 复用会让两条不同的活共用一个
    `backlog:b-NNN`，只认 key 会把新活误判成「冷却期内已跑完」，供给静默归零
    （2026-12-07 实测：b-117/118/119 三件新活被 q-161/162/163 的旧 key 挡死）。

    `alt_keys` 是历史别名键（q-850）：键刚拆分时，老账还停在裸键上，
    只认新键会让刚关过的同一件事在 7 天内又被补一次。别名仍走标题二次核销，
    所以只兜同一件事，不会把别的分支一起挡掉。
    """
    return _closed_match(data, key, days, title=title, alt_keys=alt_keys) is not None


def _closed_match(data: dict[str, Any], key: str, days: int = REFILL_COOLDOWN_DAYS,
                  title: str | None = None,
                  alt_keys: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """冷却命中的**那条旧账**（q-814）：判据与 `_closed_recently` 完全同一份，只是把
    「哪一条、什么时候关的」带出来，好在 +0 摘要里写清候选是被谁挡下的。

    以前只返回 bool，摘要只能说「同题/冷却/文件冲突」三合一，事后分不清是
    「这件事刚做过」还是「队列里已经有同一条」——q-795 的分桶也只能一锅记。
    """
    cutoff = datetime.now() - timedelta(days=days)
    want_title = _norm_title(title) if title else None
    keys = {key, *[str(k) for k in alt_keys if k]}
    for item in data["items"]:
        if (item.get("refill_key") or item.get("title")) not in keys:
            continue
        closed = item.get("closed_at")
        if not closed:
            continue
        if want_title is not None and _norm_title(item.get("title")) != want_title:
            continue  # key 撞车但说的不是同一件事：不算这条的冷却
        try:
            if datetime.fromisoformat(closed) >= cutoff:
                return item
        except ValueError:
            return item  # 时间字段坏了，保守当作刚关过，宁可不补
    return None


def _pending_alt_match(data: dict[str, Any], key: str, title: str,
                       alt_keys: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """同题条目还在队列里（含老别名键）就不要再补一条（q-850）。

    `existing` 只按键判，键刚拆分时，老键上的 pending 会与新键失联，
    同一件事就被补成两条；这里补一层「别名键 + 同标题」的 pending 核对。
    """
    keys = {key, *[str(k) for k in alt_keys if k]}
    want_title = _norm_title(title)
    for item in data["items"]:
        if item.get("status") not in {"pending", "in_progress"}:
            continue
        if (item.get("refill_key") or item.get("title")) not in keys:
            continue
        if _norm_title(item.get("title")) == want_title:
            return item
    return None


def _norm_title(text: Any) -> str:
    """标题比对用的归一化：去空白、去数字、去首尾标点，只比前 24 字。

    数字必须抹掉：探测器的标题常带波动计数（「蒸馏失败归因（33 条）」vs「（35 条）」），
    只改数字的同一件事要判成同一条，否则稳定 key 的去重会被标题差一位数绕过去。
    """
    s = re.sub(r"\d+", "", "".join(str(text or "").split()))
    return s.strip("。.;；,，:：()（）")[:24]


_REVIEW_MODS: dict[str, Any] = {}


def _review(root: Path):
    """按路径加载 ops/review.py（queue.refill 可能从任意 cwd 跑，`import ops.review` 不可靠）。"""
    key = str(root)
    mod = _REVIEW_MODS.get(key)
    if mod is not None:
        return mod
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ops_review", Path(__file__).resolve().parent / "review.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _REVIEW_MODS[key] = mod
    return mod


def _d_daily_review(root: Path) -> dict[str, Any] | None:
    """22 点后当天还没复核就补一条只读审计任务；一天只有一条（键带日期）。"""
    review = _review(root)
    ok, _why = review.due(root)
    if not ok:
        return None
    day = review.today()
    return {
        "key": f"review:{day}",
        "title": f"每日复核 {day}：只读审计当天 commits 与报告",
        "priority": 1,
        "files": ["reports/reviews/"],
        "accept": [
            f"reports/reviews/review_{day}.md 存在，开头有 PASS/FAIL，且每条 commit 都有证据",
            "最后有「需要人看的一件事」（没有写无）",
            "queue.py done 的 note 带判定与报告路径；review.py mark 已记账",
        ],
        "review": True,
    }


def _d_service_down(root: Path, port: int = 8091) -> dict[str, Any] | None:
    """看板端口连不上就补一条重启任务。只做 socket 探测，不发 HTTP 请求。"""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return None
    except OSError:
        pass
    return {
        "key": f"service-down:{port}",
        "title": f"看板服务 {port} 掉线：重启并确认监听",
        "priority": 1,
        "files": [f"data/logs/web_dashboard_{date.today():%Y%m%d}"],
        "accept": [f"{port} 端口重新可连（socket 探测通过）", "启动命令与日志路径记进 ops/README.md"],
    }


def _d_night_log_error(root: Path) -> dict[str, Any] | None:
    night_log = root / "data/logs/night_train.log"
    if not night_log.exists():
        return None
    tail = night_log.read_text(encoding="utf-8", errors="replace")[-4000:]
    if "Traceback" not in tail and "Error" not in tail:
        return None
    return {
        "key": "night-log-error",
        "title": "排查夜间训练窗口日志中的异常（data/logs/night_train.log）",
        "priority": 1,
        "files": ["data/logs/night_train.log", "scripts/night_train.ps1"],
        "accept": ["复现异常并给出修复或明确记录为已知问题"],
    }


def _d_open_incidents(root: Path) -> dict[str, Any] | None:
    incidents = root / "reports/incidents.md"
    if not incidents.exists():
        return None
    text = incidents.read_text(encoding="utf-8", errors="replace")
    if "待处理" not in text:
        return None
    return {
        "key": "open-incidents",
        "title": "处理 reports/incidents.md 中标记「待处理」的事故项",
        "priority": 1,
        "files": ["reports/incidents.md"],
        "accept": ["每条待处理项改为已处理并写处理动作"],
    }


def _distill_done(done_dir: Path, fallback: int) -> int:
    """真实进度以 hashes.jsonl 的唯一 hash 为准，manifest 只作兜底。

    manifest 只在整窗收尾时写一次；窗口在跑的几小时里它一直是上一次的旧数
    （2026-12-07 06:35 起的窗口已到 1157 条，manifest 还写着 1026），
    拿它算进度会把「正在长」误报成「停滞」，还会把补跑任务里的 done 写错。
    """
    hashes = done_dir / "hashes.jsonl"
    if not hashes.exists():
        return fallback
    try:
        seen: set[str] = set()
        for line in hashes.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                h = json.loads(line).get("hash")
            except json.JSONDecodeError:
                continue
            if isinstance(h, str) and h:
                seen.add(h)
        return len(seen) or fallback
    except OSError:
        return fallback


def _last_distill_activity(root: Path, ledger_last: datetime | None) -> datetime | None:
    """整窗收尾时间与样本文件 mtime 取最大者。

    台账只在窗口收尾时追加一行，所以「窗口正在跑」这一状态在台账里是不可见的；
    样本/登记/失败三个文件每落一条就会刷新 mtime，用它判活比台账新得多。
    2026-12-07 就是这个盲区让 refill 把在跑的窗口判成「停滞 20h」，白开了一条补跑任务。
    """
    activity = ledger_last
    done_dir = root / "data/reports/qwen_tuning/distill_batch"
    for name in ("samples.jsonl", "hashes.jsonl", "failures.jsonl"):
        path = done_dir / name
        if not path.exists():
            continue
        try:
            mtime = datetime.fromtimestamp(path.stat().st_mtime)
        except OSError:
            continue
        if activity is None or mtime > activity:
            activity = mtime
    return activity


def _d_distill_pace(root: Path) -> dict[str, Any] | None:
    """蒸馏进度停滞超过 20 小时就补一条补跑任务；已达标或在跑则不补。"""
    manifest = root / "data/reports/qwen_tuning/distill_batch/manifest.json"
    if not manifest.exists():
        return {
            "key": DISTILL_PACE_KEYS["manifest"],
            "alt_keys": [DISTILL_PACE_LEGACY_KEY],
            "title": "先跑一次蒸馏窗口，产出 distill_batch/manifest.json",
            "priority": 2,
            "files": ["data/reports/qwen_tuning/distill_batch"],
            "accept": ["manifest.json 存在且 done>0、stop_reason 有记录"],
        }
    try:
        meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
        done, target = int(meta.get("done", 0)), int(meta.get("target", 0))
    except (OSError, TypeError, ValueError):
        return {
            "key": DISTILL_PACE_KEYS["parse"],
            "alt_keys": [DISTILL_PACE_LEGACY_KEY],
            "title": "distill_batch/manifest.json 解析失败：先修好再续跑",
            "priority": 1,
            "files": ["data/reports/qwen_tuning/distill_batch/manifest.json"],
            "accept": ["json.load 能读出 done/target，续跑一个窗口不报错"],
        }
    done = _distill_done(manifest.parent, done)
    if target and done >= target:
        return None

    last: datetime | None = None
    ledger = root / "data/logs/distill_window_runs.jsonl"
    if ledger.exists():
        rows = [ln for ln in ledger.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        if rows:
            try:
                last = datetime.fromisoformat(json.loads(rows[-1])["ts"])
            except (ValueError, KeyError, TypeError):
                last = None
    activity = _last_distill_activity(root, last)
    stale_h = (datetime.now() - activity).total_seconds() / 3600 if activity else 999.0
    if stale_h < 20:
        return None
    return {
        "key": DISTILL_PACE_KEYS["stale"],
        "alt_keys": [DISTILL_PACE_LEGACY_KEY],
        "title": f"蒸馏停滞 {stale_h:.0f}h：补跑一个窗口（{done}/{target}）",
        "priority": 2,
        "files": ["data/reports/qwen_tuning/distill_batch", "data/logs/distill_window_runs.jsonl"],
        "accept": [f"done 从 {done} 增加 ≥100 并落 manifest", "台账新增一行带 done_before/after/added"],
    }


def _d_distill_failures(root: Path) -> dict[str, Any] | None:
    fails = root / "data/reports/qwen_tuning/distill_batch/failures.jsonl"
    if not fails.exists():
        return None
    count = sum(1 for ln in fails.read_text(encoding="utf-8-sig").splitlines() if ln.strip())
    if count < 15:
        return None
    reports = sorted((root / "reports").glob("distill_failures_*.md"))
    if reports:
        age = (datetime.now() - datetime.fromtimestamp(reports[-1].stat().st_mtime)).days
        if age < 7:
            return None
    return {
        "key": "distill-failures",
        "title": f"蒸馏失败样本归因（{count} 条待分析）",
        "priority": 2,
        "files": ["data/reports/qwen_tuning/distill_batch/failures.jsonl"],
        "accept": ["输出 task 类型×错误码分布，至少 3 类死因", "至少一条改进落到 prompt/解析/种子并复测"],
    }


def _d_missing_round_reports(root: Path) -> dict[str, Any] | None:
    runs = sorted((root / "data/reports/qwen_tuning/self_train").glob("run_*"))
    if not runs:
        return None
    rounds_file = runs[-1] / "rounds.jsonl"
    reports = runs[-1] / "reports"
    if not (rounds_file.exists() and reports.exists()):
        return None
    have = {int(p.stem.split("_")[1]) for p in reports.glob("round_*.md") if p.stem.split("_")[1].isdigit()}
    total = sum(1 for line in rounds_file.read_text(encoding="utf-8").splitlines() if line.strip())
    missing = [n for n in range(1, total + 1) if n not in have]
    if not missing:
        return None
    return {
        "key": "round-report-gaps",
        "title": f"补写训练报告缺号：{missing[:8]}{' 等' if len(missing) > 8 else ''}",
        "priority": 1,
        "files": [f"data/reports/qwen_tuning/self_train/{runs[-1].name}/reports"],
        "accept": ["train_archive --backfill 后缺号为 0"],
    }


def _d_untested_module(root: Path) -> dict[str, Any] | None:
    """挑一个"行数够多但完全没有测试文件"的模块补测试，一次只补一个。

    优先级从 3 降到 4：这是唯一能无限产出任务的探测器（每补完一个就换下一个），
    而它产出的全是"补单测"——2026-12-06 的 40 条已完成里 13 条是它，没有一条
    缩短盈利判决距离。留在池子里当兜底，但别让它顶掉 backlog 的目标导向任务。
    """
    mods: list[tuple[int, Path]] = []
    for path in (root / "qwen_tuning").glob("*.py"):
        if path.name == "__init__.py":
            continue
        if (root / "tests" / f"test_{path.stem}.py").exists():
            continue
        lines = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
        if lines >= 120:
            mods.append((lines, path))
    if not mods:
        return None
    lines, path = max(mods)
    return {
        "key": f"untested:{path.name}",
        "title": f"为 qwen_tuning/{path.name} 补单测（{lines} 行、目前无覆盖）",
        "priority": 4,
        "files": [f"qwen_tuning/{path.name}", f"tests/test_{path.stem}.py"],
        "accept": [f"新增 tests/test_{path.stem}.py，覆盖主要纯函数与异常路径", "pytest 全绿且不改被测模块对外行为"],
    }


def _file_set_fingerprint(names: list[str]) -> str:
    """文件集合的稳定指纹：排序后的文件名取 sha1 前 8 位（q-442）。

    为什么不用标题或内容做键：标题里带文件名清单，只差一个文件就变成"新活"，
    导致同一件事每加一个探针就补一条；而探针内容天天在改，按内容算等于永不幂等。
    只用"集合本身"：同一集合 → 同一 key；新增/减少文件 → 换 key，才算另一件事。
    """
    joined = "\n".join(sorted(names))
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:8]


TMP_SCRIPTS_COOLDOWN_DAYS = 1  # 同一文件集合 24h 内只补一次：核查是说明性任务，重复补货没有新信息

# 探针要「活过」这段时间才算留给下一轮的活（q-536）。
# 2026-12-07 实测：13:59 扫到 8 个 tmp_*.py，14:03 认领时 6 个已经被写它的那路删掉了
# （tmp_e/tmp_h/tmp_pm/tmp_probe/tmp_r/tmp_w），核查任务对着空气开工，整路 tick 白干。
# 写完就用、用完就删的探针是常态；只有躺过 10 分钟还在地上的，才是真·遗留物。
TMP_SCRIPTS_MIN_AGE_S = 600


def _d_tmp_scripts(root: Path, min_age_s: int = TMP_SCRIPTS_MIN_AGE_S) -> dict[str, Any] | None:
    now_ts = datetime.now().timestamp()
    tmps: list[str] = []
    for path in root.glob("tmp_*.py"):
        try:
            age_s = now_ts - path.stat().st_mtime
        except OSError:
            continue  # 只 scan 的瞬间被删掉：当作不存在
        if age_s < min_age_s:
            continue
        tmps.append(path.name)
    if not tmps:
        return None
    tmps = sorted(tmps)
    fp = _file_set_fingerprint(tmps)
    return {
        "key": f"tmp-scripts:{fp}",
        "title": f"核查工作区临时脚本归属并提出处置建议（{', '.join(tmps[:4])}）",
        "priority": 4,
        "files": tmps,
        # 逐候选冷却：这条只该 24h 一次，不能跟着全局 7 天走，
        # 也不能像以前那样"新探针一出现就重新补一条"（q-225→q-439→q-448 的循环）。
        "cooldown_days": TMP_SCRIPTS_COOLDOWN_DAYS,
        "accept": ["逐个说明来源与用途，不擅自删除，只给处置建议"],
    }


def _detectors() -> list[Any]:
    # 顺序即优先级顺序：先救服务/异常，再推进主线，最后补测试与整理。
    return [
        _d_daily_review,
        _d_service_down,
        _d_night_log_error,
        _d_open_incidents,
        _d_distill_pace,
        _d_distill_failures,
        _d_missing_round_reports,
        _d_untested_module,
        _d_tmp_scripts,
    ]


def refill_candidates(root: Path = ROOT) -> list[dict[str, Any]]:
    """跑一遍所有探测器，返回候选任务（按优先级顺序）。单个探测器抛异常不拖垮整次补货。"""
    out: list[dict[str, Any]] = []
    for fn in _detectors():
        try:
            cand = fn(root)
        except Exception as exc:  # noqa: BLE001 - 探测器是"尽力而为"，坏一个不该让队列饿死
            print(f"WARN refill {fn.__name__}: {exc}", file=sys.stderr)
            continue
        if cand:
            out.append(cand)
    return out


def _note_skip(skips: list[dict[str, Any]] | None, key: str, title: str, reason: str,
               detail: str, **extra: Any) -> None:
    """记一条「候选被闸挡下」（q-814）。`skips=None` 时什么都不做，老调用方零影响。"""
    if skips is None:
        return
    row = {"key": key, "title": title, "reason": reason, "detail": detail}
    row.update({k: v for k, v in extra.items() if v})
    skips.append(row)


def apply_candidates(
    data: dict[str, Any],
    cands: list[dict[str, Any]],
    max_add: int = REFILL_MAX_ADD,
    cooldown_days: int = REFILL_COOLDOWN_DAYS,
    skips: list[dict[str, Any]] | None = None,
) -> int:
    """把候选写进队列只，返回新增条数。纯函数（只改传入的 dict），方便单测。

    `skips` 传一个空列表时，每个被落库闸挡下的候选会追加一条
    ``{key, title, reason:"queued"|"cooldown", detail, closed_by?, closed_at?}``（q-814）。
    不传就维持原来的「只返回条数」，不逼所有老调用方改签名。
    """
    existing = {(i.get("refill_key") or i["title"]) for i in data["items"] if i.get("status") in {"pending", "in_progress"}}
    added = 0
    for cand in cands:
        if added >= max_add:
            break
        title = cand["title"]
        key = cand.get("key") or title
        # 逐候选冷却（q-442）：探测器可按自己的性质改冷却期（_d_tmp_scripts 是 24h），
        # 缺省仍走全局 7 天；值坏了就退回全局，不让一条坏配置把补货整死。
        cd_raw = cand.get("cooldown_days")
        try:
            cool = cooldown_days if cd_raw is None else max(0, int(cd_raw))
        except (TypeError, ValueError):
            cool = cooldown_days
        if key in existing:
            _note_skip(skips, key, title, "queued", "同 key 已在队列（pending/in_progress）")
            continue
        alt = tuple(str(k) for k in (cand.get("alt_keys") or ()) if k)
        alt_hit = _pending_alt_match(data, key, title, alt) if alt else None
        if alt_hit is not None:
            _note_skip(skips, key, title, "queued", "同题条目仍在队列（老别名键 pending/in_progress）")
            continue
        hit = _closed_match(data, key, cool, title=title, alt_keys=alt)
        if hit is not None:
            _note_skip(skips, key, title, "cooldown",
                       f"closed_at 落在冷却期内（{'refill_key' if hit.get('refill_key') else 'title'}="
                       f"{hit.get('refill_key') or hit.get('title')}）",
                       closed_by=str(hit.get("id") or ""), closed_at=str(hit.get("closed_at") or ""))
            continue
        data["seq"] = int(data.get("seq", 0)) + 1
        item = {
            "id": f"q-{data['seq']:03d}",
            "title": title,
            "refill_key": key,
            "priority": int(cand.get("priority", 4)),
            "files": list(cand.get("files") or []),
            "accept": list(cand.get("accept") or []),
            "status": "pending",
            "created_at": now(),
            "claimed_by": None,
            "claimed_at": None,
            # 候选自带 note 时以它为准（q-467：时点闸「已过点」放行要留痕，
            # 不能又被一句「refill 自动补货」盖掉，否则事后查不出为什么提前发了）。
            "note": str(cand.get("note") or "refill 自动补货"),
            "review": bool(cand.get("review")),
        }
        # 排期必须跟着候选走（q-320）：backlog 里写了 not_before，灌进队列却丢掉，
        # 派工器只看到 pending 就会在时点前喊人（q-196 的 22:20 被 02:45 发出去）。
        if cand.get("not_before"):
            item["not_before"] = str(cand["not_before"])
        data["items"].append(item)
        existing.add(key)
        added += 1
    return added
