"""scripts/ledger_backup_audit.py — 台账 ``.bak-*`` 备份卫生审计（q-534，只读）

为什么需要它：
    ``data/reports/forward_ledger/`` 下的 ``daily_snapshots.json.bak-*`` 是「删行之前的手工备份」，
    留着的唯一目的是证明**曾经存在过什么、后来删了什么**。但备份不是台账：
    它不参与 forward ledger 的读取，也没有任何校验，久了就变成三件说不清的事：

      ① 备份里到底还有几条是现台账没有的？（删掉的证据 vs 已被覆盖的旧壳）
      ② 文件名上的时间戳是真的写入时刻吗？（实测两份备份的 mtime 都比文件名早 10~42 分钟，
         若不核对，按名字排序就会把「晚起的名字」当成「更新的备份」）
      ③ 备份行能不能当证据用？（旧 schema 的行重算哈希天然不自洽，既不是篡改也不是可用样本）

    这三件事决定了「保留 / 归档」：**有独有行的必须留（删了就再没有第二个副本），
    全被现台账覆盖的才可以归档**。脚本只做判断和给建议，绝不移动、删除、重写任何文件。

判据（全部只读）：
    - 行身份 = ``(trade_date, run_id, content_hash)``；三项全同才算同一行。
    - 差集四分类：
        unchanged  备份行三项全同
        removed    备份有、现台账无（且现台账没有同 trade_date+run_id 的行）→ 已删行
        added      现台账有、备份无（且备份没有同 trade_date+run_id 的行）→ 备份之后新增
        rewritten  同 trade_date+run_id、哈希不同 → 同一行被改过（重算/回填/迁移）
    - 哈希自洽：用 ``pipeline.forward_ledger._hash_body/_content_hash`` 重算。
        不一致但缺哈希正文字段 → ``legacy_schema``（旧 schema 行，预期现象，不是篡改）
        不一致且字段齐全       → ``mismatch``（真问题，进 review）
    - 命名时间：``.bak-YYYYMMDD_HHMM[SS][_tag]`` 与文件 mtime 比，默认容差 120s。
    - sidecar（q-571）：``<bak>.sha256`` 是 ``scripts/ledger_backup.py`` 落盘时同步写的两行自证
      （``sha256=<64 hex>`` + ``records=<int>``）。以前只把它列进"跳过清单"，等于把唯一能离线
      证明「这份备份自写出后没被动过」的证据扔掉——目录里没有 sidecar 时，谁改了备份都看不出来。
      现在逐份交叉核验：
        verified          记录哈希 == 实际字节哈希；记录了 records 则一并比行数
        hash_mismatch     哈希不符 → 备份写出后被改过/被覆盖 → review（证据本身不可信）
        records_mismatch  哈希一致但 records 不符 → sidecar 记账写错 → review
        malformed         sidecar 读不出 64 位哈希 → 无法自证 → review
        missing           备份没有 sidecar（历史手工备份）→ 不单独判 review，但计数并写明"不可自证"
      孤儿 sidecar（``<bak>.sha256`` 在、对应 ``.bak`` 不在）单列一栏并置 review：备份消失了要有人答。

建议（verdict）：
    keep     备份含现台账没有的行 → 保留（唯一副本）；若同时缺字段/哈希不自洽，注明「不可验证」
    archive  备份每一行都能在现台账里找到（或为空）→ 可归档；本脚本不执行归档
    review   JSON 读不出、行结构坏了、同文件内身份重复、哈希 mismatch → 先人看

用法（用仓库 .venv，脚本依赖 pipeline 的哈希实现）：
    .venv/Scripts/python.exe scripts/ledger_backup_audit.py
    .venv/Scripts/python.exe scripts/ledger_backup_audit.py --json
    .venv/Scripts/python.exe scripts/ledger_backup_audit.py --no-integrity   # 不导入 pipeline
退出码：0 全部可解释｜2 有需要人看的备份（review）或孤儿 sidecar、台账读不出
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
LEDGER_DIR = ROOT / "data" / "reports" / "forward_ledger"
LEDGER_NAME = "daily_snapshots.json"
NAME_RE = re.compile(r"\.bak-(?P<ymd>\d{8})_(?P<hm>\d{4})(?P<sec>\d{2})?(?:_(?P<tag>[A-Za-z0-9_-]+))?$")
#: ``scripts/ledger_backup.py`` 写的 sidecar 名为 ``<bak>.sha256``，前缀同样含 ``.bak-``，
#: 会被 ``*.bak-*`` 通配一并捞进来（它是文本不是 JSON → 判 review → 退出码 2 假警报）。
#: sidecar 不是备份：按后缀排除，并单独计数留痕（别让它变成「看不见的噪声」）。
SIDECAR_SUFFIX = ".sha256"
#: sidecar 里的哈希必须是完整 64 位十六进制；截断/占位符（``deadbeef``）按 malformed，不给"大致对上"的余地
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# 进哈希正文的必备字段（与 _hash_body 的固定键一致；predicted_cost/neutral 是可选键，不算缺）
HASH_BODY_KEYS = (
    "trade_date", "source_archive", "input_summary", "predictions", "amv_timing",
    "factor_snapshot_version", "data_cutoff", "model_fingerprint",
)

Row = dict


def identity(rec: Row) -> tuple:
    return (rec.get("trade_date"), rec.get("run_id"), rec.get("content_hash"))


def key2(rec: Row) -> tuple:
    """不含哈希的身份，用来识别「同 run_id 改哈希」。"""
    return (rec.get("trade_date"), rec.get("run_id"))


def load_records(path: Path) -> tuple[list[Row], str]:
    """返回 (records, error)；只读打开。error 非空表示结构不可用。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], "missing"
    except Exception as exc:  # noqa: BLE001 — 读不出就是读不出，按不可用处理
        return [], f"unreadable: {type(exc).__name__}"
    if isinstance(payload, list):
        recs = payload
    elif isinstance(payload, dict):
        recs = payload.get("records")
    else:
        return [], "unreadable: not an object/array"
    if not isinstance(recs, list):
        return [], "unreadable: records is not a list"
    bad = [r for r in recs if not isinstance(r, dict)]
    if bad:
        return [], f"malformed: {len(bad)} non-object rows"
    return recs, ""


def file_sha(path: Path, n: int = 16) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:n]


def file_sha_full(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sidecar(path: Path) -> tuple[dict, str]:
    """解析 ``<bak>.sha256``：只认 ``key=value`` 行（``#`` 与空行忽略，未知键忽略）。

    返回 ({"sha256": str|None, "records": int|None}, error)；error 非空 = 内容不足以下判断。
    为什么要求 64 位全哈希：截断/占位符（``deadbeef``）能"看着像校验"却挡不住任何改动。
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"sha256": None, "records": None}, "missing"
    except OSError as exc:
        return {"sha256": None, "records": None}, f"unreadable: {type(exc).__name__}"
    out: dict = {"sha256": None, "records": None}
    errs: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue  # 无 key=value 的行不可能携带哈希，忽略（整份无哈希时下面会判缺 sha256）
        key, val = (s.strip() for s in line.split("=", 1))
        if key == "sha256":
            if SHA256_RE.match(val.lower()):
                out["sha256"] = val.lower()
            else:
                errs.append(f"sha256 不是 64 位十六进制（{val[:16]!r}）")
        elif key == "records":
            try:
                out["records"] = int(val)
            except ValueError:
                errs.append(f"records 不是整数（{val[:16]!r}）")
        # 其余键忽略：sidecar 多写字段不该让审计整体失败
    if out["sha256"] is None and not errs:
        errs.append("缺 sha256 行")
    return out, "; ".join(errs)


@dataclass
class SidecarCheck:
    """一份备份的 sidecar 核验结果。state 见模块 docstring。"""
    name: str
    state: str
    recorded_sha256: str | None = None
    actual_sha256: str | None = None
    recorded_records: int | None = None
    actual_records: int | None = None
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "state": self.state,
            "recorded_sha256": self.recorded_sha256,
            "actual_sha256": self.actual_sha256,
            "recorded_records": self.recorded_records,
            "actual_records": self.actual_records,
            "error": self.error,
        }

    def brief(self) -> str:
        """一行文本：状态 + 两边的哈希/记录数（只在有值时才写）。"""
        if self.state == "missing":
            return "missing（无 " + SIDECAR_SUFFIX + " → 不可离线自证）"
        if self.state in ("malformed", "unreadable"):
            return f"{self.state}（{self.error or '内容不可用'}）"
        rec = (self.recorded_sha256 or "")[:16]
        act = (self.actual_sha256 or "")[:16]
        nums = ""
        if self.recorded_records is not None or self.actual_records is not None:
            nums = f"｜records {self.recorded_records} vs 实际 {self.actual_records}"
        if self.state == "verified":
            return f"verified（sha256 {act}… 一致{nums}）"
        return f"{self.state}（记录 {rec}… vs 实际 {act}…{nums}）"


def check_sidecar(bak: Path, actual_sha256: str, actual_records: int | None) -> SidecarCheck:
    """拿 ``<bak>.sha256`` 的记录哈希/行数与备份实际字节交叉核验。

    行数比对只在 JSON 可解析时做（actual_records=None 表示这份备份的 records 数读不出，
    此时哈希仍能判，不因解析失败丢掉 sidecar 这一层证据）。
    """
    side = bak.with_name(bak.name + SIDECAR_SUFFIX)
    if not side.is_file():
        return SidecarCheck(name=side.name, state="missing",
                            actual_sha256=actual_sha256, actual_records=actual_records)
    parsed, err = read_sidecar(side)
    if err:
        return SidecarCheck(name=side.name, state="malformed",
                            recorded_sha256=parsed.get("sha256"),
                            actual_sha256=actual_sha256,
                            recorded_records=parsed.get("records"),
                            actual_records=actual_records, error=err)
    base = dict(name=side.name, recorded_sha256=parsed["sha256"], actual_sha256=actual_sha256,
                recorded_records=parsed["records"], actual_records=actual_records)
    if parsed["sha256"] != actual_sha256:
        return SidecarCheck(state="hash_mismatch", **base)
    if parsed["records"] is not None and actual_records is not None \
            and parsed["records"] != actual_records:
        return SidecarCheck(state="records_mismatch", **base)
    return SidecarCheck(state="verified", **base)


def parse_name_time(name: str) -> datetime | None:
    m = NAME_RE.search(name)
    if not m:
        return None
    stamp = m.group("ymd") + m.group("hm") + (m.group("sec") or "00")
    try:
        return datetime.strptime(stamp, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def name_vs_mtime(name: str, mtime: datetime, tol_seconds: int = 120) -> tuple[str, float | None]:
    """返回 (状态, 名称时间−mtime 秒数)。状态：match / name_ahead / name_behind / unanchored。"""
    nt = parse_name_time(name)
    if nt is None:
        return "unanchored", None
    delta = (nt - mtime).total_seconds()
    if abs(delta) <= tol_seconds:
        return "match", delta
    return ("name_ahead" if delta > 0 else "name_behind"), delta


_HASH_TOOLS: tuple | None = None


def hash_tools(enable: bool = True):
    """延迟导入 pipeline 的哈希实现；导入失败（缺 pandas 等）返回 None，审计继续。"""
    global _HASH_TOOLS
    if not enable:
        return None
    if _HASH_TOOLS is None:
        try:
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))  # 直接用 scripts/ 作 cwd 时 pipeline 也在仓库根
            from pipeline.forward_ledger import _content_hash, _hash_body  # noqa: PLC0415

            _HASH_TOOLS = (_hash_body, _content_hash)
        except Exception:  # noqa: BLE001 — 环境缺依赖不该让审计整体失败
            _HASH_TOOLS = ()
    return _HASH_TOOLS or None


def hash_state(rec: Row, tools) -> str:
    """ok｜mismatch｜legacy_schema｜no_hash｜skipped｜unrecomputable"""
    stored = rec.get("content_hash")
    if not stored:
        return "no_hash"
    if tools is None:
        return "skipped"
    body_fn, hash_fn = tools
    try:
        actual = hash_fn(body_fn(rec))
    except Exception:  # noqa: BLE001
        return "unrecomputable"
    if actual == stored:
        return "ok"
    missing = [k for k in HASH_BODY_KEYS if k not in rec]
    return "legacy_schema" if missing else "mismatch"


def miswrite_reasons(rec: Row) -> list[str]:
    """删掉的那行像不像「误写」：状态不是 ok、或名单为空。backfill=1 本身合法，不作判据。"""
    reasons = []
    status = rec.get("predictions_status")
    if status not in (None, "ok"):
        reasons.append(f"predictions_status={status}")
    preds = rec.get("predictions") or {}
    if isinstance(preds, dict):
        c = preds.get("consensus") or []
        if preds.get("consensus_count") == 0 or not c:
            reasons.append("consensus=空")
    if rec.get("source_archive") is None:
        reasons.append("source_archive=空")
    return reasons


def _dup_identities(recs: list[Row]) -> list[tuple]:
    seen, dups = set(), []
    for r in recs:
        ident = identity(r)
        if ident in seen:
            dups.append(ident)
        seen.add(ident)
    return dups


@dataclass
class Diff:
    unchanged: int = 0
    added: list[Row] = field(default_factory=list)
    removed: list[Row] = field(default_factory=list)
    rewritten: list[tuple[Row, Row]] = field(default_factory=list)
    dup_backup: list[tuple] = field(default_factory=list)
    dup_current: list[tuple] = field(default_factory=list)


def diff_records(current: list[Row], backup: list[Row]) -> Diff:
    d = Diff()
    cur_ids = {identity(r) for r in current}
    cur_k2 = {key2(r): r for r in current}
    bak_ids = {identity(r) for r in backup}
    bak_k2 = {key2(r): r for r in backup}
    d.dup_backup = _dup_identities(backup)
    d.dup_current = _dup_identities(current)

    for r in backup:
        if identity(r) in cur_ids:
            d.unchanged += 1
        elif key2(r) in cur_k2:
            d.rewritten.append((r, cur_k2[key2(r)]))
        else:
            d.removed.append(r)
    for r in current:
        if identity(r) in bak_ids:
            continue
        if key2(r) in bak_k2:
            continue  # 已在 rewritten 里成对记过
        d.added.append(r)
    return d


@dataclass
class BackupAudit:
    name: str
    path: str
    records: int
    bytes: int
    mtime: str
    name_time_state: str
    name_delta_seconds: float | None
    error: str
    diff: Diff
    hash_states: dict[str, int]
    miswrites: list[tuple[Row, list[str]]]
    sidecar: SidecarCheck
    verdict: str
    reasons: list[str]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "path": self.path,
            "records": self.records,
            "bytes": self.bytes,
            "mtime": self.mtime,
            "name_time_state": self.name_time_state,
            "name_delta_seconds": self.name_delta_seconds,
            "error": self.error,
            "unchanged": self.diff.unchanged,
            "added_in_current": len(self.diff.added),
            "removed_from_current": len(self.diff.removed),
            "rewritten": len(self.diff.rewritten),
            "dup_backup": len(self.diff.dup_backup),
            "hash_states": self.hash_states,
            "miswrites": [
                {"trade_date": r.get("trade_date"), "run_id": r.get("run_id"),
                 "content_hash": r.get("content_hash"), "why": why}
                for r, why in self.miswrites
            ],
            "sidecar": self.sidecar.to_dict(),
            "verdict": self.verdict,
            "reasons": self.reasons,
        }


def audit_one(path: Path, current: list[Row], tol_seconds: int, tools) -> BackupAudit:
    recs, error = load_records(path)
    st = path.stat()
    mtime = datetime.fromtimestamp(st.st_mtime)
    state, delta = name_vs_mtime(path.name, mtime, tol_seconds)
    # sidecar 用完整 64 位哈希与整份字节比；行数只在 JSON 可解析时才有意义
    side = check_sidecar(path, file_sha_full(path), None if error else len(recs))

    states: dict[str, int] = {}
    for r in recs:
        s = hash_state(r, tools)
        states[s] = states.get(s, 0) + 1

    d = diff_records(current, recs)
    miswrites = []
    for r in d.removed:
        why = miswrite_reasons(r)
        if why:
            miswrites.append((r, why))

    reasons: list[str] = []
    try:
        shown = str(path.relative_to(ROOT))
    except ValueError:  # 测试用临时目录，不在仓库内
        shown = str(path)
    if error:
        verdict = "review"
        reasons.append(f"结构不可用：{error}")
    elif side.state == "hash_mismatch":
        verdict = "review"
        reasons.append(
            f"备份字节与 sidecar 记录不符（写出后被改过或被覆盖）：记录 {side.recorded_sha256[:16]}… "
            f"vs 实际 {side.actual_sha256[:16]}…"
        )
    elif side.state == "malformed":
        verdict = "review"
        reasons.append(f"sidecar 读不出有效哈希（{side.error}）→ 这份备份无法离线自证")
    elif side.state == "records_mismatch":
        verdict = "review"
        reasons.append(
            f"sidecar 记 records={side.recorded_records} 而实际 {side.actual_records} 行"
            "（哈希一致但计数不符，sidecar 记账写错）"
        )
    elif d.dup_backup:
        verdict = "review"
        reasons.append(f"备份内身份重复 {len(d.dup_backup)} 组（同一行出现多次）")
    elif states.get("mismatch"):
        verdict = "review"
        reasons.append(f"哈希不自洽且字段齐全 {states['mismatch']} 行 → 可能被改过")
    elif d.removed:
        verdict = "keep"
        reasons.append(
            f"含现台账没有的独有行 {len(d.removed)} 条（删了就再没有第二个副本）"
        )
        if miswrites:
            reasons.append(f"其中 {len(miswrites)} 条形如误写/降级记录，是删行留痕的唯一证据")
        if states.get("legacy_schema"):
            reasons.append(
                f"{states['legacy_schema']} 行属旧 schema（缺哈希正文字段），重算哈希不自洽是预期，"
                "保留但不可当可验证样本"
            )
    elif d.rewritten:
        verdict = "review"
        reasons.append(
            f"同 run_id 的行内容被改 {len(d.rewritten)} 行（备份留着旧内容）："
            "无法自动判定是 schema 迁移还是静默改写，需人看一眼"
        )
    else:
        verdict = "archive"
        if recs:
            reasons.append(
                f"每一行都能在现台账找到（unchanged {d.unchanged}"
                + (f"、rewritten {len(d.rewritten)}" if d.rewritten else "")
                + "），没有独有证据 → 可归档"
            )
        else:
            reasons.append("空备份（0 行），无任何记录可留 → 可归档（顺带核查是谁写出的空壳）")

    if state != "match":
        if state == "unanchored":
            reasons.append("文件名无时间戳，无法核对新鲜度 → 归档时须按 mtime 记录")
            if verdict == "archive":
                verdict = "review"
        else:
            reasons.append(
                f"文件名时间与 mtime 差 {delta:+.0f}s（{state}）→ 名字不可当写入时刻，按 mtime 排序"
            )

    # sidecar 这一层不管判成 keep/archive/review 都要说明白：verify 过了是可用的自证，
    # 没 sidecar 就是"内容看着对，但改没改过只有天知道"——这句不写，读者会把两者当成一回事。
    if side.state == "verified":
        reasons.append("sidecar 核验通过（sha256 与实际字节一致，records 相符）")
    elif side.state == "missing":
        reasons.append(
            "无 .sha256 sidecar → 这份备份不能离线自证未被改动（历史手工备份；新建备份起才带 sidecar）"
        )
    return BackupAudit(
        name=path.name, path=shown,
        records=len(recs), bytes=st.st_size, mtime=mtime.isoformat(timespec="seconds"),
        name_time_state=state, name_delta_seconds=delta, error=error, diff=d,
        hash_states=states, miswrites=miswrites, sidecar=side,
        verdict=verdict, reasons=reasons,
    )


def other_bak_files(base: Path, exclude_dir: Path) -> list[dict]:
    """范围外 .bak* 只列清单，不评估、不动（跳过 .git/.venv/台账目录）。"""
    skip = {".git", ".venv", "__pycache__"}
    exclude = exclude_dir.resolve()
    out = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in skip]
        if Path(dirpath).resolve() == exclude:
            continue
        for fn in filenames:
            if ".bak" not in fn:
                continue
            p = Path(dirpath) / fn
            try:
                st = p.stat()
            except OSError:
                continue
            out.append({
                "path": p.relative_to(base).as_posix(),
                "bytes": st.st_size,
                "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            })
    return sorted(out, key=lambda o: o["path"])


def orphan_sidecars(found: list[Path], consumed: set[str]) -> list[dict]:
    """``<bak>.sha256`` 在、对应 ``.bak`` 不在 → 单列。备份消失了，要么被删（违规），
    要么被改名/挪走（则这份自证指向的字节已无从核对）——两种都得有人看一眼。"""
    out = []
    for p in found:
        if p.name in consumed:
            continue
        parsed, err = read_sidecar(p)
        try:
            st = p.stat()
            mtime = datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
            size = st.st_size
        except OSError:
            mtime, size = "", 0
        out.append({
            "name": p.name,
            "expected_bak": p.name[: -len(SIDECAR_SUFFIX)],
            "recorded_sha256": parsed.get("sha256"),
            "recorded_records": parsed.get("records"),
            "error": err,
            "bytes": size,
            "mtime": mtime,
        })
    return sorted(out, key=lambda o: o["name"])


def sidecar_summary(backups: list[BackupAudit], orphans: list[dict]) -> dict:
    """按状态分桶；缺 sidecar 的按备份名列出（否则"哪些不可自证"永远没人知道）。"""
    buckets: dict[str, list[str]] = {
        "verified": [], "hash_mismatch": [], "records_mismatch": [],
        "malformed": [], "missing": [],
    }
    for b in backups:
        key = b.sidecar.state if b.sidecar.state in buckets else "malformed"
        buckets[key].append(b.name)
    return {
        "counts": {k: len(v) for k, v in buckets.items()} | {"orphan": len(orphans)},
        "verified": buckets["verified"],
        "hash_mismatch": buckets["hash_mismatch"],
        "records_mismatch": buckets["records_mismatch"],
        "malformed": buckets["malformed"],
        "missing": buckets["missing"],
        "orphan": orphans,
    }


def run(ledger_dir: Path, tol_seconds: int, integrity: bool, scan_other: bool) -> dict:
    ledger = ledger_dir / LEDGER_NAME
    current, ledger_error = load_records(ledger)
    tools = hash_tools(integrity)
    backups: list[BackupAudit] = []
    sidecars = sorted(
        p for p in ledger_dir.iterdir()
        if p.is_file() and p.name.endswith(SIDECAR_SUFFIX)
    ) if ledger_dir.is_dir() else []
    consumed: set[str] = set()
    for p in sorted(ledger_dir.glob("*.bak-*")):
        if not p.is_file() or p.name.endswith(SIDECAR_SUFFIX):
            continue  # sidecar 不是备份：不送进差集/命名审计，改由 check_sidecar + 孤儿清点处理
        consumed.add(p.name + SIDECAR_SUFFIX)
        backups.append(audit_one(p, current, tol_seconds, tools))

    orphans = orphan_sidecars(sidecars, consumed)
    side = sidecar_summary(backups, orphans)
    review = [b for b in backups if b.verdict == "review"]
    exit_code = 2 if (review or ledger_error or orphans) else 0
    try:
        ledger_display = str(ledger.relative_to(ROOT))
    except ValueError:
        ledger_display = str(ledger)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ledger": {
            "path": ledger_display,
            "records": len(current),
            "sha256_16": file_sha(ledger) if ledger.exists() else "",
            "mtime": datetime.fromtimestamp(ledger.stat().st_mtime).isoformat(timespec="seconds")
            if ledger.exists() else "",
            "error": ledger_error,
        },
        "integrity_checked": tools is not None,
        "tolerance_seconds": tol_seconds,
        "backups": [b.to_dict() for b in backups],
        "sidecars": side,
        "other_bak": other_bak_files(ledger_dir.parent.parent.parent, ledger_dir) if scan_other else [],
        "exit_code": exit_code,
    }


def render_text(result: dict) -> str:
    lg = result["ledger"]
    lines = [
        f"台账备份卫生审计（只读）｜{lg['path']}",
        f"现台账 {lg['records']} 行｜sha256[:16]={lg['sha256_16']}｜mtime {lg['mtime']}"
        + (f"｜读取失败 {lg['error']}" if lg["error"] else ""),
        f"哈希重算：{'已启用（pipeline.forward_ledger）' if result['integrity_checked'] else '跳过'}",
        "",
    ]
    for b in result["backups"]:
        lines.append(f"== {b['name']}｜{b['records']} 行｜{b['bytes']}B｜mtime {b['mtime']}")
        lines.append(
            f"   差集：unchanged {b['unchanged']}｜removed {b['removed_from_current']}"
            f"｜added {b['added_in_current']}｜rewritten {b['rewritten']}｜dup {b['dup_backup']}"
        )
        lines.append(f"   哈希：{b['hash_states']}")
        lines.append(f"   命名：{b['name_time_state']}"
                     + (f"（差 {b['name_delta_seconds']:+.0f}s）" if b['name_delta_seconds'] is not None else ""))
        sc = b["sidecar"]
        nums = ""
        if sc["recorded_records"] is not None or sc["actual_records"] is not None:
            nums = f"｜records {sc['recorded_records']} vs 实际 {sc['actual_records']}"
        if sc["state"] == "missing":
            lines.append(f"   sidecar：missing（{sc['name']} 不存在 → 不可离线自证）")
        elif sc["state"] == "malformed":
            lines.append(f"   sidecar：malformed（{sc['name']}｜{sc['error'] or '内容不可用'}）→ 无法自证")
        elif sc["state"] == "verified":
            lines.append(
                f"   sidecar：verified（{sc['name']}｜sha256 {(sc['actual_sha256'] or '')[:16]}… 一致{nums}）"
            )
        else:
            lines.append(
                f"   sidecar：{sc['state']}（{sc['name']}｜记录 {(sc['recorded_sha256'] or '')[:16]}… "
                f"vs 实际 {(sc['actual_sha256'] or '')[:16]}…{nums}）"
            )
        for m in b["miswrites"]:
            lines.append(f"   误写形态：{m['trade_date']}｜{m['run_id']}｜{'/'.join(m['why'])}")
        lines.append(f"   建议：{b['verdict']}")
        for r in b["reasons"]:
            lines.append(f"     - {r}")
        lines.append("")
    sc = result["sidecars"]
    counts = sc["counts"]
    lines.append(
        "sidecar 小结：verified {verified}｜missing {missing}｜hash_mismatch {hash_mismatch}"
        "｜records_mismatch {records_mismatch}｜malformed {malformed}｜孤儿 {orphan}".format(**counts)
    )
    if counts["missing"]:
        lines.append("  无 sidecar（不可自证，需人工确认来源）：" + "、".join(sc["missing"]))
    if counts["hash_mismatch"]:
        lines.append("  哈希不符（备份写出后被改过）：" + "、".join(sc["hash_mismatch"]))
    if counts["records_mismatch"]:
        lines.append("  行数不符（sidecar 记账写错）：" + "、".join(sc["records_mismatch"]))
    if counts["malformed"]:
        lines.append("  sidecar 读不出：" + "、".join(sc["malformed"]))
    lines.append("")
    if sc["orphan"]:
        lines.append(f"孤儿 sidecar（对应 .bak 已不存在，{len(sc['orphan'])} 个）：")
        for o in sc["orphan"]:
            lines.append(
                f"  {o['name']}｜记 sha256={(o['recorded_sha256'] or '无')[:16]}…"
                f"｜records {o['recorded_records']}｜{o['bytes']}B｜mtime {o['mtime']}"
                + (f"｜{o['error']}" if o["error"] else "")
            )
        lines.append("")
    if result["other_bak"]:
        lines.append("范围外 .bak*（只列清单，未评估）：")
        for o in result["other_bak"]:
            lines.append(f"  {o['path']}｜{o['bytes']}B｜mtime {o['mtime']}")
        lines.append("")
    lines.append(f"退出码 {result['exit_code']}（0=全部可解释｜2=有人要看：review 备份／孤儿 sidecar／台账读不出）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="台账 .bak-* 备份只读卫生审计")
    ap.add_argument("--ledger-dir", type=Path, default=LEDGER_DIR)
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--out", type=Path, default=None, help="把 JSON 写到文件（禁止指向台账本身）")
    ap.add_argument("--tol-seconds", type=int, default=120, help="文件名时间与 mtime 的容差")
    ap.add_argument("--no-integrity", action="store_true", help="不导入 pipeline 重算哈希")
    ap.add_argument("--no-scan-other", action="store_true", help="不扫范围外 .bak*")
    args = ap.parse_args(argv)

    result = run(args.ledger_dir, args.tol_seconds, not args.no_integrity, not args.no_scan_other)
    text = render_text(result)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else text)

    if args.out:
        target = args.out.resolve()
        ledger = (args.ledger_dir / LEDGER_NAME).resolve()
        if target == ledger or target.parent == args.ledger_dir.resolve():
            print(f"拒绝写出：{target} 在台账目录内（只读红线）", file=sys.stderr)
            return 2
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON 快照已写：{args.out}", file=sys.stderr)
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
