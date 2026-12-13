#!/usr/bin/env python
"""每日 22:00 的「待你拍板」汇报（用户 2026-12-07 要求）。

只做三件事：
1. 从 `data/decisions/ledger.jsonl` 取 A 类未决（需要用户拍板的），连选项、代价、证据、
   挂了几天一起摆出来——不重复解释背景，只给「选哪个、代价是什么、缺什么证据」；
2. 落一份 `reports/decision_digest_YYYY-MM-DD.md`，同内容推给用户（--push 走微信）；
3. 写 journal 留痕，并把「待你 n｜最久 d 天」打进 stdout，供计划任务日志核对。

口径只有一份：全部数字来自 `decision_ledger.tally()`，本脚本不自己数。
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from datetime import datetime
from pathlib import Path

OPS = Path(__file__).resolve().parent
ROOT = OPS.parent
sys.path.insert(0, str(OPS))
from paths import get as paths_get  # noqa: E402

WECHAT_DIR = Path(paths_get("wechat_dir"))
PY = ROOT / ".venv" / "Scripts" / "python.exe"

_PROC_MOD = None


def _proc():
    """按文件路径加载同目录 proc.py（隐藏窗口统一助手，见 ops/proc.py）。"""
    global _PROC_MOD
    if _PROC_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ops_proc", OPS / "proc.py")
        _PROC_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PROC_MOD)
    return _PROC_MOD


def _dl():
    spec = importlib.util.spec_from_file_location("ops_decision_ledger", OPS / "decision_ledger.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ops_decision_ledger"] = mod
    spec.loader.exec_module(mod)
    return mod


def _age_days(ts: str, now: datetime) -> float:
    try:
        return (now - datetime.fromisoformat(str(ts))).total_seconds() / 86400.0
    except (ValueError, TypeError):
        return 0.0


def _fmt_opt(opt: dict) -> str:
    label = str(opt.get("label") or opt.get("name") or "?").strip()
    bits = [label]
    for key, tag in (("cost", "代价"), ("benefit", "收益"), ("risk", "风险")):
        val = str(opt.get(key) or "").strip()
        if val:
            bits.append(f"{tag}：{val}")
    return "｜".join(bits)


def build(dl, now: datetime | None = None) -> tuple[str, dict]:
    now = now or datetime.now()
    tally = dl.tally(now=now)
    recs = dl.load_records()
    open_a = [r for r in recs
              if str(r.get("cls") or "").upper() == "A" and str(r.get("status") or "") == "open"]
    open_a.sort(key=lambda r: str(r.get("ts") or ""))

    lines = [f"# 待你拍板｜{now.strftime('%Y-%m-%d %H:%M')}", ""]
    lines.append(f"待你 **{len(open_a)}** 条（台账 tally：{dl.tally_line()}）")
    lines.append("")
    if not open_a:
        lines.append("今天没有需要你拍板的事。B 类我按规矩自己拍了，记录在 `reports/decisions_log.md`。")
    for i, rec in enumerate(open_a, 1):
        age = _age_days(str(rec.get("ts") or ""), now)
        lines.append(f"## {i}. {rec.get('title') or '(无标题)'}")
        lines.append("")
        lines.append(f"- 登记：{rec.get('ts')}｜已挂 {age:.1f} 天｜来源 tick {rec.get('tick') or '-'}"
                     f"｜id `{rec.get('id')}`")
        if rec.get("why"):
            lines.append(f"- 为什么要你定：{rec.get('why')}")
        opts = rec.get("options") or []
        if opts:
            lines.append("- 选项：")
            for j, opt in enumerate(opts, 1):
                if isinstance(opt, dict):
                    lines.append(f"  {j}) {_fmt_opt(opt)}")
                else:
                    lines.append(f"  {j}) {opt}")
        if rec.get("evidence"):
            lines.append(f"- 现有证据：{rec.get('evidence')}")
        if rec.get("deadline"):
            lines.append(f"- 建议不晚于：{rec.get('deadline')}")
        lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("回一句就行：编号 + 选哪个（或「先不动」）。A 类我不会自己闭合。")
    return "\n".join(lines), tally


def push(text: str) -> tuple[bool, str]:
    """推到微信；失败就把正文写进 outbox（现有 doubao_sync.py 的既有行为）。"""
    script = WECHAT_DIR / "doubao_sync.py"
    if not script.exists():
        return False, f"缺 {script}"
    if not PY.exists():
        return False, f"缺 {PY}"
    try:
        proc = _proc().run(
            [str(PY), str(script), "push", "--text", text],
            cwd=str(WECHAT_DIR), capture_output=True, text=True, timeout=120,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"调用失败 {exc}"
    tail = (proc.stdout or proc.stderr or "").strip().splitlines()
    return proc.returncode == 0, (tail[-1][:200] if tail else f"rc={proc.returncode}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="22:00 待拍板汇报")
    ap.add_argument("--push", action="store_true", help="同时推微信（失败落 outbox）")
    ap.add_argument("--date", default=None, help="覆盖日期（YYYY-MM-DD），默认今天")
    args = ap.parse_args(argv)

    dl = _dl()
    now = datetime.now()
    if args.date:
        now = datetime.fromisoformat(f"{args.date}T22:00:00")
    body, tally = build(dl, now)

    out = ROOT / "reports" / f"decision_digest_{now.strftime('%Y-%m-%d')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body + "\n", encoding="utf-8")

    line = dl.tally_line()
    print(f"{line}｜报告 {out}")
    for rec in [r for r in dl.load_records()
                if str(r.get("cls") or "").upper() == "A" and str(r.get("status") or "") == "open"]:
        print(f"  - {rec.get('id')} {rec.get('title')}")

    if args.push:
        ok, msg = push(body)
        print(f"PUSH {'ok' if ok else 'fallback'}｜{msg}")

    try:
        j = importlib.util.spec_from_file_location("ops_journal_for_digest", OPS / "journal.py")
        mod = importlib.util.module_from_spec(j)
        j.loader.exec_module(mod)
        mod.log("digest", f"22:00 待拍板汇报｜{line}｜{out.name}", "", actor_id="decision_digest")
    except Exception as exc:  # noqa: BLE001 —— 留痕失败不许影响汇报
        print(f"journal 留痕失败：{exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
