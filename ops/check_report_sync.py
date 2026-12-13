"""ops/check_report_sync.py — reports/ 下 md/json 成对报告的只读同步巡检（q-315）

三档数字（0 / 16bp / 现状 13.615bp，旧乘子 27.2）在 md 与 json 里各写一遍，
最容易出事的是「json 重跑过、md 没跟上」：数字互相矛盾，而看报告的人不会去开 json。
这份巡检只读，不改任何报告，输出三类偏差：

1. **run_at 漂移**：json 里 `meta.run_at` 与 md / json 的 fs mtime 差超过阈值（默认 30 分钟）；
2. **成本口径缺键**：报告里出现 bp 口径、但 json 缺 13.615 或 27.2（三档数字写不全）；
3. **点估计对不上**：json 的叶子数值按 2 位小数在 md 里找不到（只当 WARN，md 允许只写部分档）。

退出码（可直接接 watchdog）：
    0 = 健康；1 = 有漂移（FAIL 级）；2 = 扫描本身失败（读不到 reports/）。
用法：
    python ops/check_report_sync.py [--dir reports] [--drift-min 30] [--json]
    python ops/check_report_sync.py --write-baseline     # 一次性登记 md-only 历史豁免
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
CURRENT_BP = 13.615
LEGACY_BP = 27.2
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
# md-only 守卫（q-370）：只写 md、没有同名 json 的报告以前完全绕过巡检，
# 成本口径写错也没人发现。这里认三种成本词；命中就得写全两档，或显式声明旧口径。
COST_WORD_RE = re.compile(r"(?i)\bbp\b|成本|滑点")
LEGACY_NOTE = "legacy_cost_note"
# md-only 历史基线（q-378）：巡检上线时已经存在、且缺键的 49 份 md 登记豁免。
# 只豁免「登记过名字的那几份」，新增缺键 md 一律照报 WARN——
# 否则每次新报告写漏一档口径都靠人记得来登记，闸门等于没有。
DEFAULT_BASELINE = ROOT / "data" / "logs" / "report_cost_baseline.json"
BASELINE_NOTE = ("q-370/q-378：巡检上线时已存在的 md-only 缺键报告登记豁免；"
                 "新增缺键 md 仍要 WARN，不得在这里批量洗白")


def load_baseline(path: Path | str = DEFAULT_BASELINE) -> tuple[set[str], str]:
    """读豁免名单；读不到/坏掉返回空集（宁可多报 WARN，不可静默放行）。"""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except OSError:
        return set(), f"基线不存在（{p.name}）：全部 md-only 缺键按新增计"
    except ValueError as exc:
        return set(), f"基线解析失败（{str(exc)[:60]}）：全部按新增计"
    names = data.get("exempt") if isinstance(data, dict) else None
    if not isinstance(names, list):
        return set(), "基线缺 exempt 列表：全部按新增计"
    return {str(n) for n in names if str(n).strip()}, ""


def write_baseline(names: list[str], path: Path | str = DEFAULT_BASELINE,
                   now: str | None = None) -> Path:
    """把当前 md-only 缺键清单登记成豁免名单（只写这一份 json，不碰历史报告）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": now or datetime.now().astimezone().isoformat(timespec="seconds"),
               "note": BASELINE_NOTE,
               "count": len(names),
               "exempt": sorted(set(names))}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return p


def _leaf_floats(node: Any, out: list[float], depth: int = 0) -> None:
    """收集 json 里的叶子数值（跳过 meta 里的窗口/参数，避免把 2026 年当收益）。"""
    if depth > 6:
        return
    if isinstance(node, dict):
        for k, v in node.items():
            if str(k) in ("window", "run_at", "seed", "n_boot", "blocks", "grid", "codes"):
                continue
            _leaf_floats(v, out, depth + 1)
    elif isinstance(node, list):
        for v in node[:200]:
            _leaf_floats(v, out, depth + 1)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        if math.isfinite(node) and abs(node) < 1e6:
            out.append(float(node))


def _run_at(data: Any) -> str:
    if isinstance(data, dict):
        meta = data.get("meta") or {}
        if isinstance(meta, dict) and meta.get("run_at"):
            return str(meta["run_at"])
    return ""


def _ts(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None)
    except ValueError:
        return None


def check_pair(json_path: Path, md_path: Path, drift_min: int = 30,
               cost_since: str = "2026-12-07T07:00") -> dict[str, Any]:
    """一对 md/json 的偏差。返回 {level, issues:[...], drift_min, units}。

    分级口径（2026-12-07 q-315 定）：
    - md 比 json 早 > 阈 → FAIL（报告没跟上重跑）；md 比 json 晚是正常的（先出 json 再写报告）；
    - 13.615 / 27.2 缺键只在 `meta.run_at >= cost_since` 的报告上算 FAIL，
      更早的报告是旧口径时期的产物，最多 INFO（不然 41 份历史报告全红，闸门就没人看了）。
    """
    issues: list[dict[str, str]] = []
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"json": json_path.name, "md": md_path.name, "level": "FAIL",
                "issues": [{"kind": "unreadable_json", "detail": str(exc)[:80]}], "drift_min": None}
    md_text = md_path.read_text(encoding="utf-8", errors="replace") if md_path.exists() else ""
    run_at = _run_at(data)
    drift: float | None = None
    stamp = _ts(run_at) if run_at else None
    if not run_at:
        issues.append({"kind": "no_run_at", "level": "WARN", "detail": "json 缺 meta.run_at"})
    elif stamp is None:
        issues.append({"kind": "bad_run_at", "level": "FAIL", "detail": f"meta.run_at 解析不了：{run_at}"})
    else:
        if md_path.exists():
            drift = round((md_path.stat().st_mtime - stamp.timestamp()) / 60, 1)
            if drift < -drift_min:
                issues.append({"kind": "md_stale", "level": "FAIL", "detail":
                               f"md 比 json 早 {-drift:.0f} 分钟（阈 {drift_min}），报告没跟上重跑"})
        json_drift = round((json_path.stat().st_mtime - stamp.timestamp()) / 60, 1)
        if abs(json_drift) > drift_min:
            issues.append({"kind": "json_mtime_vs_run_at", "level": "WARN", "detail":
                           f"json mtime 与 run_at 差 {json_drift:+.0f} 分钟（可能是拷贝/回填）"})

    blob = json.dumps(data, ensure_ascii=False)
    has_current = f"{CURRENT_BP}" in blob
    has_legacy = f"{LEGACY_BP}" in blob
    mentions_bp = ("bp" in blob.lower()) or ("成本" in blob) or ("cost" in blob.lower())
    hint = cost_since if "T" in cost_since else cost_since + "T00:00:00"
    since = _ts(hint)
    new_convention = bool(stamp and since) and stamp >= since
    if mentions_bp and not (has_current and has_legacy):
        missing = "13.615" if not has_current else "27.2"
        issues.append({"kind": "cost_units_incomplete", "level": "FAIL" if new_convention else "INFO",
                       "detail": f"缺 {missing}（13.615={has_current}/27.2={has_legacy}）"
                                 f"{'' if new_convention else '；run_at 早于新口径，仅登记'}"})

    if md_text:
        floats: list[float] = []
        _leaf_floats(data, floats)
        md_nums = {round(float(x), 2) for x in NUM_RE.findall(md_text)}
        missing = [f for f in floats if abs(f) >= 0.01 and round(f, 2) not in md_nums]
        if floats and len(missing) / len(floats) > 0.5:
            sample = ", ".join(f"{x:.2f}" for x in missing[:4])
            issues.append({"kind": "point_estimate_missing", "level": "WARN", "detail":
                           f"{len(missing)}/{len(floats)} 个 json 数值在 md 里找不到（示例 {sample}）"})
    levels = {i["level"] for i in issues}
    level = "FAIL" if "FAIL" in levels else ("WARN" if "WARN" in levels else ("INFO" if levels else "OK"))
    return {"json": json_path.name, "md": md_path.name,
            "level": level, "issues": issues, "drift_min": drift}


def check_md_only(md_path: Path, exempt: bool = False) -> dict[str, Any] | None:
    """只有 md、没有同名 json 的成本报告：口径两档必须写全，或有旧口径声明。

    返回 None 表示「这份 md 根本没谈成本」，不进巡检；否则返回一条 md_only 记录：
    合规记 OK、登记过基线的缺键记 EXEMPT、新出现的缺键记 WARN。
    判据只看**内容**，不看 mtime：git checkout / clone 会重写
    mtime，按时间分新旧会在重拉之后整批翻成 WARN，那等于把噪声当信号。
    基线豁免同理只看文件名，不看时间——豁免名单是显式登记的，不是推断的。
    """
    try:
        text = md_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"md": md_path.name, "level": "WARN",
                "issues": [{"kind": "md_only_cost", "level": "WARN", "detail": f"读不了：{str(exc)[:60]}"}]}
    if not COST_WORD_RE.search(text):
        return None
    has_current = f"{CURRENT_BP}" in text
    has_legacy = f"{LEGACY_BP}" in text
    noted = LEGACY_NOTE in text
    if noted or (has_current and has_legacy):
        return {"md": md_path.name, "level": "OK", "issues": []}
    missing = "13.615" if not has_current else "27.2"
    detail = (f"无同名 json，成本 md 缺 {missing}"
              f"（13.615={has_current}/27.2={has_legacy}/legacy_note={noted}）")
    if exempt:
        return {"md": md_path.name, "level": "EXEMPT",
                "issues": [{"kind": "md_only_cost", "level": "INFO", "detail": detail + "（已在基线登记）"}]}
    return {"md": md_path.name, "level": "WARN",
            "issues": [{"kind": "md_only_cost", "level": "WARN", "detail": detail}]}


def scan(dir_path: Path = ROOT / "reports", drift_min: int = 30,
         cost_since: str = "2026-12-07T07:00",
         baseline: set[str] | None = None) -> dict[str, Any]:
    if not dir_path.is_dir():
        return {"error": f"读不到 {dir_path}", "pairs": [], "unpaired": [], "md_only": []}
    exempt_names = set(baseline or ())
    pairs, unpaired, md_only = [], [], []
    for jp in sorted(dir_path.glob("*.json")):
        if jp.name.startswith("_"):
            continue
        mp = jp.with_suffix(".md")
        if mp.exists():
            pairs.append(check_pair(jp, mp, drift_min, cost_since))
        else:
            unpaired.append(jp.name)
    for mp in sorted(dir_path.glob("*.md")):
        if mp.name.startswith("_") or mp.with_suffix(".json").exists():
            continue
        rec = check_md_only(mp, exempt=mp.name in exempt_names)
        if rec is None:
            continue
        md_only.append(rec)
    hit = {p["md"] for p in md_only}
    summary = {"pairs": len(pairs),
               "fail": sum(1 for p in pairs if p["level"] == "FAIL"),
               "warn": sum(1 for p in pairs if p["level"] == "WARN"),
               "ok": sum(1 for p in pairs if p["level"] == "OK"),
               "unpaired": len(unpaired),
               "md_only_cost": len(md_only),
               "md_only_cost_ok": sum(1 for p in md_only if p["level"] == "OK"),
               "md_only_cost_exempt": sum(1 for p in md_only if p["level"] == "EXEMPT"),
               "md_only_cost_warn": sum(1 for p in md_only if p["level"] == "WARN"),
               "baseline_size": len(exempt_names),
               "baseline_stale": len(exempt_names - hit)}
    return {"dir": str(dir_path), "drift_min": drift_min, "cost_since": cost_since, "summary": summary,
            "pairs": pairs, "unpaired": unpaired, "md_only": md_only}


def render(res: dict[str, Any]) -> str:
    if res.get("error"):
        return f"# 报告 md/json 同步巡检\n\n扫描失败：{res['error']}\n"
    s = res["summary"]
    lines = ["# 报告 md/json 同步巡检（含 13.615 / 27.2 三档口径）", "",
             f"扫描 `{res['dir']}`：成对 {s['pairs']}，OK {s['ok']} / WARN {s['warn']} / FAIL {s['fail']}，"
             f"无 md 的 json {s['unpaired']}。漂移阈 {res['drift_min']} 分钟。",
             f"md-only 成本报告（无同名 json）：{s.get('md_only_cost', 0)} 份，"
             f"合规 {s.get('md_only_cost_ok', 0)} / 历史豁免 {s.get('md_only_cost_exempt', 0)} / "
             f"新增 WARN {s.get('md_only_cost_warn', 0)}"
             f"（基线 {s.get('baseline_size', 0)} 条，未命中 {s.get('baseline_stale', 0)} 条）。", ""]
    bad = [p for p in res["pairs"] if p["level"] != "OK"]
    info = [p for p in bad if p["level"] == "INFO"]
    bad = [p for p in bad if p["level"] in ("FAIL", "WARN")]
    if not bad:
        lines.append("没有 FAIL/WARN 偏差。")
    else:
        lines += ["| 级别 | json | 偏差 |", "| --- | --- | --- |"]
        for p in bad[:40]:
            detail = "；".join(f"{i['kind']}：{i['detail']}" for i in p["issues"] if i["level"] != "INFO")
            lines.append(f"| {p['level']} | {p['json']} | {detail} |")
        if len(bad) > 40:
            lines.append(f"| … | 其余 {len(bad) - 40} 对 | 同类问题，见 --json |")
    if info:
        lines += ["", f"INFO（旧口径登记，不计入 FAIL）：{len(info)} 对 —— "
                  + "、".join(p["json"] for p in info[:12]) + ("…" if len(info) > 12 else "")]
    md_only = res.get("md_only") or []
    warn_md = [p for p in md_only if p["level"] == "WARN"]
    if warn_md:
        lines += ["", f"## md-only 成本报告缺键（新增 {len(warn_md)} 份，q-370/q-378）", "",
                  "这些 md 没有同名 json，没被成对巡检覆盖；当前口径要求同时出现 13.615 与 27.2，"
                  f"或显式写 `{LEGACY_NOTE}`。**历史缺键已登记豁免，这里只列新出现的**——"
                  "新缺键要么补口径，要么在基线里显式加一行（别用批量洗白）。", "",
                  "| md | 偏差 |", "| --- | --- |"]
        for p in warn_md[:20]:
            lines.append(f"| {p['md']} | {p['issues'][0]['detail']} |")
        if len(warn_md) > 20:
            lines.append(f"| … | 其余 {len(warn_md) - 20} 份，见 --json |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="reports md/json 同步巡检（只读）")
    ap.add_argument("--dir", default=str(ROOT / "reports"))
    ap.add_argument("--drift-min", type=int, default=30)
    ap.add_argument("--cost-since", default="2026-12-07T07:00",
                    help="这个日期之后 run_at 的报告才按 13.615/27.2 双键判 FAIL")
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE),
                    help="md-only 缺键的历史豁免名单（q-378）")
    ap.add_argument("--write-baseline", action="store_true",
                    help="把当前所有 md-only 缺键登记成豁免基线（一次性的登记动作）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.write_baseline:
        raw = scan(Path(args.dir), args.drift_min, args.cost_since, baseline=set())
        if raw.get("error"):
            print(render(raw))
            return 2
        names = [p["md"] for p in raw["md_only"] if p["level"] == "WARN"]
        out = write_baseline(names, args.baseline)
        print(f"基线写入 {out}：豁免 {len(names)} 份 md-only 缺键 md")
        return 0
    exempt, note = load_baseline(args.baseline)
    if note:
        print(f"基线：{note}", file=sys.stderr)
    res = scan(Path(args.dir), args.drift_min, args.cost_since, baseline=exempt)
    if res.get("error"):
        print(render(res))
        return 2
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else render(res))
    return 1 if res["summary"]["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
