#!/usr/bin/env python3
"""scripts/weight_label_collision_audit.py — 「权重」同名碰撞审计（q-628）

问题：全仓库「权重」一个词至少指四样东西——

* **模型制品**：`.pt` 权重文件的 file/size/sha256_12、`model_fingerprint.artifacts` 指纹；
* **持仓**：30 只等权的股数/市值，`调回等权`、`权重漂移`；
* **因子**：IC 归一的因子权重（`rolling_retrain_drift_2026.md` 的「权重 L1 1.20」）；
* **权重方案**：等权 / 逆波动率 / 风险平价这套构造选择（`weight_scheme_ab_2026.md`）。

最刺眼的一处是 `reports/snapshot_t0_prep_2026.md:88`：一句「权重口径……没有每股持仓权重字段」
把两件事并在一行——读者看到的是「持仓权重已核对」，实际核对的是**模型制品指纹校验和**。
本脚本只**扫**不改：给每句一个主类，把「一个词两种读法」的行单列成混用清单 + 建议改名。

判据（四类关键词，只看「权重」命中点前后 24 字；按优先级自上而下取第一个命中）：

1. `model_artifact`：`.pt/.pth/.ckpt/safetensors/state_dict/checkpoint/model_fingerprint/artifacts/
   指纹/sha256/权重文件/模型权重/蒸馏/teacher/student/LoRA`
2. `position`：`持仓/等权/仓位/股数/市值/调回等权/权重漂移/再平衡/top30/每只/1/N`
3. `factor`：`因子/factor/IC/暴露/beta/打分/排名/分数`
4. `scheme`：`权重方案/权重构造/权重配置/风险平价/逆波动率/融合/加权`

**同名碰撞**只认一件事：同一句里 `model_artifact` 与 `position` 两类同时命中 → `ambiguous`。
因子/方案跟别的类同时出现是正常写法（「因子权重」本来就带定语），不制造混用。

「混用」只算两种，都可复现、都可改名：

* **双信号**：一句里既有模型制品信号又有持仓信号（`snapshot_t0_prep:88` 那类）；
* **裸标签**：行内把「权重」单独当检查项名/表头（`[权重] PASS`、`| 权重 |`），
  读者无从知道是四类里的哪一类——建议改成「制品指纹」「持仓权重」「因子权重」等专名。

用法（仓库根目录）::

    .venv\\Scripts\\python.exe scripts\\weight_label_collision_audit.py
    .venv\\Scripts\\python.exe scripts\\weight_label_collision_audit.py --report reports/weight_label_collision_2026.md

退出码：0=扫完（默认）；2=报告目录不存在。
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = ROOT / "reports"
DEFAULT_SCRIPTS = ROOT / "scripts"
DEFAULT_REPORT = ROOT / "reports" / "weight_label_collision_2026.md"

KEYWORD = "权重"

CLASSES: dict[str, str] = {
    "model_artifact": "模型制品（.pt 文件 / 指纹校验和）",
    "position": "持仓（30 只等权的股数/市值）",
    "factor": "因子（IC 归一后的因子权重）",
    "scheme": "权重方案（等权 / 逆波动率 / 风险平价）",
}

#: 顺序就是优先级：模型制品信号最硬（文件名/指纹），其次持仓，再因子，最后「方案」这种泛词。
RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "model_artifact",
        re.compile(
            r"\.pt\b|\.pth\b|\.ckpt\b|safetensors|state_dict|checkpoint|model_fingerprint|artifacts|"
            r"指纹|sha256|权重文件|模型权重|权重和|蒸馏|teacher|student|LoRA",
            re.IGNORECASE,
        ),
    ),
    (
        "position",
        re.compile(
            r"持仓|等权|仓位|股数|市值|调回等权|权重漂移|权重复位|再平衡|top\s*30|每只|"
            r"1/\d+|1/N|1/人数",
            re.IGNORECASE,
        ),
    ),
    (
        "factor",
        re.compile(r"因子|factor|IC|暴露|beta|打分|排名|分数", re.IGNORECASE),
    ),
    (
        "scheme",
        re.compile(r"权重方案|权重构造|权重配置|风险平价|逆波动率|融合|加权", re.IGNORECASE),
    ),
]

#: 「权重」只在命中点前后这么多个字符内取关键词——否则一行里远处的「指纹」会把持仓句洗成模型句
WINDOW = 24

#: 「权重」被单独当检查项名/表头：`[权重] PASS`、`【权重】`、`| 权重 |`、`名单/权重/字段`
BARE_LABEL_RE = re.compile(
    r"[\[【|]\s*权重\s*[\]】|]"          # [权重] / 【权重】 / | 权重 |
    r"|(?:名单|字段|指纹|契约)\s*[/、]\s*权重"
    r"|权重\s*[/、]\s*(?:名单|字段|指纹|契约)"
)


def _windows(line: str) -> list[str]:
    """每个「权重」命中点前后 WINDOW 个字符；一行多处各看各的。"""
    spans = list(re.finditer(KEYWORD, line))
    return [line[max(0, m.start() - WINDOW): m.end() + WINDOW] for m in spans] or [line]


def classify(line: str, use_full: bool = False) -> dict[str, object]:
    """一行 → 主类 + 命中信号；模型制品与持仓同时命中 → ambiguous（这才是同名碰撞）。

    `use_full=True` 给裸标签行用：一行只有「权重」两个字时，口径线索在整行后半段
    （`[权重] PASS ... sha256_12 ...`），只取 ±24 字会看不到。
    """
    hits: set[str] = set()
    for win in ([line] if use_full else _windows(line)):
        for cls, pat in RULES:
            if pat.search(win):
                hits.add(cls)
    matched = [cls for cls, _ in RULES if cls in hits]
    if not matched:
        return {"cls": "unclassified", "matched": [], "ambiguous": False}
    ambiguous = "model_artifact" in hits and "position" in hits
    if ambiguous:
        return {
            "cls": "ambiguous",
            "matched": matched,
            "ambiguous": True,
            "reason": "同时命中 模型制品（.pt/指纹） 与 持仓（等权/股数）",
            "strong": [c for c in matched if c != "scheme"],
        }
    return {"cls": matched[0], "matched": matched, "ambiguous": False}


def is_bare_label(line: str) -> bool:
    """「权重」被当检查项名/表头（而不是句子里的宾语）。"""
    if not BARE_LABEL_RE.search(line):
        return False
    # `| 权重（IC 归一） |` 这种带定语的表头已经说清了是哪一类，不算裸标签
    return not re.search(r"权重\s*[（(]", line)


def scan_text(path: Path, kind: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if KEYWORD not in line:
            continue
        bare = is_bare_label(line)
        info = classify(line, use_full=bare)
        rows.append({
            "file": path.name,
            "kind": kind,
            "lineno": i,
            "line": line.rstrip(),
            "cls": info["cls"],
            "matched": info["matched"],
            "ambiguous": info["ambiguous"],
            "reason": info.get("reason", ""),
            "bare_label": bare,
        })
    return rows


def scan(reports_dir: Path, scripts_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(reports_dir.glob("*.md")):
        if path.name == DEFAULT_REPORT.name:  # 自己的产物不进审计
            continue
        rows.extend(scan_text(path, "report"))
    for path in sorted(scripts_dir.glob("*.py")):
        rows.extend(scan_text(path, "script"))
    return rows


def collisions(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """混用清单：双信号（ambiguous）或裸标签，两者可叠加。"""
    out = []
    for r in rows:
        if r["ambiguous"] or r["bare_label"]:
            kinds = []
            if r["ambiguous"]:
                kinds.append("双信号")
            if r["bare_label"]:
                kinds.append("裸标签")
            out.append({**r, "why": " + ".join(kinds)})
    return out


def suggest_rename(row: dict[str, object]) -> str:
    cls = str(row["cls"])
    if cls == "model_artifact":
        return "「权重」→「制品指纹（file/size/sha256）」"
    if cls == "position":
        return "「权重」→「持仓权重（股数/市值）」"
    if cls == "factor":
        return "「权重」→「因子权重（IC 归一）」"
    if cls == "scheme":
        return "「权重」→「权重方案（等权/逆波动率/风险平价）」"
    if cls == "ambiguous":
        matched = [str(m) for m in row.get("matched") or []]
        if "model_artifact" in matched and "position" in matched:
            return "拆两句：一句「制品指纹校验和 PASS」，一句「本记录不含持仓权重字段」"
        return "补专名：模型制品 / 持仓 / 因子 / 方案，四选一写清"
    return "补上下文：这句说的是模型制品、持仓、因子还是方案"


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    def tally(kind: str) -> dict[str, int]:
        d: dict[str, int] = {}
        for r in rows:
            if r["kind"] == kind:
                d[str(r["cls"])] = d.get(str(r["cls"]), 0) + 1
        return d

    coll = collisions(rows)
    return {
        "report_lines": sum(1 for r in rows if r["kind"] == "report"),
        "script_lines": sum(1 for r in rows if r["kind"] == "script"),
        "report_files": len({r["file"] for r in rows if r["kind"] == "report"}),
        "script_files": len({r["file"] for r in rows if r["kind"] == "script"}),
        "by_class_report": tally("report"),
        "by_class_script": tally("script"),
        "collisions": len(coll),
        "collision_reports": len([r for r in coll if r["kind"] == "report"]),
        "collision_scripts": len([r for r in coll if r["kind"] == "script"]),
        "double_signal": len([r for r in coll if r["ambiguous"]]),
        "bare_labels": len([r for r in coll if r["bare_label"]]),
    }


def build_report(summary: dict[str, object], rows: list[dict[str, object]],
                 coll: list[dict[str, object]], reports_dir: Path, scripts_dir: Path) -> str:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# 「权重」同名碰撞审计（q-628）",
        "",
        f"> 生成：{now}｜命令：`.venv\\Scripts\\python.exe scripts/weight_label_collision_audit.py "
        f"--report reports/weight_label_collision_2026.md`",
        f"> 只读：扫 `{reports_dir.name}/*.md` 与 `{scripts_dir.name}/*.py`，"
        "**不改任何正文、不改任何代码**；本报告只是清单与改名建议。",
        "",
        "## 一、一句话",
        "",
        f"「权重」在 **{summary['report_files']} 份报告 / {summary['script_files']} 个脚本**、"
        f"**{summary['report_lines']} + {summary['script_lines']} 行**里出现，"
        f"分四类：模型制品指纹、持仓、因子、权重方案。"
        f"**混用 {summary['collisions']} 行**（报告 {summary['collision_reports']} / "
        f"脚本 {summary['collision_scripts']}）：双信号 {summary['double_signal']} 行、"
        f"裸标签 {summary['bare_labels']} 行。",
        "",
        "最典型的是 `reports/snapshot_t0_prep_2026.md:88`——一句里同时有"
        "「没有每股持仓权重字段」和「模型制品指纹校验和」，四种检查项里它就叫「权重」，"
        "读者很容易读成「持仓权重已核对」。",
        "",
        "## 二、四类判据（只看命中点 ±24 字；模型制品 × 持仓同时命中才记混用）",
        "",
    ]
    order = ["model_artifact", "position", "factor", "scheme"]
    for cls in order:
        pat = dict(RULES)[cls]
        lines.append(f"- `{cls}` = {CLASSES[cls]}：关键词 `{pat.pattern}`")
    lines += [
        "",
        "判据只看「权重」命中点前后 24 字：一行的上下文够清就归一类；"
        "`model_artifact` 与 `position` 同时命中才记 `ambiguous`——"
        "因子/方案跟别的类同现是正常写法（「因子权重」本来就带定语），不制造混用。",
        "",
        "## 三、四类计数（真实扫描）",
        "",
        "| 类目 | 报告行 | 脚本行 |",
        "|---|---|---|",
    ]
    for cls in order + ["ambiguous", "unclassified"]:
        lines.append(
            f"| {CLASSES.get(cls, cls)} | {summary['by_class_report'].get(cls, 0)} | "
            f"{summary['by_class_script'].get(cls, 0)} |")
    lines += [
        "",
        "## 四、混用清单（文件:行 → 原文 → 为什么读歪 → 建议改名）",
        "",
    ]
    if coll:
        for r in sorted(coll, key=lambda x: (x["kind"], str(x["file"]), int(x["lineno"]))):
            text = str(r["line"]).strip()
            if len(text) > 240:
                text = text[:237] + "…"
            tag = "报告" if r["kind"] == "report" else "脚本"
            lines += [
                f"### `{r['file']}:{r['lineno']}`（{tag}｜{r['why']}）",
                "",
                f"> {text}",
                "",
                f"- 判为：`{r['cls']}`"
                + (f"（{r['reason']}）" if r.get("reason") else ""),
                f"- 建议：{suggest_rename(r)}",
                "",
            ]
    else:
        lines += ["（无：没有一句同时踩两类信号，也没有裸标签。）", ""]

    lines += [
        "## 五、边界",
        "",
        "- 这是**按行关键词的文本口径审计**，不做语义理解：一句里写「权重」但四类都不沾（比如"
        "「权重股」以外的用法）会落 `unclassified`，列在表里但不进混用清单。",
        "- 「裸标签」只抓行内把「权重」单独当检查项名/表头（`[权重] PASS`、`| 权重 |`）；"
        "带定语的「权重（IC 归一）」已自带口径，不算。",
        "- 结论只到「这行有歧义、建议改名」；改不改由报告作者决定，本脚本一行正文都不动。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="「权重」同名碰撞审计（只读）")
    ap.add_argument("--reports", default=str(DEFAULT_REPORTS))
    ap.add_argument("--scripts", default=str(DEFAULT_SCRIPTS))
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None,
                    help="落盘 markdown（默认不落盘）")
    ap.add_argument("--show", type=int, default=8, help="stdout 最多列多少条混用，默认 8")
    args = ap.parse_args(argv)

    reports_dir, scripts_dir = Path(args.reports), Path(args.scripts)
    if not reports_dir.is_dir():
        print(f"报告目录不存在：{reports_dir}")
        return 2
    if not scripts_dir.is_dir():
        print(f"脚本目录不存在：{scripts_dir}")
        return 2

    rows = scan(reports_dir, scripts_dir)
    summary = summarize(rows)
    coll = collisions(rows)
    print("「权重」同名碰撞审计：")
    print(f"  报告 {summary['report_files']} 份/{summary['report_lines']} 行｜"
          f"脚本 {summary['script_files']} 个/{summary['script_lines']} 行")
    print("  报告侧分档: " + "、".join(f"{k}={v}" for k, v in sorted(summary["by_class_report"].items())))
    print("  脚本侧分档: " + "、".join(f"{k}={v}" for k, v in sorted(summary["by_class_script"].items())))
    print(f"  混用 {summary['collisions']} 行（双信号 {summary['double_signal']}、"
          f"裸标签 {summary['bare_labels']}）")
    for r in coll[: max(args.show, 0)]:
        print(f"    {r['file']}:{r['lineno']}  [{r['why']}｜{r['cls']}]  {str(r['line']).strip()[:100]}")

    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_report(summary, rows, coll, reports_dir, scripts_dir), encoding="utf-8")
        print(f"  报告: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
