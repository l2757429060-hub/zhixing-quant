#!/usr/bin/env python3
"""scripts/cost_tier_label_audit.py — 成本口径「资金档位」前提的常设审计（q-484）

要回答的问题：**报告里写「现状 13.6bp/单位」时，有没有把「≥50 万本金」这条前提一起写出来？**

为什么这条前提不能省：`reports/small_capital_breakeven_2026.md`（q-443）算过，13.615bp/单位
只对应「每笔 ≥16,667 元、佣金不触发 5 元下限」的 ≥50 万本金结构；按最低 5 元重算，10 万本金
越界 +1.6bp、7 万 +14.5bp、5 万 +31.6bp、2 万 +121bp（26.1bp 归零线）。也就是说，同一句
「现状成本 13.6bp」在小资金账户上是错的——省掉前提，就等于把小资金读者往「还付得起」引。

本脚本只**扫**不改：不重写历史正文（改历史结论属改数据），只出清单 + 一条可直接粘贴的口径模板，
供新报告与模板校验用（`--strict` 给新报告当闸门）。

口径分档（判据写在这里，报告里照抄）：
    * ``13.6xx bp / 单位 Σ|Δw|`` ← **实测现状**：必须带资金档位前提（≥50 万/小资金重算）；
    * ``16 bp``                  ← **成本假设**（`alpha_power` 旧口径，折 32bp/轮买卖）：
      是预算假设，不需要本金档位；只要写明「假设」即可，本脚本只统计、不判红；
    * ``27.2 bp``                ← 旧乘子/旧口径对照：须标「旧/对照」，与资金档位无关。

用法（仓库根目录，项目虚拟环境）::

    .venv\\Scripts\\python.exe scripts\\cost_tier_label_audit.py
    .venv\\Scripts\\python.exe scripts\\cost_tier_label_audit.py --report reports/cost_tier_labels_2026.md
    .venv\\Scripts\\python.exe scripts\\cost_tier_label_audit.py --strict    # 有「现状 13.6bp 无前提」→ rc=1

退出码：0=扫完（默认，清单一律不判红）；1=``--strict`` 且有文件把 13.6bp 当现状却没写前提；
2=报告目录不存在。
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = ROOT / "reports"
DEFAULT_REPORT = ROOT / "reports" / "cost_tier_labels_2026.md"
DEFAULT_JSON = ROOT / "reports" / "cost_tier_labels_2026.json"

#: 实测现状（13.615bp / 单位 Σ|Δw|；报告里常简写成 13.6bp）
MEASURED_UNIT = re.compile(r"13\.6(?:15)?\s?bp")
#: 把它当「现状/当前成本」在用的写法：现状…13.6 / 13.6bp 后 / 13.615bp/单位
DECLARES_CURRENT = re.compile(
    r"现状[^。\n]{0,8}13\.6"
    r"|13\.6(?:15)?\s?bp\s?[/／]\s?(?:单位|Σ)"
    r"|13\.6\s?bp\s?后"
)
#: 资金档位前提（任一出现即算写了前提）
PREMISE = re.compile(r"≥\s?50\s?万|50\s?万|小资金|资金档位|资金规模|资金档|本金")
#: 成本假设（16bp）与旧乘子对照（27.2bp），只统计不判红
ASSUMPTION_16 = re.compile(r"16\s?bp")
LEGACY_272 = re.compile(r"27\.2\s?bp")

TEMPLATE = (
    "成本口径前提：13.615bp/单位 Σ|Δw|（= 27.2bp/轮买卖）是 **≥50 万本金**（单笔 ≥16,667 元、"
    "佣金不触发 5 元下限）下的实测值；小资金按最低 5 元佣金重算会越界——10 万 +1.6bp、7 万 "
    "+14.5bp、5 万 +31.6bp、2 万 +121bp（对 26.1bp 归零线），见 "
    "`reports/small_capital_breakeven_2026.md`（q-443）。"
)


#: 审计自己的产物不算被审计对象（否则每次重跑都把上一版列进红/白名单，数字自我循环）
SELF_REPORTS = frozenset({DEFAULT_REPORT.name, DEFAULT_JSON.name})


def scan_file(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8", errors="replace")
    mentions = len(MEASURED_UNIT.findall(text))
    declares = bool(DECLARES_CURRENT.search(text))
    has_premise = bool(PREMISE.search(text))
    return {
        "file": path.name,
        "mentions_13_6": mentions,
        "declares_current": declares,
        "has_premise": has_premise,
        "mentions_16bp": len(ASSUMPTION_16.findall(text)),
        "mentions_27_2bp": len(LEGACY_272.findall(text)),
    }


def scan(reports_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(reports_dir.glob("*.md")):
        if path.name in SELF_REPORTS:
            continue
        row = scan_file(path)
        if row["mentions_13_6"] or row["mentions_16bp"]:
            rows.append(row)
    return rows


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    touched = [r for r in rows if r["mentions_13_6"]]
    declared = [r for r in touched if r["declares_current"]]
    missing = [r for r in declared if not r["has_premise"]]
    return {
        "files_scanned": len(rows),
        "files_mention_13_6": len(touched),
        "files_declare_current": len(declared),
        "files_declare_current_without_premise": len(missing),
        "files_with_premise": sum(1 for r in touched if r["has_premise"]),
        "files_mention_16bp": sum(1 for r in rows if r["mentions_16bp"]),
        "files_mention_27_2bp": sum(1 for r in rows if r["mentions_27_2bp"]),
        "red_files": sorted(r["file"] for r in missing),
    }


def build_report(summary: dict[str, object], rows: list[dict[str, object]],
                 reports_dir: Path) -> str:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    red = summary["red_files"]
    lines = [
        "# 成本口径的资金档位前提：常设审计（q-484）",
        "",
        f"> 生成：{now}｜命令：`.venv\\Scripts\\python.exe scripts/cost_tier_label_audit.py "
        f"--report reports/cost_tier_labels_2026.md`",
        f"> 只读：扫 `{reports_dir.name}/*.md`，不重写任何历史正文；清单只用于提醒与新报告模板校验。",
        "",
        "## 一、为什么「13.6bp/单位」必须带资金档位",
        "",
        "13.615bp/单位 Σ|Δw|（= 27.2bp/轮买卖）是在 **≥50 万本金**、单笔 ≥16,667 元、佣金不触发",
        "5 元下限的结构下测出来的。按最低 5 元佣金重算（`reports/small_capital_breakeven_2026.md`，q-443）：",
        "",
        "| 资金 | 对 26.1bp 归零线的越界 |",
        "|---|---|",
        "| 10 万 | +1.6bp |",
        "| 7 万 | +14.5bp |",
        "| 5 万 | +31.6bp |",
        "| 2 万 | +121bp |",
        "",
        "所以「现状成本 13.6bp」这句话在小资金账户上不成立。省掉前提不是省略，是把结论引到反方向。",
        "",
        "## 二、扫到的现状（按文件，不按行）",
        "",
        f"- 扫过 `{reports_dir.name}/*.md`：**{summary['files_scanned']}** 份提到成本口径；"
        f"提到 13.6bp 的 **{summary['files_mention_13_6']}** 份。",
        f"- 把 13.6bp 当「现状/当前成本」在写的：**{summary['files_declare_current']}** 份；"
        f"其中写了资金档位前提的 **{summary['files_declare_current'] - summary['files_declare_current_without_premise']}** 份。",
        f"- **缺前提的红名单：{summary['files_declare_current_without_premise']} 份**（逐份列在下面）。",
        f"- 只统计不判红：提到 16bp（成本假设，不需要本金档位）{summary['files_mention_16bp']} 份；"
        f"提到 27.2bp（旧乘子/对照）{summary['files_mention_27_2bp']} 份。",
        "",
        "为什么按文件而不是按行判：同一份报告里口径说明通常在表头或首段，逐行判会把表格里的",
        "「13.6bp 后」列名全算成违规（实测 244 行命中、242 行「缺标签」，全是表头与单位注解）。",
        "文件级判据能回答的真问题只有一个：**这份报告有没有在任何地方告诉读者前提**。",
        "",
        "## 三、红名单（把 13.6bp 当现状、全文没有资金档位前提）",
        "",
    ]
    if red:
        lines += ["| # | 报告 | 13.6bp 提及次数 |", "|---|---|---|"]
        for i, name in enumerate(red, 1):
            row = next(r for r in rows if r["file"] == name)
            lines.append(f"| {i} | `{name}` | {row['mentions_13_6']} |")
        lines += ["", "处理方式：**不重写历史正文**（历史结论属数据，改了就不可审计）。新报告在口径段粘贴",
                  "下面模板；这几份在下次被引用/复跑时补一行注记，由引用它的任务顺手做。"]
    else:
        lines.append("（无：所有把 13.6bp 当现状的报告都写了资金档位前提。）")
    lines += [
        "",
        "## 四、可直接粘贴的口径模板（`--strict` 认这一句）",
        "",
        f"> {TEMPLATE}",
        "",
        "机器校验：`scripts/cost_tier_label_audit.py --strict` 对新报告返回 rc=1 的条件是",
        "「出现 `现状 …13.6bp` / `13.615bp/单位` / `13.6bp 后`，且全文没有 `≥50万`/`小资金`/`资金档位`/`本金`」。",
        "",
        "## 五、边界",
        "",
        "- 这是**文本口径审计**，不重算成本：13.6bp 本身对不对由 `cost_grid_2026.md` / `cost_reconcile_2026.md` 负责。",
        "- 只扫 `reports/*.md` 顶层；子目录与 json 不进（json 是脚本产物，模板校验另说）。",
        "- 判据是关键词，不做语义判断：一份报告若把前提写在别的报告里再引用，这里仍判红——",
        "  对读者而言，要跳一次链接才看得到的前提，等于没写。",
        "",
    ]
    return "\n".join(lines)


def write_json(path: Path, payload: dict[str, object]) -> None:
    """rows 一行一条：整份 indent=2 会把 140 行的审计摊成 1300 行，提交规模闸门直接拦下。"""
    rows = list(payload.get("rows") or [])
    head = {k: v for k, v in payload.items() if k != "rows"}
    body = json.dumps(head, ensure_ascii=False, indent=2)
    body = body[: body.rfind("}")].rstrip()
    sep = ",\n" if not body.endswith("{") else "\n"
    text = (body + sep + '  "rows": [\n'
            + ",\n".join("    " + json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows)
            + "\n  ]\n}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="成本口径资金档位前提审计（只读）")
    ap.add_argument("--reports", default=str(DEFAULT_REPORTS), help="报告目录，默认 reports/")
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None,
                    help="落盘 markdown（默认 reports/cost_tier_labels_2026.md）")
    ap.add_argument("--json", nargs="?", const=str(DEFAULT_JSON), default=None,
                    help="落盘 json（默认 reports/cost_tier_labels_2026.json）")
    ap.add_argument("--strict", action="store_true",
                    help="有「现状 13.6bp 无前提」的文件时返回 rc=1（给新报告当闸门）")
    args = ap.parse_args(argv)

    reports_dir = Path(args.reports)
    if not reports_dir.is_dir():
        print(f"报告目录不存在：{reports_dir}")
        return 2

    rows = scan(reports_dir)
    summary = summarize(rows)
    print("成本口径资金档位审计：")
    print(f"  扫过 md: {summary['files_scanned']}")
    print(f"  提到 13.6bp: {summary['files_mention_13_6']}｜当现状写: {summary['files_declare_current']}"
          f"｜其中缺资金前提: {summary['files_declare_current_without_premise']}")
    print(f"  16bp(假设, 只统计): {summary['files_mention_16bp']}"
          f"｜27.2bp(旧乘子/对照): {summary['files_mention_27_2bp']}")
    if summary["red_files"]:
        print("  红名单（前 10）：" + "、".join(summary["red_files"][:10])
              + ("…" if len(summary["red_files"]) > 10 else ""))

    payload = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
               "reports_dir": str(reports_dir), "summary": summary, "rows": rows,
               "template": TEMPLATE}
    if args.json:
        out = Path(args.json)
        write_json(out, payload)
        print(f"  json: {out}")
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_report(summary, rows, reports_dir), encoding="utf-8")
        print(f"  报告: {out}")

    if args.strict and summary["files_declare_current_without_premise"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
