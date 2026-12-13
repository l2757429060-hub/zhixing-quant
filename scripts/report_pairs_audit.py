"""无 md 的 json 报告盘点（q-381）：21 份逐份判定是「生成物无需 md」还是「应补 md」。

背景：``ops/check_report_sync.py`` 只报数量（“无 md 的 json 21”），不区分
「机器产物本来就不需要 md」与「该有人读的结论只有 json」。本脚本只做这一件事：
**逐份给判定，并把判据落到可复现的证据行**。

三条硬约束：

1. 只读：不写任何既有报告、不改 json、不重跑任何回测；唯一产物是本脚本自己生成的
   新报告（``reports/report_pairs_audit_2026.md``）。
2. 可追溯：每条判定的证据都写 ``文件:行号`` 或「程序读取 / 指针覆盖 / 被取代」这类
   能从仓库直接复核的事实，不写「某处引用过」这类转述。
3. 可复现：报告头部写重跑命令；同一仓库状态下结论必须能一键重建。

判定口径（两类，不含第三类）：

- ``豁免``（生成物无需 md）：满足下列任一条 ——
  a) 机器可读证据/快照，人读摘要已在别处（汇总报告章节、手册、decisions_log）；
  b) 程序输入（有 py 直接读取）或「指针文件」（每次覆盖，如 *_latest.json）；
  c) 子轮次产物，命令与结论写在父报告里；或已被后续结果明确取代的可追溯记录。
- ``应补 md``：有独立结论、无任何人类可读版本、也不被程序当输入 —— 只有 json。

未登记的新文件按 ``应补 md`` 处理并标「未登记」，宁可多报一份也不要漏。

用法::

    .venv\\Scripts\\python.exe scripts\\report_pairs_audit.py
    .venv\\Scripts\\python.exe scripts\\report_pairs_audit.py --md-out reports\\report_pairs_audit_2026.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
DEFAULT_MD = REPORTS / "report_pairs_audit_2026.md"

# 逐份判定表：json 文件名 -> (判定, 细目, 证据)
# 只登记当前 21 份；新出现的文件落到「未登记」并默认按应补 md 处理。
JUDGMENTS: dict[str, tuple[str, str, str]] = {
    "b1_clean_folds_20261206.json": (
        "豁免", "证据型产物",
        "0AMV 三件套 + 无熔断折叠的原始 folds；关账证据已写进 reports/decisions_log.md（22:46 q-061 行）"
        "与 reports/reviews/review_2026-12-06.md:66，人读结论不依赖 json 本身",
    ),
    "b1_composer_rerun_20260905.json": (
        "豁免", "手册覆盖",
        "docs/B1_交易逻辑手册.md:155 写明驱动脚本与结论（composer 复跑）；json 只是明细",
    ),
    "b1_config_validation_20260905.json": (
        "豁免", "校验证据",
        "config_sha256 + effective_params 快照，结论=手册现行参数段（docs/B1_交易逻辑手册.md:3 起的 reference_v1 段）；"
        "生产者 scripts/b1_config_validation.py，人读入口是手册不是报告",
    ),
    "b1_exit_variant_20260905.json": (
        "豁免", "手册覆盖",
        "docs/B1_交易逻辑手册.md:174 与 backtest/engine_factory.py:30 均写「碗线快速离场均无效，唯一有效是固定离场」",
    ),
    "b1_original_amv_frozen_folds_20260905.json": (
        "豁免", "汇总报告+程序读取",
        "三折表格在 reports/strategy_research_status_20260905.md:23-33；同时被 qwen_tuning/strategy_progress.py:76 当输入读",
    ),
    "b1_reference_expanded_20260906.json": (
        "应补 md", "独立结论无人读版本",
        "实验名 'B1 original 0AMV frozen-rule chronological robustness'、3 折 × per_prefix 125；"
        "全库无 md 汇总、无 py 生产/读取（git b0f2322 仅随提交入库）；结论只存在于机器 json",
    ),
    "b1_reference_smoke_20260906.json": (
        "豁免", "冒烟证据",
        "自带 limitations『smoke test, not profitability validation』、per_prefix=5；冒烟结论即「实现可用」",
    ),
    "b1_tune2_20260905.json": (
        "豁免", "手册+代码注释",
        "docs/B1_交易逻辑手册.md:105、backtest/engine.py:73、backtest/engine_factory.py:27 三处引用其结论（现行离场参数）",
    ),
    "b1_tune_20260905.json": (
        "豁免", "被取代",
        "首轮调优（stage_a/b/c 扫描），结论已被 b1_tune2 取代（engine.py:73 只认 tune2）；保留作可追溯记录",
    ),
    "brick_b2_audited_validation_20260906.json": (
        "应补 md", "独立结论无人读版本",
        "reports/strategy_research_status_20260905.md:45 写「完整结果见…复核报告」，链接直接指向本 json；"
        "砖形/B2/组合三条独立结论在仓库里只有机器 json，没有人类可读版本",
    ),
    "brick_b2_independent_validation_20260905.json": (
        "豁免", "被取代",
        "loading 492 只（未消费审计清单）的早先结果；strategy_research_status_20260905.md:37 明写「保留作可追溯记录，已被本节取代」",
    ),
    "bucket_433_nogate_2026-12-06.json": (
        "豁免", "子轮次产物",
        "父报告 reports/bucket_433_2026-12-06.md:26/36/45 给了结论与生成命令（--gate none）",
    ),
    "bucket_433_stable_2026-12-06.json": (
        "豁免", "子轮次产物",
        "父报告 reports/bucket_433_2026-12-06.md:27/45/46 给了结论与生成命令（--c-mode off）",
    ),
    "files_scope_audit_2026.json": (
        "豁免", "md 已存在但命名错位",
        "json 内 date=2026-12-06，同日 md 实为 reports/files_scope_audit_2026-12-06.md；"
        "生产者 ops/audit_files.py:199 的 --md-out 默认按日期命名，故错位而非缺 md",
    ),
    "model_v1_metrics.json": (
        "豁免", "md 已存在（变体名）+程序产物",
        "人类可读版本 reports/model_v1_2026.md；生产者 model/cli.py:416 + model/config.py:48，"
        "历史 NaN 事故记录在 reports/incidents.md:28",
    ),
    "oos_ledger_2026_results.json": (
        "豁免", "机器池",
        "人类可读版本 reports/oos_ledger_2026.md；全库数十个脚本把它当输入池（research/*、scripts/*、strategy_lab/*）",
    ),
    "original_amv_multi_strategy_20260905.json": (
        "豁免", "md 已存在（_report 后缀）",
        "同名人类可读版本 reports/original_amv_multi_strategy_20260905_report.md",
    ),
    "qwen_probe_baseline_20261206.json": (
        "豁免", "文档覆盖",
        "基线三指标写进 docs/特调模型路线.md 基线列，并留痕 reports/decisions_log.md:49（2026-12-06 08:23 行）",
    ),
    "qwen_probe_full_1.json": (
        "豁免", "md 已存在（变体名）",
        "reports/qwen_probe_2026-12-05.md:22 引用两次独立运行结果相等（a==b True）",
    ),
    "qwen_probe_full_2.json": (
        "豁免", "md 已存在（变体名）",
        "reports/qwen_probe_2026-12-05.md:22 同一条证据；两份 json 互为重复性凭证",
    ),
    "qwen_probe_latest.json": (
        "豁免", "指针文件",
        "qwen_tuning/model_probe.py:431 的默认输出，每次覆盖、内容与 full_1 等同（counts json10/tool8/extract6）",
    ),
}

# 前缀命中阈值：md 与 json 词干共享至少这么长的前缀，才列为「候选 md」
PREFIX_MIN = 8


def is_paired(jp: Path) -> bool:
    return jp.with_suffix(".md").exists()


def unpaired_json(reports: Path = REPORTS) -> list[Path]:
    out = []
    for jp in sorted(reports.glob("*.json")):
        if jp.name.startswith("_"):
            continue
        if is_paired(jp):
            continue
        out.append(jp)
    return out


def _stems(name: str) -> str:
    return Path(name).stem


def _corpus(paths: list[Path]) -> list[tuple[Path, str]]:
    out = []
    for p in paths:
        try:
            out.append((p, p.read_text(encoding="utf-8", errors="ignore")))
        except OSError:
            continue
    return out


# 只扫这些目录下的 py：虚拟环境（.venv / .venv-qwen / .venv-torch）一律不进，
# 否则 rglob 会把 venv 里几万个 py 读一遍，跑一次要十几分钟。
CODE_DIRS = ("core", "backtest", "strategy", "strategy_lab", "ai_selector", "pipeline",
             "data_sources", "ops", "research", "scripts", "tests", "utils", "model",
             "qwen_tuning", "factor_discovery", "ml_factor", "simulation", "swarm",
             "orchestration", "webui", "diagnostics", "sidechain", "knowledge_base")


def _py_files() -> list[Path]:
    files = [p for p in PROJECT_ROOT.glob("*.py")]
    for d in CODE_DIRS:
        sub = PROJECT_ROOT / d
        if sub.is_dir():
            files.extend(sub.rglob("*.py"))
    me = Path(__file__).resolve()
    return [p for p in files if p.resolve() != me]


def collect(reports: Path = REPORTS) -> list[dict]:
    py_files = _py_files()
    md_files = [p for p in reports.glob("*.md") if not p.name.startswith("_")]
    py_corpus = _corpus(py_files)
    md_corpus = _corpus(md_files)
    md_stems = {_stems(p.name): p for p in md_files}

    rows = []
    for jp in unpaired_json(reports):
        stem = _stems(jp.name)
        st = jp.stat()
        refs_py = [str(p.relative_to(PROJECT_ROOT)) for p, txt in py_corpus if jp.name in txt]
        cites_md = []
        for p, txt in md_corpus:
            idx = txt.find(jp.name)
            if idx < 0:
                continue
            line = txt.count("\n", 0, idx) + 1
            cites_md.append(f"{p.name}:{line}")
        alias_md = []
        for mstem, mp in md_stems.items():
            n = 0
            while n < len(mstem) and n < len(stem) and mstem[n] == stem[n]:
                n += 1
            if n >= PREFIX_MIN:
                alias_md.append(mp.name)
        verdict, category, evidence = JUDGMENTS.get(
            jp.name, ("应补 md", "未登记", "判定表未登记，按保守口径先算应补 md"))
        rows.append({
            "json": jp.name,
            "verdict": verdict,
            "category": category,
            "evidence": evidence,
            "size": st.st_size,
            "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
            "refs_py": refs_py,
            "cites_md": cites_md,
            "alias_md": sorted(alias_md),
            "registered": jp.name in JUDGMENTS,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    exempt = [r for r in rows if r["verdict"] == "豁免"]
    missing = [r for r in rows if r["verdict"] == "应补 md"]
    by_cat: dict[str, int] = {}
    for r in exempt:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
    all_json = [p for p in REPORTS.glob("*.json") if not p.name.startswith("_")]
    paired = len(all_json) - len(rows)
    return {
        "total": len(rows),
        "total_json": len(all_json),
        "paired": paired,
        "exempt": len(exempt),
        "missing": len(missing),
        "missing_names": [r["json"] for r in missing],
        "unregistered": len([r for r in rows if not r["registered"]]),
        "exempt_categories": by_cat,
        "with_md_elsewhere": len([r for r in exempt if r["alias_md"]]),
        "read_by_py": len([r for r in exempt if r["refs_py"]]),
        "cited_in_md": len([r for r in exempt if r["cites_md"]])
    }


def render(rows: list[dict], command: str) -> str:
    s = summarize(rows)
    lines = [
        "# 无 md 的 json 报告盘点：逐份判定「生成物无需 md / 应补 md」（2026）",
        "",
        f"> 自动生成，勿手改。重跑：`{command}`",
        f"> 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "> 只读：不写既有报告、不改 json、不重跑回测；本文是本脚本唯一的新增产物。",
        "",
        "## 一句话",
        "",
        f"- `reports/*.json` 共 **{s['total_json']}** 份（不含 `_` 前缀）：成对 {s['paired']}、"
        f"无同名 md **{s['total']}**。无同名 md 的这 {s['total']} 份里，"
        f"**豁免 {s['exempt']}**、**应补 md {s['missing']}**、未登记 {s['unregistered']}。",
        f"- 豁免的 {s['exempt']} 份中：有同名/变体名 md 可对上的 {s['with_md_elsewhere']} 份、"
        f"被 py 引用（含常量/注释/读取）的 {s['read_by_py']} 份、被 md 点名引用的 {s['cited_in_md']} 份——"
        "「无同名 md」不等于「没人读」。",
        f"- 真正只有 json、没有人类可读版本的：**{', '.join(s['missing_names']) or '无'}**。",
        "",
        "## 判定口径",
        "",
        "- **豁免（生成物无需 md）**：机器可读证据/快照且人读摘要已在别处；或被 py 直接读取；"
        "或指针文件（每次覆盖）；或子轮次产物（命令与结论在父报告）；或已被后续结果取代的可追溯记录。",
        "- **应补 md**：有独立结论、无人类可读版本、也不被程序当输入，结论只活在 json 里。",
        "- 未登记的新文件按「应补 md」保守处理，避免漏报。",
        "",
        f"## 全部 {s['total']} 份逐份判定",
        "",
        "| # | json | 判定 | 细目 | 证据（仓库内可复核） | 反向线索 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for i, r in enumerate(rows, 1):
        hints = []
        if r["refs_py"]:
            hints.append(f"py 引用 {len(r['refs_py'])} 处")
        if r["cites_md"]:
            hints.append(f"md 提及 {', '.join(r['cites_md'][:2])}")
        if r["alias_md"]:
            hints.append(f"候选 md {', '.join(r['alias_md'][:2])}")
        hint = "；".join(hints) or "—"
        verdict = r["verdict"] + ("（未登记）" if not r["registered"] else "")
        lines.append(f"| {i} | `{r['json']}` | {verdict} | {r['category']} | {r['evidence']} | {hint} |")

    if s["missing"]:
        lines += ["", "## 应补 md 的清单（按优先级）", ""]
        for i, r in enumerate([x for x in rows if x["verdict"] == "应补 md"], 1):
            lines.append(f"{i}. `{r['json']}`（{r['size'] / 1024:.1f} KB，mtime {r['mtime']}）——"
                         f"{r['evidence']}")
        lines += [
            "",
            "补的方式：另写同名 md（结论 + 口径 + 重跑命令），**不改 json、不改历史报告**；"
            "等 md 落盘后本脚本重跑会自动从「应补」掉到「成对」，无需维护名单。",
        ]

    lines += [
        "",
        "## 口径备注",
        "",
        "- 本盘点**不重命名、不补写**任何历史报告：`files_scope_audit_2026.json`、"
        "`original_amv_multi_strategy_20260905.json` 这类「md 已存在但命名错位」的，"
        "只登记事实，改名属改历史交付物，需用户点头。",
        "- 「无 md 的 json」数量对不上时以本脚本为准（`ops/check_report_sync.py` 只算数量，"
        "本脚本给判定）；两边口径都是「同词干 md 存在即算成对」。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="无 md 的 json 报告盘点（q-381）")
    ap.add_argument("--md-out", default=str(DEFAULT_MD.relative_to(PROJECT_ROOT)),
                    help="报告落盘路径（默认 reports/report_pairs_audit_2026.md）")
    ap.add_argument("--json", action="store_true", help="额外把明细打成 JSON 到 stdout")
    args = ap.parse_args(argv)

    rows = collect()
    md_out = PROJECT_ROOT / args.md_out
    md_out.write_text(render(rows, ".venv\\Scripts\\python.exe scripts\\report_pairs_audit.py"), encoding="utf-8")
    s = summarize(rows)
    if args.json:
        print(json.dumps({"summary": s, "rows": rows}, ensure_ascii=False, indent=2))
    else:
        print(f"无 md 的 json {s['total']}｜豁免 {s['exempt']}｜应补 md {s['missing']}｜未登记 {s['unregistered']}")
        for n in s["missing_names"]:
            print(f"  应补：{n}")
        print(f"报告：{md_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
