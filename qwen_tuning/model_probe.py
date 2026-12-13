"""特调模型探针：一条命令测 JSON 合法率 / 工具调用成功率 / 抽取 F1（替代饱和综合分）。

    .venv-qwen\\Scripts\\python.exe -m qwen_tuning.model_probe --limit-json 10 --limit-tool 8 --limit-extract 6

- 贪心解码（do_sample=False），同一输入两次生成必须逐字相同，否则结果不可比；
- adapter 缺失自动回退基座，结果标 adapter_used=false；只测量，不改 control.json。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = r"D:\Models\Qwen3.5-4B"
DEFAULT_ADAPTER = PROJECT_ROOT / "data" / "models" / "qwen_tuning" / "qwen35_4b_lora"
DEFAULT_VAL = PROJECT_ROOT / "data" / "qwen_tuning" / "val.jsonl"
DEFAULT_TRAIN = PROJECT_ROOT / "data" / "qwen_tuning" / "train.jsonl"

EXTRACT_FIELDS = ("event_type", "direction", "amount_yuan", "ratio_pct", "horizon_days")

# (请求, 期望工具名, 必填参数, 参数里必须出现的片段)
TOOL_PROBES: list[tuple[str, str, tuple[str, ...], dict[str, str]]] = [
    ("帮我看下贵州茅台 600519 现在的价格和涨跌幅", "tdx_quote", ("code",), {"code": "600519"}),
    ("拉一下平安银行 000001 最近 60 根日 K 线", "tdx_kline", ("code",), {"code": "000001"}),
    ("查 600519 的市净率和净资产", "tdx_finance", ("code",), {"code": "600519"}),
    ("上证指数现在多少点", "tdx_index_quote", ("code",), {}),
    ("600519 今天换手率是多少", "tdx_turnover", ("code",), {"code": "600519"}),
    ("帮我校验因子表达式 rank(close/ma20)", "validate_factor", ("expression",), {}),
    ("看看最近一轮训练已经产出过哪些因子", "factor_history", (), {}),
    ("当前训练是不是暂停了，跑到第几轮", "training_status", (), {}),
]

TOOL_SYSTEM = (
    "你是“知行量化”A 股研究系统的工具调度器。\n"
    "需要调用工具时，只输出一行，格式严格为：\n"
    '<tool_call>{"name": "工具名", "arguments": {参数键: 参数值}}</tool_call>\n'
    "不要输出解释，不要输出 Markdown。可用工具：\n"
)

def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not Path(path).exists():
        return rows
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows

def resolve_adapter(path: str | Path | None) -> tuple[str | None, bool]:
    """adapter 存在就用，缺失就返回 None（回退基座）。"""
    if path and Path(path).is_dir() and any(Path(path).glob("adapter_*")):
        return str(path), True
    return None, False

def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None

def values_match(gold: Any, pred: Any) -> bool:
    """数值按 1% 相对容差，其余按去空白小写字符串全等；None 不参与。"""
    g, p = _as_number(gold), _as_number(pred)
    if g is not None and p is not None:
        return abs(g - p) <= max(1e-6, abs(g) * 0.01)
    if gold is None or pred is None:
        return False
    norm = lambda v: re.sub(r"\s+", "", str(v)).lower()
    return norm(gold) == norm(pred)

def score_json_outputs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """records: [{parsed: dict|None, schema_ok: bool|None}]"""
    n = len(records)
    valid = sum(1 for r in records if isinstance(r.get("parsed"), dict))
    schema = sum(1 for r in records if r.get("schema_ok") is True)
    return {
        "n": n,
        "json_valid": valid,
        "json_valid_rate": round(valid / n, 4) if n else 0.0,
        "schema_pass": schema,
        "schema_pass_rate": round(schema / n, 4) if n else 0.0,
    }


_FENCE_RE = re.compile(r"^```(?:json)?\s*|```\s*$", re.M)


def _has_unterminated_string(body: str) -> bool:
    in_str = False
    escaped = False
    for ch in body:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
    return in_str


def classify_json_failure(text: str) -> str:
    """给一条「不是合法 JSON」的模型输出归因，用于下一轮修数据/修提示词。

    只用纯字符串规则，不猜语义。类别：
      empty               空输出
      no_object           压根没出现 `{`（答成自然语言）
      truncated           末尾不是 } 或 ]（撞上 max_new_tokens，主因）
      unterminated_string 括号闭合了但引号没闭合
      trailing_comma      `,}` 或 `,]`
      single_quotes       用单引号当键
      other               以上都不是
    """
    raw = (text or "").strip()
    if not raw:
        return "empty"
    body = _FENCE_RE.sub("", raw).strip()
    if "{" not in body:
        return "no_object"
    if not body.rstrip().endswith(("}", "]")):
        return "truncated"
    if _has_unterminated_string(body):
        return "unterminated_string"
    if re.search(r",\s*[}\]]", body):
        return "trailing_comma"
    if re.search(r"'[^'\n]{0,40}'\s*:", body):
        return "single_quotes"
    return "other"


def summarize_failures(failures: list[dict[str, Any]]) -> dict[str, int]:
    """把 failures 按 reason 汇总，方便一眼看出主因。"""
    out: dict[str, int] = {}
    for row in failures:
        reason = str(row.get("reason") or "other")
        out[reason] = out.get(reason, 0) + 1
    return out

def score_tool_output(parsed_calls: list[dict[str, Any]], expected_tool: str,
                      required: tuple[str, ...], fragments: dict[str, str]) -> dict[str, Any]:
    """只看第一条调用：名字对 + 必填参数齐全 + 关键片段命中，全中才算成功。"""
    if not parsed_calls:
        return {"ok": False, "detail": "无 tool_call"}
    call = parsed_calls[0] or {}
    name = str(call.get("name") or "")
    args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
    if name != expected_tool:
        return {"ok": False, "detail": f"工具名 {name!r} != {expected_tool!r}"}
    for key in required:
        if args.get(key) in (None, "", []):
            return {"ok": False, "detail": f"缺必填参数 {key}"}
    for key, needle in fragments.items():
        if needle not in str(args.get(key, "")):
            return {"ok": False, "detail": f"参数 {key}={args.get(key)!r} 不含 {needle}"}
    return {"ok": True, "detail": "ok"}

def extraction_f1(records: list[dict[str, Any]]) -> dict[str, Any]:
    """records: [{gold: dict, pred: dict|None}]；按 (字段, 值) 对做微平均。"""
    tp = pred_n = gold_n = 0
    for rec in records:
        gold = rec.get("gold") or {}
        pred = rec.get("pred") or {}
        for field in EXTRACT_FIELDS:
            g = gold.get(field)
            if g is None:
                continue
            gold_n += 1
            p = pred.get(field)
            if p is None:
                continue
            pred_n += 1
            if values_match(g, p):
                tp += 1
    precision = tp / pred_n if pred_n else 0.0
    recall = tp / gold_n if gold_n else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(records), "tp": tp, "pred_fields": pred_n, "gold_fields": gold_n,
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
    }

def build_json_tasks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"kind": "json", "task": r.get("task", ""), "messages": list(r.get("messages") or [])}
            for r in rows if r.get("messages")]

def build_extract_tasks(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for row in rows:
        if row.get("task") != "announcement_extract":
            continue
        messages = list(row.get("messages") or [])
        if len(messages) < 3:
            continue
        gold_text = str(messages[-1].get("content") or "")
        try:
            gold = json.loads(gold_text)
        except json.JSONDecodeError:
            continue
        tasks.append({"kind": "extract", "task": "announcement_extract",
                      "messages": messages[:-1], "gold": gold})
        if len(tasks) >= limit:
            break
    return tasks

def build_tool_tasks(limit: int) -> list[dict[str, Any]]:
    from qwen_tuning.agent_tools import TOOL_SPECS

    catalog = []
    for spec in TOOL_SPECS:
        fn = spec["function"]
        req = fn.get("parameters", {}).get("required") or []
        catalog.append(f"- {fn['name']}: {fn.get('description', '')}（必填：{', '.join(req) or '无'}）")
    system = TOOL_SYSTEM + "\n".join(catalog)
    tasks: list[dict[str, Any]] = []
    for prompt, tool, required, fragments in TOOL_PROBES[:limit]:
        tasks.append({"kind": "tool", "messages": [{"role": "system", "content": system},
                                                   {"role": "user", "content": prompt}],
                      "tool": tool, "required": required, "fragments": fragments})
    return tasks

def score_outputs(tasks: list[dict[str, Any]], outputs: list[str], *,
                  parse_json: Any = None, validate: Any = None,
                  parse_tool_calls: Any = None) -> dict[str, Any]:
    """把生成结果按三项指标打分。纯函数、不碰 torch，因此可无 GPU 单测。

    失败样本额外留「归因 + 原文片段」，下一轮改数据/改提示词靠它定位；
    但头条数字口径不变：JSON 合法率仍只认「解析出 dict」。
    """
    if parse_json is None or validate is None:
        from qwen_tuning.tasks import parse_json_object, validate_output
        parse_json = parse_json or parse_json_object
        validate = validate or validate_output
    if parse_tool_calls is None:
        from qwen_tuning.tool_loop import _parse_xml_calls
        parse_tool_calls = _parse_xml_calls

    json_records, tool_records, extract_records = [], [], []
    json_failures: list[dict[str, Any]] = []
    extract_failures: list[dict[str, Any]] = []
    tool_details = []
    for item, text in zip(tasks, outputs):
        if item["kind"] == "json":
            parsed: Any = None
            try:
                parsed = parse_json(text)
            except Exception:
                parsed = None
            schema_ok = None
            if isinstance(parsed, dict):
                try:
                    schema_ok = not validate(item["task"], parsed)
                except Exception:
                    schema_ok = False
            json_records.append({"parsed": parsed if isinstance(parsed, dict) else None,
                                 "schema_ok": schema_ok})
            # 只有「解析不出 dict」才算失败；schema 不过另算，分开记才看得清
            if not isinstance(parsed, dict):
                json_failures.append({
                    "task": item["task"],
                    "reason": classify_json_failure(text),
                    "chars": len(text),
                    "raw": text[:400],
                })
        elif item["kind"] == "tool":
            calls = parse_tool_calls(text)
            res = score_tool_output(calls, item["tool"], item["required"], item["fragments"])
            tool_records.append(res)
            tool_details.append({"expect": item["tool"], **res})
        else:
            pred = None
            try:
                pred = parse_json(text)
            except Exception:
                pred = None
            extract_records.append({"gold": item["gold"], "pred": pred if isinstance(pred, dict) else None})
            if not isinstance(pred, dict):
                extract_failures.append({
                    "reason": classify_json_failure(text),
                    "chars": len(text),
                    "raw": text[:400],
                })

    json_metrics = score_json_outputs(json_records)
    # 失败归因：下一轮改数据/改提示词靠这个，不再「知道错了但不知道为什么」
    json_metrics["fail_reasons"] = summarize_failures(json_failures)
    json_metrics["failures"] = json_failures
    tool_ok = sum(1 for r in tool_records if r["ok"])
    extraction = extraction_f1(extract_records)
    extraction["fail_reasons"] = summarize_failures(extract_failures)
    extraction["failures"] = extract_failures
    return {
        "counts": {"json": len(json_records), "tool": len(tool_records), "extract": len(extract_records)},
        "json": json_metrics,
        "tool": {"n": len(tool_records), "ok": tool_ok,
                 "ok_rate": round(tool_ok / len(tool_records), 4) if tool_records else 0.0,
                 "details": tool_details},
        "extract": extraction,
    }


def output_budget(item: dict[str, Any], max_new_tokens: int,
                  max_new_tokens_json: int | None = None) -> int:
    """单条样本的生成预算。

    json 单独给预算：val 里 10 条 kb_qa 金标中位 280 字符，最长 564 字符，
    192 token 根本装不下 4/10 条（见 reports/qwen_probe_budget_audit.md），
    旧 0.700 有一部分是「截断」而不是「不会」。
    """
    if item["kind"] == "extract":
        return max(max_new_tokens, 420)
    if item["kind"] == "json" and max_new_tokens_json:
        return max(max_new_tokens, max_new_tokens_json)
    return max_new_tokens


def run_probe(*, base: str, adapter: str | Path | None, limit_json: int, limit_tool: int,
              limit_extract: int, max_new_tokens: int, check_determinism: bool = True,
              max_new_tokens_json: int | None = None,
              val_path: str | Path | None = None,
              train_path: str | Path | None = None) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    from qwen_tuning.evaluate import _generate

    if not torch.cuda.is_available():
        raise SystemExit("探针需要 CUDA；CPU 跑 4B 太慢")

    adapter_path, adapter_used = resolve_adapter(adapter)
    # 默认仍读 build_dataset 的静态集；批量特调会传入三切分后的 train/val。
    tasks = build_json_tasks(read_jsonl(Path(val_path) if val_path else DEFAULT_VAL, limit_json))
    tasks += build_tool_tasks(limit_tool)
    tasks += build_extract_tasks(read_jsonl(Path(train_path) if train_path else DEFAULT_TRAIN),
                                 limit_extract)
    if not tasks:
        raise SystemExit("没有可用探针样本，检查 data/qwen_tuning/")

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        base, trust_remote_code=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True),
        dtype=torch.float16, device_map={"": 0},
        attn_implementation="sdpa", use_kernels=False,
        disable_mmap=True,  # Windows 上 safetensors 0.8 的 pread 后端报 os error 6
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    outputs: list[str] = []
    for item in tasks:
        outputs.append(_generate(model, tokenizer, item["messages"],
                                 output_budget(item, max_new_tokens, max_new_tokens_json)))

    determinism = {"checked": 0, "identical": 0}
    if check_determinism and tasks:
        for item, first in list(zip(tasks, outputs))[:3]:
            again = _generate(model, tokenizer, item["messages"],
                              output_budget(item, max_new_tokens, max_new_tokens_json))
            determinism["checked"] += 1
            determinism["identical"] += int(again == first)

    scored = score_outputs(tasks, outputs)
    return {
        "model": {"base": base, "adapter": adapter_path, "adapter_used": adapter_used,
                  "greedy": True, "max_new_tokens": max_new_tokens,
                  "max_new_tokens_json": max_new_tokens_json or max_new_tokens},
        **scored,
        "determinism": determinism,
    }


def format_summary(result: dict[str, Any]) -> str:
    j, t, e = result["json"], result["tool"], result["extract"]
    det = result["determinism"]
    reasons = j.get("fail_reasons") or {}
    reason_line = ("失败归因: " + ", ".join(f"{k}×{v}" for k, v in reasons.items())) if reasons else None
    lines = [
        f"JSON 合法率: {j['json_valid_rate']:.3f} ({j['json_valid']}/{j['n']}) | schema 通过率: {j['schema_pass_rate']:.3f}",
        f"工具调用成功率: {t['ok_rate']:.3f} ({t['ok']}/{t['n']})",
        f"抽取 F1: {e['f1']:.4f} (P {e['precision']:.4f} / R {e['recall']:.4f}, n={e['n']})",
        f"determinism: {det['identical']}/{det['checked']} 次生成逐字一致",
        f"adapter: {result['model']['adapter'] or '（缺失，已回退基座）'} | base: {result['model']['base']}",
    ]
    if reason_line:
        lines.insert(1, reason_line)
    return "\n".join(lines)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="特调模型三项指标基线探针")
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--limit-json", type=int, default=10)
    parser.add_argument("--limit-tool", type=int, default=8)
    parser.add_argument("--limit-extract", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-new-tokens-json", type=int, default=448,
                        help="json 类样本单独预算；默认 448，192 是旧口径（装不下 4/10 条金标）")
    parser.add_argument("--no-determinism", action="store_true")
    parser.add_argument("--out", default="", help="结果 JSON 路径；默认 reports/qwen_probe_latest.json")
    parser.add_argument("--val", default="", help="json 类样本来源；默认 data/qwen_tuning/val.jsonl")
    parser.add_argument("--train", default="", help="抽取类样本来源；默认 data/qwen_tuning/train.jsonl")
    args = parser.parse_args(argv)

    result = run_probe(base=args.base, adapter=args.adapter, limit_json=args.limit_json,
                       limit_tool=args.limit_tool, limit_extract=args.limit_extract,
                       max_new_tokens=args.max_new_tokens,
                       check_determinism=not args.no_determinism,
                       max_new_tokens_json=args.max_new_tokens_json,
                       val_path=args.val or None, train_path=args.train or None)
    print(format_summary(result))
    out = Path(args.out) if args.out else PROJECT_ROOT / "reports" / "qwen_probe_latest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"saved: {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
