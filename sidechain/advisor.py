"""归档之后让 qwen4 读结果做调优，产出下一轮的候选与淘汰建议。

输入三样：
1. Z 哥战法提示词（只读 ai_selector/ai_prompt_builder.py 的 SYSTEM_PROMPT，不修改原文）；
2. 当前侧链因子库与它们的回测表现；
3. 最近一轮归档报告（谁赚了、谁亏了、为什么被拒）。

输出的新因子走同一套 schema 校验与结构去重，直接进 registry 当作下一轮候选；
被判定该淘汰的因子只标记 rejected（保留历史），不物理删除。

GPU 冲突处理：训练在 train/eval/baseline 阶段时显存被学生占着，直接跳过本轮，
等下一轮再问；只有老师在线或训练没跑时才调用。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sidechain.registry import SC_ROOT, Registry, now

ADVISOR_DIR = SC_ROOT / "advisor"
HEARTBEAT = SC_ROOT / "loop.json"
TRAIN_HEARTBEAT = (
    Path(__file__).resolve().parents[1]
    / "data" / "reports" / "qwen_tuning" / "self_train"
    / "run_20261205_0848" / "heartbeat.json"
)
BUSY_STAGES = {"train", "eval", "baseline", "teacher"}

SYSTEM_EXTRA = """\n\n你现在做的是“因子库调优”，不是选股讲解。
任务：根据已有因子的真实回测表现，给出下一批值得测试的因子，以及应该淘汰的因子。
硬性要求：
1. expression 只能使用字段 open/high/low/close/volume/amount/turnover/market_cap/vwap/ret/amplitude；
2. 只能使用函数 abs/log/sign/sqrt/rank/ts_rank/delay/delta/pct_change/ts_mean/ts_sum/ts_std/ts_min/ts_max/zscore/ts_corr/max/min/where/greater/less；
3. 窗口参数必须是 1~250 的整数；
4. 不要重复已有结构（只改常数/窗口不算新因子）；
5. 每个新因子要说清它对应战法里的哪条规则，以及预期方向。
只输出一个 JSON，不要解释：{"keep":["id"],"drop":[{"id":"","reason":""}],
"new_factors":[{"name":"","expression":"","direction":1,"hypothesis":"","rationale":""}],
"combos":[{"a":"表达式A","b":"表达式B","op":"mean|mul|diff|max|gate","reason":""}]}"""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def gpu_free() -> tuple[bool, str]:
    """qwen4 老师是否可用。

    老师的生命周期由训练循环管着：每轮 teacher_sampling 前 teacher_up() 拉起，
    采样完 stop_port(8081) 关掉。所以外部自己起一个实例会被杀掉，正解是
    “8081 活着就直接用，不活着就等下一轮老师窗口”。
    """
    try:
        import requests

        if requests.get("http://127.0.0.1:8081/health", timeout=2).status_code == 200:
            return True, "qwen4 在线"
    except Exception:  # noqa: BLE001
        pass
    beat = _read_json(TRAIN_HEARTBEAT)
    stage = str(beat.get("stage", "")).lower()
    if stage == "teacher_sampling":
        return False, "训练正在用老师采样，下一轮窗口再调"
    if stage in BUSY_STAGES:
        return False, f"训练阶段 {stage}，老师已关闭"
    return False, "qwen4 未运行（可手动启动 8081）"


def zhanfa_prompt(limit: int = 2600) -> str:
    """读 Z 哥战法提示词（只读），截到能塞进 4B 上下文的长度。"""
    try:
        from ai_selector.ai_prompt_builder import SYSTEM_PROMPT

        text = SYSTEM_PROMPT.strip()
    except Exception:  # noqa: BLE001
        path = Path(__file__).resolve().parents[1] / "ai_selector" / "ai_prompt_builder.py"
        text = ""
        if path.exists():
            m = re.search(r'SYSTEM_PROMPT\s*=\s*"""(.*?)"""', path.read_text(encoding="utf-8", errors="replace"), re.S)
            text = (m.group(1) if m else "").strip()
    return text[:limit]


def build_context(registry: Registry, round_no: int) -> str:
    latest = sorted((SC_ROOT / "archive").glob("round_*"), key=lambda p: p.name)
    archive = ""
    if latest:
        payload = _read_json(latest[-1] / "round.json")
        rows = []
        for r in (payload.get("results") or [])[:5]:
            m = r.get("metrics") or {}
            rows.append(
                f"- {r.get('name')} [{r.get('status')}] 年化{(m.get('annual_return') or 0) * 100:.0f}% "
                f"回撤{(m.get('max_drawdown') or 0) * 100:.0f}% 胜率{(m.get('win_rate') or 0) * 100:.0f}% "
                f"笔数{m.get('trades')} 分{r.get('score')} 式:{str(r.get('expression'))[:90]}"
            )
        archive = "\n".join(rows)

    lib = []
    for item in sorted(registry.items.values(), key=lambda i: -float((i.get("metrics") or {}).get("score") or 0))[:8]:
        lib.append(
            f"- {item.get('id')} [{item.get('status')}] 分{(item.get('metrics') or {}).get('score')} "
            f"{item.get('name')} 式:{str(item.get('expression'))[:90]}"
        )

    return (
        f"【战法要点】\n{zhanfa_prompt(700)}\n\n"
        f"【上轮回测】\n{archive or '（暂无）'}\n\n"
        f"【因子库】\n" + ("\n".join(lib) if lib else "（空）") + f"\n\n给第 {round_no + 1} 轮建议。"
    )


def _parse(text: str) -> dict[str, Any]:
    from qwen_tuning.tasks import parse_json_object

    try:
        obj = parse_json_object(text)
    except Exception:  # noqa: BLE001
        return {}
    return obj if isinstance(obj, dict) else {}


def apply_suggestions(registry: Registry, data: dict[str, Any], round_no: int) -> dict[str, Any]:
    """新因子入候选、建议淘汰的标记 rejected。全部经过 schema 与结构去重。"""
    from qwen_tuning.scoring import check_expression, structural_key
    from qwen_tuning.tasks import validate_factor_expr

    added: list[str] = []
    dropped: list[str] = []
    rejected: list[str] = []

    existing_struct = registry.structures()
    for idx, obj in enumerate(data.get("new_factors") or [], 1):
        if not isinstance(obj, dict):
            continue
        if validate_factor_expr(obj):
            rejected.append(f"{obj.get('name', '?')}: schema 不合法")
            continue
        expr = str(obj["expression"]).strip()
        detail = check_expression(expr)
        if not (detail.get("eval_ok") and detail.get("nonconstant")):
            rejected.append(f"{obj.get('name', '?')}: 求值失败或常量")
            continue
        struct = structural_key(expr)
        if struct in existing_struct:
            rejected.append(f"{obj.get('name', '?')}: 结构重复")
            continue
        existing_struct.add(struct)
        item_id = f"adv{round_no + 1:03d}_{idx:02d}_{str(obj.get('name') or 'adv')[:24]}"
        registry.upsert(
            item_id=item_id,
            name=str(obj.get("name") or "adv_factor"),
            expression=expr,
            direction=int(obj.get("direction") or 1),
            kind="zhanfa",
            parents=[],
            source="qwen4_zhanfa",
            structure=struct,
            status="proposed",
            note=str(obj.get("rationale") or "")[:200],
        )
        added.append(item_id)

    for idx, obj in enumerate(data.get("combos") or [], 1):
        if not isinstance(obj, dict):
            continue
        a, b, op = str(obj.get("a", "")).strip(), str(obj.get("b", "")).strip(), str(obj.get("op", "mean"))
        if not a or not b:
            continue
        from sidechain.combine import OPS, _wrap

        if op not in OPS:
            continue
        expr = OPS[op](_wrap(a), _wrap(b))
        detail = check_expression(expr)
        if not (detail.get("eval_ok") and detail.get("nonconstant")):
            rejected.append(f"combo {op}: 求值失败")
            continue
        struct = structural_key(expr)
        if struct in existing_struct:
            continue
        existing_struct.add(struct)
        item_id = f"advc{round_no + 1:03d}_{idx:02d}"
        registry.upsert(
            item_id=item_id, name=f"adv_combo_{op}_{idx:02d}", expression=expr,
            direction=1, kind="combo", parents=[a, b], source="qwen4_zhanfa",
            structure=struct, status="proposed", note=str(obj.get("reason") or "")[:200],
        )
        added.append(item_id)

    for obj in data.get("drop") or []:
        if not isinstance(obj, dict):
            continue
        ref = str(obj.get("id", "")).strip()
        if not ref:
            continue
        target = registry.get(ref)
        if target is None:
            # qwen4 常拿因子名（而不是 r005_03_xxx 这种 id）来点名淘汰
            same = [i for i in registry.items.values() if str(i.get("name", "")) == ref]
            if not same:
                same = [i for i in registry.items.values() if ref and str(i.get("name", "")).startswith(ref)]
            if len(same) == 1:
                target = same[0]
        if target and registry.set_status(str(target["id"]), "rejected",
                                          f"qwen4 调优: {obj.get('reason', '')}"[:200]):
            dropped.append(str(target["id"]))

    return {"added": added, "dropped": dropped, "rejected": rejected}


def wait_for_teacher(seconds: int, interval: int = 10) -> tuple[bool, str]:
    """训练循环每轮只在 teacher_sampling 阶段开 8081，这里等那个窗口。"""
    import time

    deadline = time.time() + max(0, seconds)
    while True:
        ok, reason = gpu_free()
        if ok:
            return True, reason
        if time.time() >= deadline:
            return False, reason
        time.sleep(interval)


def run_advisor(round_no: int, *, force: bool = False, backend: str = "local",
                wait_s: int = 0) -> dict[str, Any]:
    """跑一次调优，返回结果并落盘 advisor/round_XXX.json。"""
    ok, stage = gpu_free()
    if not ok and wait_s > 0:
        ok, stage = wait_for_teacher(wait_s)
    if not ok and not force:
        payload = {"round": round_no, "at": now(), "skipped": True, "reason": stage}
        _write(payload, round_no)
        return payload

    registry = Registry()
    prompt = build_context(registry, round_no)
    raw = ""
    data: dict[str, Any] = {}
    try:
        from utils.llm_client import LLMClient

        if backend == "local":
            client = LLMClient(provider="local", base_url="http://127.0.0.1:8081/v1", model="qwen4",
                               timeout=480, max_tokens=1600)
        else:
            client = LLMClient(timeout=480, max_tokens=1600)
        system = zhanfa_prompt(1000) + SYSTEM_EXTRA
        resp = client.chat(
            prompt, system=system, json_object=True, temperature=0.4, max_tokens=1600,
        )
        raw = resp.content or ""
        data = _parse(raw)
        if not data:
            # 只给一次纠正机会：明确告诉它上一次不是合法 JSON
            fix = "上一次输出不是合法 JSON（可能被截断或夹了解释）。只输出一个 JSON 对象，" \
                  "不要解释、不要代码围栏；new_factors 最多 2 条，combos 最多 2 条。"
            resp = client.chat(prompt + "\n\n" + fix, system=system, json_object=True,
                               temperature=0.2, max_tokens=1200)
            raw = (raw + "\n---retry---\n" + (resp.content or ""))[:2400]
            data = _parse(resp.content or "")
    except Exception as exc:  # noqa: BLE001 - 老师没起来/超时都不该中断侧链
        payload = {"round": round_no, "at": now(), "ok": False,
                   "error": f"{type(exc).__name__}: {exc}", "raw": raw[:1200]}
        _write(payload, round_no)
        return payload

    reg = Registry()
    result = apply_suggestions(reg, data, round_no) if data else {"added": [], "dropped": [], "rejected": ["没有解析出 JSON"]}
    reg.save()  # 必须存盘：apply_suggestions 只改内存，不 save 的话候选会丢
    payload = {
        "round": round_no, "at": now(), "ok": bool(data),
        "keep": data.get("keep") or [],
        "raw_new": len(data.get("new_factors") or []),
        "raw_combos": len(data.get("combos") or []),
        **result,
        "promoted_now": len(reg.promoted()),
        "raw": "" if data else raw[:1200],
        "suggest": {"new_factors": data.get("new_factors") or [], "combos": data.get("combos") or [], "drop": data.get("drop") or []} if data else {},
    }
    _write(payload, round_no)
    return payload


def _write(payload: dict[str, Any], round_no: int) -> None:
    ADVISOR_DIR.mkdir(parents=True, exist_ok=True)
    path = ADVISOR_DIR / f"round_{round_no:03d}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def pending_candidates(registry: Registry, limit: int = 6) -> list[dict[str, Any]]:
    """qwen4 建议出来的、还没回测过的候选，下一轮优先测。"""
    rows = [i for i in registry.items.values() if i.get("status") == "proposed" and i.get("source") == "qwen4_zhanfa"]
    rows.sort(key=lambda i: i.get("created_at", ""))
    out = []
    for item in rows[:limit]:
        out.append({
            "expression": item["expression"],
            "structure": item.get("structure", ""),
            "name": item.get("name", "adv"),
            "direction": item.get("direction", 1),
            "kind": item.get("kind", "zhanfa"),
            "op": "",
            "parents": item.get("parents") or [],
            "source": "qwen4_zhanfa",
            "registry_id": item["id"],
        })
    return out


__all__ = ["run_advisor", "pending_candidates", "gpu_free", "zhanfa_prompt", "build_context"]
