r"""把自训练的原始产物变成"能看懂的成果"。

数据来源（都在 run 目录里，只读不改）：
    rounds.jsonl          每轮一行：teacher_samples / eval / promoted / elapsed_s
    eval_round_NN.json    该轮验证集评测：n / json / schema / by_task / failures
    train_round_NN.jsonl  该轮训练样本：messages 里 assistant 产出的因子 JSON

对外提供三类输出：
    build_history()   给网页看板：每轮明细 + 该轮因子 + 汇总统计
    build_train_text()给 chatbot：一条能直接发微信的纯文本摘要
    summary()         给状态接口用的轻量统计

用法：
    .\.venv\Scripts\python.exe -m qwen_tuning.train_report
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from qwen_tuning.live_monitor import RUN_ROOT, latest_run

FACTOR_KEYS = ("name", "expression", "hypothesis", "direction", "rationale")
EXPR_LIMIT = 140


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return rows


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """assistant 有时会在 JSON 前后带解释，这里只抠第一个完整对象。"""
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                except Exception:  # noqa: BLE001
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def parse_factors(path: Path) -> list[dict[str, Any]]:
    """从一轮训练样本里抽出 model 产出的因子（去重、保序）。"""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in _read_jsonl(path):
        if row.get("task") and row["task"] != "factor_expr":
            continue
        msgs = row.get("messages") or []
        answer = ""
        for m in reversed(msgs):
            if m.get("role") == "assistant":
                answer = m.get("content") or ""
                break
        obj = _extract_json_object(answer)
        if not obj or not obj.get("expression"):
            continue
        expr = str(obj.get("expression")).strip()
        if not expr or expr in seen:
            continue
        seen.add(expr)
        item = {k: obj.get(k) for k in FACTOR_KEYS}
        item["expression"] = expr
        name = item.get("name")
        item["name"] = str(name).strip() if name else "(未命名)"
        item["direction"] = 1 if str(item.get("direction")) in ("1", "1.0", "True", "true") else -1
        out.append(item)
    return out


def load_round(run_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    n = row.get("round")
    eval_path = run_dir / f"eval_round_{int(n):02d}.json"
    train_path = run_dir / f"train_round_{int(n):02d}.jsonl"
    ev = _read_json(eval_path) or {}
    factors = parse_factors(train_path)
    ev_summary = row.get("eval") or {}
    quality = row.get("quality") or ev.get("quality") or {}
    return {
        "round": n,
        "started_at": row.get("started_at"),
        "teacher_samples": row.get("teacher_samples"),
        "elapsed_s": row.get("elapsed_s"),
        "promoted": bool(row.get("promoted")),
        "best": row.get("best"),
        "error": row.get("error"),
        "score": row.get("score") or {},
        "baseline_score": row.get("baseline_score"),
        "quality": quality,
        "eval": {
            "schema_rate": ev.get("schema_rate", ev_summary.get("schema_rate")),
            "json_rate": ev.get("json_rate", ev_summary.get("json_rate")),
            "n": ev.get("n"),
            "schema_valid": ev.get("schema_valid"),
            "failures": [
                {
                    "task": f.get("task"),
                    "type": f.get("type"),
                    "errors": (f.get("errors") or ([f["error"]] if f.get("error") else []))[:3],
                    "preview": str(f.get("output") or "")[:120].replace("\n", " "),
                }
                for f in (ev.get("failures") or [])[:3]
            ],
        },
        "factors": factors,
        "factors_count": len(factors),
    }


def _annotate_quality(rounds: list[dict[str, Any]]) -> None:
    """按时间顺序给每个因子打分：能不能求值、是不是只换了常数。"""
    try:
        from qwen_tuning.scoring import quality_score, synthetic_frame
    except Exception:  # noqa: BLE001 - 缺 pandas 时退化为不标注
        return
    frame = synthetic_frame()
    seen_s: set[str] = set()
    seen_e: set[str] = set()
    for item in rounds:
        scores: list[float] = []
        for f in item["factors"]:
            try:
                q = quality_score(f, frame, seen_s, seen_e)
            except Exception:  # noqa: BLE001
                continue
            f["quality"] = q["quality"]
            f["struct_novel"] = q["struct_novel"]
            f["eval_ok"] = q["eval_ok"]
            f["repeat"] = not q["struct_novel"]
            seen_s.add(q["struct_key"])
            seen_e.add(q["expr_norm"])
            scores.append(q["quality"])
        if scores:
            item["spot_quality"] = round(sum(scores) / len(scores), 4)
            item["spot_novelty"] = round(sum(1 for f in item["factors"] if f.get("struct_novel")) / len(item["factors"]), 4)


def load_rounds(run_dir: Path, annotate: bool = False) -> list[dict[str, Any]]:
    rows = _read_jsonl(run_dir / "rounds.jsonl")
    rounds = [load_round(run_dir, r) for r in rows if isinstance(r, dict) and r.get("round") is not None]
    if annotate:
        _annotate_quality(rounds)
    return rounds


def summary(run_dir: Path | None, rounds: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if run_dir is None:
        return {"rounds_total": 0, "promoted": 0, "factors_unique": 0, "avg_elapsed_s": None}
    rounds = rounds if rounds is not None else load_rounds(run_dir)
    exprs = {f["expression"] for r in rounds for f in r["factors"]}
    elapsed = [r["elapsed_s"] for r in rounds if isinstance(r.get("elapsed_s"), (int, float))]
    qualities = [r["spot_quality"] for r in rounds if isinstance(r.get("spot_quality"), (int, float))]
    novelties = [r["spot_novelty"] for r in rounds if isinstance(r.get("spot_novelty"), (int, float))]
    scores = [r["score"]["score"] for r in rounds if isinstance(r.get("score"), dict) and r["score"].get("score") is not None]
    return {
        "rounds_total": len(rounds),
        "promoted": sum(1 for r in rounds if r["promoted"] and r.get("baseline_score") is not None),
        "factors_unique": len(exprs),
        "factors_total": sum(r["factors_count"] for r in rounds),
        "avg_elapsed_s": round(sum(elapsed) / len(elapsed), 1) if elapsed else None,
        "quality_mean": round(sum(qualities) / len(qualities), 4) if qualities else None,
        "novelty_mean": round(sum(novelties) / len(novelties), 4) if novelties else None,
        "score_mean": round(sum(scores) / len(scores), 4) if scores else None,
        "last_round": rounds[-1]["round"] if rounds else None,
    }


def build_history(limit: int | None = 60) -> dict[str, Any]:
    run_dir = latest_run()
    if run_dir is None:
        return {"run_dir": None, "summary": summary(None), "rounds": []}
    rounds = load_rounds(run_dir, annotate=True)
    if limit:
        rounds = rounds[-limit:]
    return {
        "run_dir": run_dir.name,
        "summary": summary(run_dir, rounds),
        "rounds": list(reversed(rounds)),  # 最新的在最上面
    }


def _short(text: str | None, limit: int = EXPR_LIMIT) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


_STAGE_PLAIN = {
    "init": "初始化", "start": "刚启动", "baseline": "先测基准分",
    "teacher": "启动老师", "teacher_sampling": "35B 老师正在出因子",
    "train": "4B 学生正在学", "eval": "正在验证", "round_done": "刚跑完一轮",
    "done": "已结束",
}
MIN_GAIN = 0.02


def _cat_of(name: str, expr: str) -> str:
    """先看模型给因子起的名字，再看表达式里的字段/算子，粗分成人能看的类别。"""
    n = (name or "").lower()
    s = (expr or "").lower()
    if "turn" in n:
        return "换手"
    if "rev" in n:
        return "反转"
    if "mom" in n:
        return "动量"
    if "ma_" in n or "cross" in n:
        return "趋势"
    if "vol" in n or "amplitude" in n:
        return "波动率"
    if any(k in n for k in ("breakout", "dist", "high", "low", "range")):
        return "位置形态"
    if "turnover" in s:
        return "换手"
    if "volume" in s or "amount" in s:
        return "量能"
    if any(k in s for k in ("ts_std", "std(", "amplitude", "zscore", "vol")):
        return "波动率"
    if any(k in s for k in ("ts_max", "ts_min", "rank(", "high", "low", "dist", "gap")):
        return "位置形态"
    if any(k in s for k in ("pct_change", "ret", "moment", "rev")):
        return "动量反转"
    return "其他"


def build_train_text(rounds_back: int = 3, factors_back: int = 4) -> str:
    """给微信/网页 chatbot 的纯文本摘要：先说人话，再给数字。"""
    run_dir = latest_run()
    if run_dir is None:
        return "没找到自训练记录，先在项目里跑一轮 qwen_tuning.self_train。"

    rounds = load_rounds(run_dir, annotate=True)
    stats = summary(run_dir, rounds)
    beat = _read_json(run_dir / "heartbeat.json") or {}
    # watchdog 重启后心跳可能先写 round=0/baseline；已有轮次时以最后一轮为准，避免摘要头部倒退
    current_round = beat.get("round")
    if not isinstance(current_round, int) or current_round <= 0:
        current_round = stats.get("last_round") or "—"

    stage = _STAGE_PLAIN.get(beat.get("stage"), beat.get("stage") or "—")
    try:
        from qwen_tuning import train_control

        if train_control.load(run_dir).get("paused"):
            stage = "已暂停"
    except Exception:  # noqa: BLE001 - 摘要不能因为控制文件读失败而崩
        pass
    head = [f"Qwen 自训练 · 第 {current_round} 轮（{stage}）"]
    head.append(f"到今天跑了 {stats['rounds_total']} 轮，晋级 {stats['promoted']} 轮")
    if stats["avg_elapsed_s"]:
        head.append(f"平均每轮 {stats['avg_elapsed_s'] / 60:.1f} 分钟")
    head.append(
        f"评分是「格式 40% + 内容质量 60%」，综合分要比基准高 {MIN_GAIN:.2f} 才算晋级。"
    )

    recent_scores = [r["score"].get("score") for r in rounds[-6:] if isinstance(r.get("score"), dict)]
    if len(recent_scores) >= 3 and max(recent_scores) - min(recent_scores) < 1e-6:
        head.append(
            f"注意：最近 {len(recent_scores)} 轮综合分一模一样（{recent_scores[-1]:.4f}），"
            "训练出来的模型文件和上一轮完全相同，等于没学进新东西，晋级自然轮不到。"
        )

    recent = []
    for r in rounds[-rounds_back:][::-1]:
        rate = r["eval"].get("schema_rate")
        n = r.get("teacher_samples") or 0
        bits = []
        if isinstance(rate, (int, float)) and n:
            bits.append(f"格式合格 {round(rate * n)}/{n}")
        score = r["score"].get("score") if isinstance(r.get("score"), dict) else None
        base = r.get("baseline_score")
        if score is not None:
            bits.append(f"综合分 {score:.2f}")
        if isinstance(score, (int, float)) and isinstance(base, (int, float)):
            gap = score - base
            if gap < -1e-6:
                bits.append(f"比基准低 {abs(gap):.3f}")
            elif gap < 1e-6:
                bits.append("和基准打平")
            elif gap < MIN_GAIN:
                bits.append(f"比基准高 {gap:.3f}，还差 {MIN_GAIN - gap:.2f} 到晋级线")
            else:
                bits.append(f"比基准高 {gap:.3f}")
        mins = f"{r['elapsed_s'] / 60:.1f} 分钟" if isinstance(r["elapsed_s"], (int, float)) else "—"
        recent.append(
            f"· 第 {r['round']} 轮：老师出 {n} 个新因子，"
            + "，".join(bits) + f"，{mins}，{'晋级' if r['promoted'] else '未晋级'}"
        )

    latest = next((r for r in reversed(rounds) if r["factors"]), None)
    grouped: dict[str, list[dict[str, Any]]] = {}
    if latest:
        for f in latest["factors"][:factors_back]:
            grouped.setdefault(_cat_of(f.get("name"), f.get("expression")), []).append(f)
    factor_lines = []
    for cat, items in grouped.items():
        for f in items:
            factor_lines.append(f"· {cat}：{f['name']} → {_short(f['expression'], 70)}")

    parts = ["\n".join(head), "", "最近几轮：", "\n".join(recent) if recent else "（还没有完成轮次）"]
    if factor_lines:
        parts += ["", "最新一轮的因子（按类）：", "\n".join(factor_lines)]
    parts += ["", "看板：https://qwen-dashboard-6dm.pages.dev"]
    return "\n".join(parts)


if __name__ == "__main__":
    print(build_train_text())
