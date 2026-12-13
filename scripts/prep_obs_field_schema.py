"""三字段 schema 校验器（准备件 q-526，只读）。

给首条真实前瞻快照（2026-12-07 22:30 起落盘）和台账体检用的**到点即跑**工具：
不 import 生产快照脚本，只读台账 JSON，校验三个只观测/可选字段的结构与类型。

覆盖字段（口径以 ``pipeline/forward_ledger.py`` 模块文档为准）::

    predicted_cost        q-219/q-308；basket.codes 进内容哈希
    cadence_obs           q-472；只观测、不进内容哈希
    neutral_observational q-427；只观测、不进内容哈希

做的事：
1. 取最近 N 个交易日（默认 5）的所有台账行；
2. 逐字段算出**存在率**与**类型分布**（按 schema 叶子路径聚合）；
3. 逐行报红：缺字段（强制起点之后）、类型错、非空键为 null、跨字段对不上；
4. 附带 b-369 关心的口径：``turnover.today`` 为 null 时 ``degraded`` 必须为真且
   ``degraded_reason`` 说清；``predicted_cost.basket.codes`` 必须等于
   ``predictions.consensus`` 前 30；``cadence_obs`` 两档名单在换仓/建仓日同源。

「强制起点」：三个字段分别在 2026-12-07 前合入（q-219/q-427/q-472），早于该日期的行
没有这些键是**历史遗留**，只记 LEGACY 提示不报红；该日期及之后的行缺字段即 RED。
起点可用 ``--mandatory-from`` 覆盖。

用法::

    python scripts/prep_obs_field_schema.py                 # 人读表，最近 5 个交易日
    python scripts/prep_obs_field_schema.py --last 5 --json
    python scripts/prep_obs_field_schema.py --demo-bad      # 合成坏样本，看红线长什么样

退出码：0=无红线；1=有红线；2=台账读不了。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_LEDGER = Path("data") / "reports" / "forward_ledger" / "daily_snapshots.json"
#: 以脚本方式运行时把仓库根加进 sys.path，供 ``--demo-bad`` 调真实构造函数。
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FIELDS: tuple[str, ...] = ("predicted_cost", "cadence_obs", "neutral_observational")
#: 三字段已全部合入的日期；此日及之后的行缺字段即红线。
DEFAULT_MANDATORY_FROM = "2026-12-07"
CODE_RE = re.compile(r"^\d{6}$")

EXIT_OK = 0
EXIT_RED = 1
EXIT_BAD_LEDGER = 2


# ─────────────────────────────────────────────────────────────── schema DSL
#: 节点是 dict：kind / nullable / children / item / enum / ge / le
def Str(enum: Sequence[str] | None = None) -> dict[str, Any]:
    return {"kind": "str", "nullable": False, "enum": list(enum) if enum else None}


def StrNull() -> dict[str, Any]:
    return {"kind": "str", "nullable": True}


def Bool() -> dict[str, Any]:
    return {"kind": "bool", "nullable": False}


def Int(ge: int | None = None, le: int | None = None) -> dict[str, Any]:
    return {"kind": "int", "nullable": False, "ge": ge, "le": le}


def Num(nullable: bool = False) -> dict[str, Any]:
    return {"kind": "num", "nullable": nullable}


def Dict(children: dict[str, Any], nullable: bool = False) -> dict[str, Any]:
    return {"kind": "dict", "nullable": nullable, "children": children}


def ListOf(item: dict[str, Any], nullable: bool = False) -> dict[str, Any]:
    return {"kind": "list", "nullable": nullable, "item": item}


def Codes(nullable: bool = False) -> dict[str, Any]:
    """6 位代码列表；逐项必须是字符串且形如 000001。"""
    return {"kind": "codes", "nullable": nullable}


def AnyDict(nullable: bool = True) -> dict[str, Any]:
    return {"kind": "dict", "nullable": nullable, "children": None}


CADENCE_BLOCK = Dict({
    "cadence": Str(enum=("monthly", "quarterly")),
    "label": Str(),
    "rebalance_rule": Str(),
    "top_n": Int(ge=1, le=100),
    "as_of": Str(),
    "coverage": Dict({
        "days": Int(ge=1),
        "first_date": StrNull(),
        "inception_date": StrNull(),
        "last_rebalance_date": StrNull(),
        "rebalance_count": Int(ge=0),
        "missing_days": Int(ge=0),
        "skipped_before_inception": Int(ge=0),
    }),
    "basket": ListOf(Dict({
        "rank": Int(ge=1),
        "code": Str(),
        "name": Str(),
    })),
    "basket_codes": Codes(),
    "turnover_two_sided": Dict({
        "today": Num(nullable=True),
        "cumulative": Num(nullable=True),
        "covered_days": Int(ge=0),
        "cumulative_is_lower_bound": Bool(),
        "caliber": Str(),
    }),
    "today": Dict({
        "rebalanced": Bool(),
        "note": Str(),
        "added": Codes(),
        "removed": Codes(),
    }),
    "last_change": Dict({
        "date": Str(),
        "added": Codes(),
        "removed": Codes(),
        "turnover_two_sided": Num(),
    }, nullable=True),
    "degraded": Bool(),
    "degraded_reason": StrNull(),
})

SCHEMAS: dict[str, dict[str, Any]] = {
    "predicted_cost": Dict({
        "schema": Str(enum=("cost_band_v1",)),
        "computed_at": Str(),
        "trade_date": Str(),
        "data_cutoff_local": Str(),
        "basket": Dict({
            "size": Int(ge=0, le=30),
            "rule": Str(),
            "source": Str(enum=("predictions.consensus",)),
            "consensus_count": Int(ge=0),
            "codes": Codes(),
            "adv20_covered": Int(ge=0),
            "day_amount_covered": Int(ge=0),
        }),
        "liquidity": Dict({
            "adv20_cny": Num(nullable=True),
            "day_amount_cny": Num(nullable=True),
            "m_adv_over_day": Num(nullable=True),
        }),
        "model": Dict({
            "k_bp": Num(),
            "fixed_bp": Num(),
            "beta_nominal": Num(),
            "adv20_window": Int(ge=1),
            "formula": Str(),
            "adv20_definition": Str(),
        }),
        "turn_anchor_source": Str(),
        "calibers": Dict({
            "fixed_1pct": Dict({
                "m": Num(),
                "cost_bp_by_turn_anchor": AnyDict(nullable=False),
                "drag_bp_by_turn_anchor": AnyDict(nullable=False),
            }),
            "event_m": Dict({
                "m": Num(nullable=True),
                "cost_bp_by_turn_anchor": AnyDict(),
                "drag_bp_by_turn_anchor": AnyDict(),
            }),
        }),
        "diff_bp_by_turn_anchor": AnyDict(),
        "degraded": Bool(),
        "degraded_reason": StrNull(),
    }),
    "cadence_obs": Dict({
        "observational_only": Bool(),
        "schema": Str(enum=("cadence_obs_v1",)),
        "purpose": Str(),
        "trade_date": Str(),
        "top_n": Int(ge=1, le=100),
        "source_basis": Str(),
        "history": Dict({
            "records": Int(ge=0),
            "first_date": StrNull(),
            "last_date": StrNull(),
        }),
        "cadences": Dict({
            "monthly": CADENCE_BLOCK,
            "quarterly": CADENCE_BLOCK,
        }),
        "not_in_content_hash": Bool(),
        "note": Str(),
        "degraded": Bool(),
        "degraded_reason": StrNull(),
    }),
    "neutral_observational": Dict({
        "observational_only": Bool(),
        "purpose": Str(),
        "top_n": Int(ge=1, le=100),
        "production_basis": Str(),
        "production_picks": Codes(),
        "neutral_picks": ListOf(Dict({
            "rank": Int(ge=1),
            "code": Str(),
            "name": Str(),
            "industry": Str(),
        })),
        "overlap_vs_production": Dict({
            "count": Int(ge=0),
            "ratio": Num(),
            "production_count": Int(ge=0),
            "neutral_count": Int(ge=0),
            "codes": Codes(),
        }),
        "industry_map": Dict({
            "source": StrNull(),
            "codes": Int(ge=0),
            "groups": Int(ge=0),
            "degraded": Bool(),
        }),
        "degraded": Bool(),
        "degraded_reason": StrNull(),
    }),
}

#: 必须为 True 的开关（只观测契约）。
TRUE_FLAGS: dict[str, tuple[str, ...]] = {
    "cadence_obs": ("observational_only", "not_in_content_hash"),
    "neutral_observational": ("observational_only",),
}


# ─────────────────────────────────────────────────────────────── 读取与窗口
class LedgerFormatError(ValueError):
    """台账不是合法 JSON / 缺 records 列表 / 行不是对象。"""


def load_ledger(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise LedgerFormatError(f"台账不存在: {path}") from exc
    except json.JSONDecodeError as exc:
        raise LedgerFormatError(f"台账不是合法 JSON: {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        raise LedgerFormatError(f"台账缺 records 列表: {path}")
    for i, rec in enumerate(data["records"]):
        if not isinstance(rec, dict):
            raise LedgerFormatError(f"台账第 {i} 行不是对象: {path}")
    return data


def _sort_key(pair: tuple[int, dict[str, Any]]) -> tuple[str, int]:
    seq, rec = pair
    return str(rec.get("trade_date") or ""), seq


def select_window(records: Sequence[dict[str, Any]],
                  last: int = 5) -> tuple[list[tuple[int, dict[str, Any]]], list[str]]:
    """取最近 ``last`` 个交易日（按 trade_date 去重倒序），返回行与日期列表。

    同一交易日多行全保留（幂等键允许换模型指纹追加），顺序按追加序号。
    """
    dated = [(i, rec) for i, rec in enumerate(records)
             if str(rec.get("trade_date") or "").strip()]
    dates = sorted({str(rec["trade_date"]) for _, rec in dated}, reverse=True)[:max(last, 1)]
    kept = sorted((p for p in dated if str(p[1]["trade_date"]) in dates), key=_sort_key)
    return kept, sorted(dates)


# ─────────────────────────────────────────────────────────────── 校验内核
def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def _issue(level: str, field: str, path: str, message: str,
           trade_date: str | None = None, run_id: str | None = None) -> dict[str, Any]:
    return {"level": level, "field": field, "path": path, "message": message,
            "trade_date": trade_date, "run_id": run_id}


def walk(spec: dict[str, Any], value: Any, path: str, field: str,
         trade_date: str | None, run_id: str | None,
         issues: list[dict[str, Any]]) -> None:
    """递归校验一个节点；所有问题追加到 ``issues``。"""
    if value is None:
        if not spec.get("nullable"):
            issues.append(_issue("RED", field, path, "非空键为 null", trade_date, run_id))
        return
    kind = spec["kind"]
    if kind == "str":
        if not isinstance(value, str):
            issues.append(_issue("RED", field, path, f"类型错：期望 str，实际 {_type_name(value)}",
                                 trade_date, run_id))
        elif spec.get("enum") and value not in spec["enum"]:
            issues.append(_issue("RED", field, path,
                                 f"取值越界：{value!r} 不在 {spec['enum']}", trade_date, run_id))
    elif kind == "bool":
        if not isinstance(value, bool):
            issues.append(_issue("RED", field, path,
                                 f"类型错：期望 bool，实际 {_type_name(value)}", trade_date, run_id))
    elif kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            issues.append(_issue("RED", field, path,
                                 f"类型错：期望 int，实际 {_type_name(value)}", trade_date, run_id))
        else:
            if spec.get("ge") is not None and value < spec["ge"]:
                issues.append(_issue("RED", field, path,
                                     f"越界：{value} < {spec['ge']}", trade_date, run_id))
            if spec.get("le") is not None and value > spec["le"]:
                issues.append(_issue("RED", field, path,
                                     f"越界：{value} > {spec['le']}", trade_date, run_id))
    elif kind == "num":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            issues.append(_issue("RED", field, path,
                                 f"类型错：期望数值，实际 {_type_name(value)}", trade_date, run_id))
    elif kind == "dict":
        if not isinstance(value, dict):
            issues.append(_issue("RED", field, path,
                                 f"类型错：期望 dict，实际 {_type_name(value)}", trade_date, run_id))
            return
        children = spec.get("children")
        if children is None:
            return
        for key, child in children.items():
            child_path = f"{path}.{key}" if path else key
            if key not in value:
                issues.append(_issue("RED", field, child_path, "缺键", trade_date, run_id))
            else:
                walk(child, value[key], child_path, field, trade_date, run_id, issues)
        for key in value:
            if key not in children:
                issues.append(_issue("WARN", field, f"{path}.{key}" if path else key,
                                     "schema 外的多余键（向后兼容需人工确认）", trade_date, run_id))
    elif kind == "list":
        if not isinstance(value, list):
            issues.append(_issue("RED", field, path,
                                 f"类型错：期望 list，实际 {_type_name(value)}", trade_date, run_id))
            return
        for i, item in enumerate(value):
            walk(spec["item"], item, f"{path}[{i}]" if path else f"[{i}]",
                 field, trade_date, run_id, issues)
    elif kind == "codes":
        if not isinstance(value, list):
            issues.append(_issue("RED", field, path,
                                 f"类型错：期望 list[str]，实际 {_type_name(value)}",
                                 trade_date, run_id))
            return
        seen: set[str] = set()
        for i, item in enumerate(value):
            if not isinstance(item, str):
                issues.append(_issue("RED", field, f"{path}[{i}]",
                                     f"代码类型错：期望 str，实际 {_type_name(item)}",
                                     trade_date, run_id))
            elif not CODE_RE.match(item):
                issues.append(_issue("RED", field, f"{path}[{i}]",
                                     f"代码格式错：{item!r} 不是 6 位数字", trade_date, run_id))
            elif item in seen:
                issues.append(_issue("RED", field, f"{path}[{i}]",
                                     f"代码重复：{item}", trade_date, run_id))
            else:
                seen.add(item)


def _consensus_codes(record: dict[str, Any]) -> list[str] | None:
    preds = record.get("predictions")
    if not isinstance(preds, dict):
        return None
    rows = preds.get("consensus")
    if not isinstance(rows, list):
        return None
    out: list[str] = []
    for item in rows:
        if isinstance(item, dict) and str(item.get("code") or "").strip():
            out.append(str(item["code"]).strip().zfill(6))
    return out


def _block(record: dict[str, Any], field: str) -> dict[str, Any] | None:
    value = record.get(field)
    return value if isinstance(value, dict) else None


def cross_checks(record: dict[str, Any], field: str,
                 prior_dates: set[str] | None,
                 issues: list[dict[str, Any]]) -> None:
    """跨字段/跨行一致性（只在字段存在且是 dict 时跑）。"""
    trade_date = str(record.get("trade_date") or "") or None
    run_id = record.get("run_id") if isinstance(record.get("run_id"), str) else None
    block = _block(record, field)
    if block is None:
        return

    def add(path: str, msg: str) -> None:
        issues.append(_issue("RED", field, path, msg, trade_date, run_id))

    consensus = _consensus_codes(record)
    if field == "predicted_cost":
        basket = block.get("basket") if isinstance(block.get("basket"), dict) else {}
        codes = basket.get("codes")
        size = basket.get("size")
        if isinstance(codes, list) and isinstance(size, int) and not isinstance(size, bool):
            if size != len(codes):
                add("basket.size", f"size={size} 与 codes 长度 {len(codes)} 不等")
            if consensus is not None:
                want = consensus[:len(codes)]
                if codes != want:
                    add("basket.codes", "与 predictions.consensus 前缀不同源")
                if basket.get("consensus_count") != len(consensus):
                    add("basket.consensus_count",
                        f"{basket.get('consensus_count')} ≠ consensus 行数 {len(consensus)}")
        if block.get("degraded") is True and not str(block.get("degraded_reason") or "").strip():
            add("degraded_reason", "degraded=true 但原因为空")

    elif field == "cadence_obs":
        cadences = block.get("cadences") if isinstance(block.get("cadences"), dict) else {}
        top_n = block.get("top_n")
        for name in ("monthly", "quarterly"):
            arm = cadences.get(name)
            if not isinstance(arm, dict):
                continue
            rows = arm.get("basket") if isinstance(arm.get("basket"), list) else []
            row_codes = [str(r.get("code")) for r in rows if isinstance(r, dict)]
            if arm.get("basket_codes") != row_codes:
                add(f"cadences.{name}.basket_codes", "与 basket 的 code 序列不一致")
            if isinstance(top_n, int) and isinstance(arm.get("top_n"), int) and arm["top_n"] != top_n:
                add(f"cadences.{name}.top_n", "与顶层 top_n 不一致")
            turn = arm.get("turnover_two_sided")
            today = turn.get("today") if isinstance(turn, dict) else "missing"
            # b-369 口径：首日/建仓日换手本就未知，但必须用 degraded_reason 说清
            # （原因可以落在单档上，也可以是顶层 no_prior_snapshot 统一说明）。
            top_ok = block.get("degraded") is True and str(block.get("degraded_reason") or "").strip()
            arm_ok = arm.get("degraded") is True and str(arm.get("degraded_reason") or "").strip()
            if today is None and not (arm_ok or top_ok):
                add(f"cadences.{name}.turnover_two_sided.today",
                    "turnover.today=null 但 degraded/reason 未说明")
            # 建仓/换仓日的名单必须与成本篮子同源（consensus 前 30）
            if consensus is not None:
                reb = (arm.get("coverage") or {}).get("rebalance_count") if isinstance(
                    arm.get("coverage"), dict) else None
                today_state = arm.get("today") if isinstance(arm.get("today"), dict) else {}
                if today_state.get("rebalanced") is True or reb == 1:
                    if row_codes != consensus[:len(row_codes)]:
                        add(f"cadences.{name}.basket_codes",
                            "建仓/换仓日名单 ≠ predictions.consensus 前缀")
        history = block.get("history")
        if prior_dates is not None and isinstance(history, dict):
            if history.get("records") != len(prior_dates):
                add("history.records",
                    f"history.records={history.get('records')} ≠ 更早台账日数 {len(prior_dates)}")

    elif field == "neutral_observational":
        production = block.get("production_picks")
        rows = block.get("neutral_picks") if isinstance(block.get("neutral_picks"), list) else []
        neutral_codes = [str(r.get("code")) for r in rows if isinstance(r, dict)]
        overlap = block.get("overlap_vs_production") if isinstance(
            block.get("overlap_vs_production"), dict) else {}
        if isinstance(production, list):
            inter = sorted(set(production) & set(neutral_codes))
            if overlap.get("codes") != inter:
                add("overlap_vs_production.codes", "不等于两名单交集")
            if overlap.get("count") != len(inter):
                add("overlap_vs_production.count", f"{overlap.get('count')} ≠ 交集 {len(inter)}")
            if overlap.get("production_count") != len(production):
                add("overlap_vs_production.production_count", "≠ production_picks 长度")
            ratio = overlap.get("ratio")
            want = len(inter) / max(1, len(production))
            if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
                if abs(float(ratio) - want) > 1e-3:
                    add("overlap_vs_production.ratio", f"{ratio} 与重算 {want:.4f} 不符")
            if [r.get("rank") for r in rows if isinstance(r, dict)] != list(range(1, len(rows) + 1)):
                add("neutral_picks.rank", "rank 不是 1..n 连续")
        if block.get("degraded") is True and not str(block.get("degraded_reason") or "").strip():
            add("degraded_reason", "degraded=true 但原因为空")


# ─────────────────────────────────────────────────────────────── 汇总
def collect_types(spec: dict[str, Any], value: Any, path: str,
                  dist: dict[str, dict[str, int]],
                  totals: dict[str, int], nulls: dict[str, list[tuple[str, str]]],
                  trade_date: str, run_id: str) -> None:
    """按 schema 叶子统计类型分布与空值；list[dict] 逐元素展开到 ``path[].key``。

    只对 **非空**（``nullable=False``）叶子累计空值，nullable 键本来就是可有可无，
    拿它算空值率会把「降级原因正确留空」误报成红线。
    """
    name = _type_name(value)
    kind = spec["kind"]
    if isinstance(value, dict) and kind == "dict" and spec.get("children"):
        for key, child in spec["children"].items():
            if key in value:
                collect_types(child, value[key], f"{path}.{key}" if path else key,
                              dist, totals, nulls, trade_date, run_id)
        return
    if isinstance(value, list) and kind == "list" and spec.get("item", {}).get("kind") == "dict" \
            and spec["item"].get("children"):
        for item in value:
            if isinstance(item, dict):
                for key, child in spec["item"]["children"].items():
                    if key in item:
                        collect_types(child, item[key], f"{path}[].{key}" if path else f"[].{key}",
                                      dist, totals, nulls, trade_date, run_id)
        return
    dist.setdefault(path, {})
    dist[path][name] = dist[path].get(name, 0) + 1
    totals[path] = totals.get(path, 0) + 1
    if value is None and not spec.get("nullable"):
        nulls.setdefault(path, []).append((trade_date, run_id))


def validate(records: Sequence[dict[str, Any]], last: int = 5,
             mandatory_from: str = DEFAULT_MANDATORY_FROM,
             max_null_rate: float = 0.0,
             all_dates: Sequence[str] | None = None) -> dict[str, Any]:
    """纯函数：给定台账行，返回完整校验结果（不打印、不写盘）。"""
    kept, dates = select_window(records, last)
    dates_all = sorted(all_dates or
                       {str(r["trade_date"]) for r in records if r.get("trade_date")})
    issues: list[dict[str, Any]] = []
    fields_out: dict[str, Any] = {}
    distribution: dict[str, dict[str, dict[str, int]]] = {f: {} for f in FIELDS}

    for field in FIELDS:
        spec = SCHEMAS[field]
        present = missing = null_block = mandatory_rows = mandatory_missing = 0
        totals: dict[str, int] = {}
        nulls: dict[str, list[tuple[str, str]]] = {}
        for _seq, rec in kept:
            trade_date = str(rec.get("trade_date") or "")
            run_id = rec.get("run_id") if isinstance(rec.get("run_id"), str) else None
            is_mandatory = trade_date >= mandatory_from
            if is_mandatory:
                mandatory_rows += 1
            if field not in rec:
                missing += 1
                if is_mandatory:
                    mandatory_missing += 1
                    issues.append(_issue("RED", field, field,
                                         f"缺字段（{mandatory_from} 起为强制）", trade_date, run_id))
                else:
                    issues.append(_issue("LEGACY", field, field,
                                         f"历史行无此键（早于 {mandatory_from}，仅提示）",
                                         trade_date, run_id))
                continue
            value = rec.get(field)
            if value is None:
                null_block += 1
                issues.append(_issue("RED", field, field, "字段存在但整块为 null",
                                     trade_date, run_id))
                continue
            present += 1
            collect_types(spec, value, "", distribution[field], totals, nulls, trade_date, run_id)
            walk(spec, value, "", field, trade_date, run_id, issues)
            for flag in TRUE_FLAGS.get(field, ()):
                if isinstance(value, dict) and value.get(flag) is not True:
                    issues.append(_issue("RED", field, flag,
                                         f"{flag} 必须为 true（只观测契约）", trade_date, run_id))
            prior = {d for d in dates_all if d < trade_date}
            cross_checks(rec, field, prior, issues)

        leaf_total = sum(totals.values())
        nulls_total = sum(len(v) for v in nulls.values())
        null_rate = round(nulls_total / leaf_total, 4) if leaf_total else None
        # 阈值 > 0 时才逐行报「空值率超阈值」；=0 时 walk 已把每个 null 单独报过，避免重复刷屏。
        if null_rate is not None and null_rate > max_null_rate and max_null_rate > 0:
            for path, rows in sorted(nulls.items()):
                if not rows:
                    continue
                rate = round(len(rows) / max(1, totals.get(path, 0)), 4)
                if rate > max_null_rate:
                    for trade_date, run_id in rows:
                        issues.append(_issue(
                            "RED", field, path,
                            f"空值率 {len(rows)}/{totals[path]} 超阈值 {max_null_rate}",
                            trade_date, run_id))
        fields_out[field] = {
            "present": present,
            "missing": missing,
            "null_block": null_block,
            "rate": round(present / len(kept), 4) if kept else None,
            "mandatory_rows": mandatory_rows,
            "mandatory_missing": mandatory_missing,
            "leaf_null_rate": null_rate,
            "type_distribution": distribution[field],
        }

    reds = [i for i in issues if i["level"] == "RED"]
    return {
        "ledger_records": len(records),
        "window": {"dates": dates, "records": len(kept),
                   "first": dates[0] if dates else None,
                   "last": dates[-1] if dates else None},
        "mandatory_from": mandatory_from,
        "max_null_rate": max_null_rate,
        "fields": fields_out,
        "issues": issues,
        "red_count": len(reds),
        "legacy_count": sum(1 for i in issues if i["level"] == "LEGACY"),
        "warn_count": sum(1 for i in issues if i["level"] == "WARN"),
        "green": not reds,
    }


# ─────────────────────────────────────────────────────────────── 渲染
def _where(field: str, path: str) -> str:
    """展示用路径：字段级问题就写字段名，子键问题写 ``字段.路径``。"""
    return field if not path or path == field else f"{field}.{path}"


def render_text(result: dict[str, Any], ledger_path: str) -> str:
    w = result["window"]
    lines = [
        f"三字段 schema 校验（只读）｜{ledger_path}",
        f"窗口 {len(w['dates'])} 个交易日 / {w['records']} 行"
        f"（{w['first'] or '—'} → {w['last'] or '—'}）"
        f"｜台账共 {result['ledger_records']} 行｜强制起点 {result['mandatory_from']}",
        "",
        f"{'字段':<24}{'存在/行':>9}{'空块':>5}{'缺失':>5}{'强制缺失':>7}  存在率",
    ]
    for field in FIELDS:
        b = result["fields"][field]
        total = b["present"] + b["missing"]
        rate = "—" if b["rate"] is None else f"{b['rate'] * 100:.1f}%"
        lines.append(
            f"{field:<24}{b['present']:>5}/{total:<3}"
            f"{b['null_block']:>6}{b['missing']:>6}{b['mandatory_missing']:>8}  {rate}"
        )
    lines += ["", "类型分布（只统计字段存在的行）:"]
    for field in FIELDS:
        dist = result["fields"][field]["type_distribution"]
        if not dist:
            lines.append(f"  {field}: （无样本）")
            continue
        lines.append(f"  {field}:")
        for path in sorted(dist):
            types = "、".join(f"{k}×{v}" for k, v in sorted(dist[path].items()))
            lines.append(f"    {path:<46}{types}")
    reds = [i for i in result["issues"] if i["level"] == "RED"]
    if reds:
        lines += ["", f"红线 {len(reds)} 条（逐行）:"]
        for i in reds:
            where = "/".join(x for x in (i["trade_date"], i["run_id"]) if x)
            lines.append(f"  RED  {where or '—'}  {_where(i['field'], i['path'])}: {i['message']}")
    legacy = [i for i in result["issues"] if i["level"] == "LEGACY"]
    if legacy:
        lines += ["", f"历史遗留 {len(legacy)} 条（不报红）:"]
        for i in legacy:
            lines.append(f"  LEGACY  {i['trade_date'] or '—'}  {i['field']}: {i['message']}")
    warns = [i for i in result["issues"] if i["level"] == "WARN"]
    if warns:
        lines += ["", f"WARN {len(warns)} 条（多余键，向后兼容需确认）:"]
        for i in warns[:10]:
            lines.append(f"  WARN  {i['trade_date'] or '—'}  {_where(i['field'], i['path'])}")
        if len(warns) > 10:
            lines.append(f"  …其余 {len(warns) - 10} 条省略")
    lines += ["", "判定: " + ("GREEN 无红线" if result["green"] else f"RED {len(reds)} 条")]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────── 坏样本预演
def demo_bad_records() -> list[dict[str, Any]]:
    """合成一份「2 行全对 + 3 行各有毛病」的台账，用来展示红线长什么样。

    用真实构造函数按时间顺序造底稿（每行把更早的行当 history 传进去，和
    ``record_daily_snapshot`` 的调用口径一致），再逐行破坏：缺字段 / 类型错 /
    换手 null 且降级说明被抹掉。
    """
    from pipeline.forward_ledger import build_cadence_observation, predicted_cost_block
    from pipeline.neutral_observational import build_neutral_observation

    consensus = [{"code": f"{i:06d}", "name": f"样本{i}"} for i in range(1, 41)]
    imap = {row["code"]: f"行业{int(row['code']) % 5}" for row in consensus}
    order = ["2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06", "2026-12-07"]

    rows: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    for day in order:
        rows.append({
            "trade_date": day,
            "run_id": f"demo-{day}",
            "predictions": {"consensus": consensus},
            "predicted_cost": predicted_cost_block(
                [row["code"] for row in consensus], day, "demo_missing_data",
                computed_at=f"{day}T21:00:00+08:00"),
            "cadence_obs": build_cadence_observation(day, consensus, history=history),
            "neutral_observational": build_neutral_observation(consensus, imap=imap),
        })
        history.append({"trade_date": day, "predictions": {"consensus": consensus}})

    # 12-03 建仓日：把「换手 null 是未知、必须说明」的降级说明抹掉 → 红线
    silent = rows[0]
    silent["run_id"] = "demo-silent-null"
    silent["cadence_obs"]["degraded"] = False
    silent["cadence_obs"]["degraded_reason"] = None
    for arm in silent["cadence_obs"]["cadences"].values():
        arm["degraded"] = False
        arm["degraded_reason"] = None

    # 12-04：类型错（top_n 用字符串）+ 成本篮子越界 → 红线
    bad_type = rows[1]
    bad_type["run_id"] = "demo-bad-type"
    bad_type["neutral_observational"]["top_n"] = "30"
    bad_type["predicted_cost"]["basket"]["size"] = 31

    # 12-07（已过强制起点）：整块缺 cadence_obs → 红线
    missing = rows[4]
    missing["run_id"] = "demo-missing-field"
    missing.pop("cadence_obs")
    return rows



# ─────────────────────────────────────────────────────────────── CLI
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="三字段 schema 校验器（只读）")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="台账路径")
    parser.add_argument("--last", type=int, default=5, help="最近 N 个交易日（默认 5）")
    parser.add_argument("--mandatory-from", default=DEFAULT_MANDATORY_FROM,
                        help="此日期及之后的行缺字段即红线")
    parser.add_argument("--max-null-rate", type=float, default=0.0,
                        help="叶级空值率阈值（默认 0，超过即红线）")
    parser.add_argument("--demo-bad", action="store_true",
                        help="不读真实台账，跑合成坏样本预演")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args(argv)

    if args.demo_bad:
        records = demo_bad_records()
        ledger_label = "<demo-bad 合成台账，仅内存>"
        all_dates = sorted({str(r["trade_date"]) for r in records})
    else:
        try:
            records = load_ledger(args.ledger)["records"]
        except LedgerFormatError as exc:
            print(f"BAD_LEDGER {exc}", file=sys.stderr)
            return EXIT_BAD_LEDGER
        ledger_label = str(args.ledger)
        all_dates = None

    result = validate(records, last=args.last, mandatory_from=args.mandatory_from,
                      max_null_rate=args.max_null_rate, all_dates=all_dates)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text if args.json else render_text(result, ledger_label))
    return EXIT_OK if result["green"] else EXIT_RED


if __name__ == "__main__":
    raise SystemExit(main())
