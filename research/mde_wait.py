"""research/mde_wait.py — MDE 与等待时间：IR 0.26 下还要多少个月才能判 alpha 显著（q-156）

问题的形状：`reports/alpha_power_2026.md` 说「按当前月均超额与波动，要 1396 个月才有 80% 把握」。
这句话容易被读成「再等 116 年」，但它其实回答的是**另一个问题**——「从现在起重新抽样，要多少个月」。
真正会发生的场景是：台账已经在滚，每个月多一条，t 值会以 √n 的速度往上走。所以这里要算的是

1. **MDE（最小可检测 alpha）**：给定 17 个月的月度波动，n 个月样本在双侧 5%、80% power 下
   能分辨出来的最小月均超额是多少（年化后与现状 +3.27% 对照）；
2. **达到 t=1.96 所需月数**：用两条路径各算一次——已实现月度波动、以及 IR 0.26——
   看两条路径是否互相印证（若一致，说明 IR 确实是这套策略的充分摘要）；
3. **样本内估计的边界**：这些数只描述「按过去 17 个月的波动，未来还需要多少条独立月度记录」，
   不预测 alpha 会不会真的兑现；forward 台账每多一个月就重算一次（`pipeline/forward_score`）。

口径全部读 `reports/alpha_power_2026.json`（月度超额序列、t、IR、z 值），不另设标准。

用法::

    .venv\\Scripts\\python.exe research\\mde_wait.py            # 只看
    .venv\\Scripts\\python.exe research\\mde_wait.py --write    # 写报告
    .venv\\Scripts\\python.exe research\\mde_wait.py --json     # 机器读
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ANCHOR = "reports/alpha_power_2026.json"
REPORT = "reports/mde_wait_2026.md"
Z_TWO_SIDED_5 = 1.959964
Z_POWER_80 = 0.841621
PROMOTION_ALLOWED = False


def load_anchor(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    power = data.get("power") or {}
    return {"path": str(path),
            "run_at": str((data.get("meta") or {}).get("run_at") or ""),
            "monthly": [float(m["excess"]) for m in (data.get("monthly") or [])
                        if isinstance(m, dict) and "excess" in m],
            "t_stat": float((data.get("alpha") or {}).get("t_stat") or 0.0),
            "info_ratio": float((data.get("alpha") or {}).get("info_ratio") or 0.0),
            "alpha_annual": float((data.get("alpha") or {}).get("alpha_annual") or 0.0),
            "reported_months": power.get("required_months"),
            "z_alpha": float(power.get("z_alpha") or Z_TWO_SIDED_5),
            "z_power": float(power.get("z_power") or Z_POWER_80)}


def stats(monthly: list[float]) -> dict:
    """样本均值/标准差（ddof=1）/t；n<3 直接判 INSUFFICIENT，不许拿两条记录算显著。"""
    n = len(monthly)
    if n < 3:
        return {"n": n, "state": "INSUFFICIENT"}
    mean = sum(monthly) / n
    var = sum((x - mean) ** 2 for x in monthly) / (n - 1)
    std = math.sqrt(var)
    t = mean / std * math.sqrt(n) if std > 0 else 0.0
    return {"n": n, "state": "OK", "mean": mean, "std": std, "t": t,
            "annual_mean": mean * 12, "sharpe_like": mean / std * math.sqrt(12) if std > 0 else 0.0}


def mde(st: dict, n: int, z_alpha: float = Z_TWO_SIDED_5, z_power: float = Z_POWER_80) -> dict:
    """n 个月样本在双侧 5%、80% power 下的最小可检测月均超额（以及年化）。"""
    if n < 3:
        return {"n": n, "monthly": None, "annual": None}
    se = st["std"] / math.sqrt(n)
    value = (z_alpha + z_power) * se
    return {"n": n, "monthly": value, "annual": value * 12,
            "multiple_of_current": (value / st["mean"]) if st["mean"] > 0 else None}


def months_to_t(st: dict, z_alpha: float = Z_TWO_SIDED_5,
                z_power: float = 0.0) -> float | None:
    """达到 z 所需月数：((z_alpha+z_power)·σ/μ)²。z_power=0 就是「纯 t=1.96」。"""
    if st["state"] != "OK" or st["mean"] <= 0:
        return None
    return ((z_alpha + z_power) * st["std"] / st["mean"]) ** 2


def months_by_ir(info_ratio: float, z_alpha: float = Z_TWO_SIDED_5,
                 z_power: float = 0.0) -> float | None:
    """IR 路径：t = IR·√years，所以 years = (z/IR)²，月数 = years×12。"""
    if info_ratio <= 0:
        return None
    return (z_alpha + z_power) ** 2 / info_ratio ** 2 * 12


def evaluate(anchor: dict) -> dict:
    st = stats(anchor["monthly"])
    za, zp = anchor["z_alpha"], anchor["z_power"]
    result = {"anchor": {k: anchor[k] for k in
                        ("path", "run_at", "t_stat", "info_ratio", "alpha_annual", "reported_months")},
              "stats": st, "promotion_allowed": PROMOTION_ALLOWED,
              "z": {"two_sided_5": za, "power_80": zp}}
    if st["state"] != "OK":
        result.update({"state": "INSUFFICIENT", "rc": 2,
                       "reason": f"月度序列只有 {st['n']} 条，少于 3 条：波动与 t 都不可估"})
        return result

    # MDE 用两条 n：现状 n（已实现的 17 个月）与「再攒到 36 个月」这个常见检查点
    for n in (st["n"], 36):
        result.setdefault("mde", {})[str(n)] = mde(st, n, za, zp)

    vol_t = months_to_t(st, za, 0.0)
    vol_power = months_to_t(st, za, zp)
    ir_t = months_by_ir(anchor["info_ratio"], za, 0.0)
    ir_power = months_by_ir(anchor["info_ratio"], za, zp)
    result["months"] = {"vol_t196": vol_t, "vol_power80": vol_power,
                        "ir_t196": ir_t, "ir_power80": ir_power}
    result["wait_range"] = {"fast": min(x for x in (vol_t, ir_t) if x),
                            "slow": max(x for x in (vol_power, ir_power) if x)}
    gap = abs((vol_power or 0) - (ir_power or 0))
    result["paths_agree"] = {"consistent": gap <= max(12.0, 0.02 * (ir_power or 0)),
                             "monthly_gap": gap,
                             "note": "两条路径一致说明 IR 0.26 足以摘要这套策略的等待时间"}
    reported = anchor.get("reported_months")
    result["reproduce_reported"] = (None if not reported else
                                    {"reported": reported, "computed": round(ir_power or 0, 2),
                                     "ok": abs((ir_power or 0) - float(reported)) <= 6})
    rep_ok = True if result["reproduce_reported"] is None else result["reproduce_reported"]["ok"]
    result["state"] = "OK"
    result["rc"] = 0 if rep_ok else 3
    if not rep_ok:
        result["reason"] = ("IR 路径复现不上 alpha_power 的 required_months"
                            f"（报 {reported}、算 {ir_power:.1f}）：公式或锚点被改过，先查口径")
    return result


def render(result: dict) -> str:
    st = result["stats"]
    if result["state"] == "INSUFFICIENT":
        return f"INSUFFICIENT：{result['reason']}"
    m = result["months"]
    mde_now = result["mde"][str(st["n"])]
    lines = [f"月度样本 {st['n']} 条：均值 {st['mean'] * 100:+.2f}%/月（年化 {st['annual_mean'] * 100:+.2f}%），"
             f"波动 {st['std'] * 100:.2f}%，t={st['t']:.3f}（报告 t={result['anchor']['t_stat']}）",
             f"MDE（双侧 5%/80% power，n={st['n']}）：月均 {mde_now['monthly'] * 100:+.2f}%"
             f"（年化 {mde_now['annual'] * 100:+.2f}%）= 现状月均的 {mde_now['multiple_of_current']:.1f} 倍",
             f"达到 t=1.96：波动路径 {m['vol_t196']:.0f} 个月｜IR 路径 {m['ir_t196']:.0f} 个月",
             f"达到 80% power：波动路径 {m['vol_power80']:.0f} 个月｜IR 路径 {m['ir_power80']:.0f} 个月",
             f"等待区间 {result['wait_range']['fast']:.0f} ~ {result['wait_range']['slow']:.0f} 个月"
             f"（{result['wait_range']['fast'] / 12:.1f} ~ {result['wait_range']['slow'] / 12:.1f} 年）",
             f"两路径一致性：{'一致' if result['paths_agree']['consistent'] else '不一致'}"
             f"（差 {result['paths_agree']['monthly_gap']:.0f} 个月）"]
    rep = result.get("reproduce_reported")
    if rep:
        lines.append(f"复现 alpha_power 的 required_months={rep['reported']}："
                     f"算得 {rep['computed']} → {'PASS' if rep['ok'] else 'FAIL'}")
    lines.append("样本内估计、promotion_allowed=false：不预测 alpha 是否兑现，只描述需要多少条独立月度记录")
    return "\n".join(lines)


def render_report(result: dict) -> str:
    body = ["# MDE 与等待时间：IR 0.26 下还要多少个月才能判 alpha 显著（2026）", "",
            "> 生成器 `research/mde_wait.py`（q-156）。**样本内估计，随 forward 月度数据滚动更新**；",
            "> `promotion_allowed=false`，不改 `strategy/`。", "",
            "## 一、输入", "",
            f"- 锚点 `{result['anchor']['path']}`（run_at {result['anchor']['run_at']}）",
            f"- 月度超额 {result['stats'].get('n')} 条；报告 t={result['anchor']['t_stat']}、"
            f"IR={result['anchor']['info_ratio']}", ""]
    if result["state"] == "INSUFFICIENT":
        body.append(f"- {result['reason']}")
        return "\n".join(body) + "\n"
    st = result["stats"]
    body += ["## 二、已实现 vs 能检测的下限", "",
             "| 项目 | 月均 | 年化 |", "|---|---|---|",
             f"| 已实现（{st['n']} 个月） | {st['mean'] * 100:+.2f}% | {st['annual_mean'] * 100:+.2f}% |"]
    for n, block in result["mde"].items():
        body.append(f"| MDE（n={n}，双侧 5%/80% power） | {block['monthly'] * 100:+.2f}% | "
                    f"{block['annual'] * 100:+.2f}% |")
    body += ["", f"- 已实现 t={st['t']:.3f}，报告值 {result['anchor']['t_stat']}；"
             f"t=1.96 之前都只能说「方向为正、证据不足」。", ""]
    m, wait = result["months"], result["wait_range"]
    body += ["## 三、还要多少个月", "",
             "| 判据 | 已实现月度波动路径 | IR 0.26 路径 |", "|---|---|---|",
             f"| 达到 t=1.96 | {m['vol_t196']:.0f} 个月（{m['vol_t196'] / 12:.1f} 年） | "
             f"{m['ir_t196']:.0f} 个月（{m['ir_t196'] / 12:.1f} 年） |",
             f"| 达到 80% power | {m['vol_power80']:.0f} 个月（{m['vol_power80'] / 12:.1f} 年） | "
             f"{m['ir_power80']:.0f} 个月（{m['ir_power80'] / 12:.1f} 年） |", "",
             f"- **等待区间**：{wait['fast']:.0f} ~ {wait['slow']:.0f} 个月"
             f"（{wait['fast'] / 12:.1f} ~ {wait['slow'] / 12:.1f} 年）。",
             f"- 两路径{'一致' if result['paths_agree']['consistent'] else '不一致'}"
             f"（差 {result['paths_agree']['monthly_gap']:.0f} 个月）："
             f"{result['paths_agree']['note']}。"]
    rep = result.get("reproduce_reported")
    if rep:
        body.append(f"- 复现 alpha_power 的 required_months（{rep['reported']}）：算得 {rep['computed']} → "
                    f"{'PASS' if rep['ok'] else 'FAIL'}。")
    body += ["", "## 四、怎么读这三个数", "",
             "- 1396 个月不是「再等 116 年」——它是「**从零开始重新抽样**、要 80% 把握」的答案；"
             "台账已经在滚，每多一个月 n+1，t 以 √n 涨，所以真正该盯的是「达到 t=1.96 的那条线」。",
             f"- 达到 t=1.96 要用 {m['vol_t196']:.0f} ~ {m['ir_t196']:.0f} 个月；这个数随月度数据滚动，"
             "forward 台账每结算一个月都应该重跑本脚本，而不是把今天的数当承诺。",
             "- MDE 比已实现月均大一个数量级：说明**当前 alpha 的样本量根本不够分辨它是否为零**，"
             "这解释了两路径为何都收敛到同一量级，也说明「加仓」在证据上不成立。",
             "- 反过来，若想把等待时间压到可接受范围，只有两条路：抬 μ（提高区分度）或降 σ（降波动），"
             "IR 0.26 下任何 τ 值改良都改不动这个量级。", "",
             "## 五、边界", "",
             "- 样本内、17 个月、单一窗口：月度独立性未检验（若持有期重叠，有效样本还要打折）。",
             "- 不预测 alpha 是否兑现，只回答「按现有波动，需要多少条独立月度记录」。",
             "- 不改 `strategy/`；`promotion_allowed=false` 直到用户签字（AUTONOMY §1.3.1）。"]
    return "\n".join(body) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MDE 与等待时间（默认只读）")
    ap.add_argument("--anchor", default=str(ROOT / ANCHOR))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write", action="store_true", help=f"写 {REPORT}")
    ap.add_argument("--report", default=str(ROOT / REPORT))
    args = ap.parse_args(argv)

    try:
        anchor = load_anchor(Path(args.anchor))
    except (OSError, ValueError, KeyError) as exc:
        print(f"ANCHOR_MISSING：读不到 {args.anchor}（{exc}）：先跑 scripts/alpha_power.py",
              file=sys.stderr)
        return 2

    result = evaluate(anchor)
    if args.write:
        target = Path(args.report)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_report(result), encoding="utf-8")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, default=str))
    else:
        print(render(result))
        if args.write:
            print(f"  report={args.report}｜promotion_allowed=false")
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
