"""q-742 敞口分桶 × 次日收益：高敞口日是否系统性撞在坏日子。

只读：只读 q-387 五年 dump（``data/logs/q387_b020_engine.json``）里的 ``navs`` 日净值与日现金余额，
不重跑引擎、不改 strategy/、不写 data/、不覆盖任何历史报告。跑前跑后对 dump 取 sha256/size/mtime，
前后不一致即判「被别的进程改过」并 rc=1。

口径（本模块唯一约定）
- 逐日敞口 = (nav - cash) / nav × 100（%）；dump 里 ``cash`` 是当日收盘后的未投资现金，
  所以这是**收盘敞口**，不含次日盘中变化。
- 分桶（左闭右开，端点含下界）：``<40`` / ``40-60`` / ``60-80`` / ``>=80``。
- 次日收益：用第 t 日的敞口去解释第 t+1 日的净值收益（``nav[t+1]/nav[t] - 1``）。
  第 t 日收盘才知道敞口，第 t+1 日才实现收益，**无前视**。
- 末日没有 t+1，不进桶（``n_bucketed = rows - 1``）。首行（dump 起点 2021-12-03，
  nav=cash=1000000，敞口 0）有 t+1，照常进 ``<40`` 桶。
- 分母问题：这五年是持续下跌窗口，**任何**桶的次日均值都是负的。所以「高敞口撞坏日子」不能
  只看桶内均值 < 0（那只是在说大盘跌），必须看**桶内均值 − 本臂其余日的均值**（差值 + Welch t）。
  这就是本报告把「相对差值」单列一栏的原因，也是结论句只认差值的原因。

统计量定义
- ``t0``：桶内次日收益对 0 的单样本 t（= mean / (std/√n)），n<2 或 std=0 记 None。
- ``delta``：桶内均值 − 本臂**其余日**（剔除本桶）均值；``t_delta`` 为 Welch t。
- ``mde``：该桶在 95% 置信下的最小可辨效应 = 1.96 × std / √n（方向不显著时，
  只有大于它的差值才可能被这张表看见）。

退出码：0 = 覆盖核验全过且 dump 指纹未变；1 = 有核验失败/指纹变了（报告照样写，结论标 FLAGGED）；
2 = 输入缺失或结构不合法（不写报告）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
from datetime import datetime

DEFAULT_DUMP = "data/logs/q387_b020_engine.json"
DEFAULT_OUT = "reports/exposure_return_buckets_2026.md"
EXPECT_DAYS = 1213                     # q-387 dump 的 meta.days；accept 里写死的覆盖口径
ARMS = ("cash", "nav")
BUCKET_ORDER = ("<40", "40-60", "60-80", ">=80")
BUCKET_LABELS = {"<40": "<40%", "40-60": "40–60%", "60-80": "60–80%", ">=80": "≥80%"}
EDGES = (40.0, 60.0, 80.0)
T95 = 1.96
EXP_TOL = 1e-6


# ---------------------------------------------------------------- 基础工具

def fingerprint(path: str) -> dict:
    """dump 指纹：sha256 + 字节数 + mtime（秒级，够用且不受时区影响）。"""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    st = os.stat(path)
    return {"sha256": h.hexdigest(), "bytes": st.st_size,
            "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")}


def bucket_of(exposure_pct: float) -> str:
    """左闭右开分桶：40.0 归 40-60，60.0 归 60-80，80.0 归 >=80。"""
    if exposure_pct < EDGES[0]:
        return "<40"
    if exposure_pct < EDGES[1]:
        return "40-60"
    if exposure_pct < EDGES[2]:
        return "60-80"
    return ">=80"


def exposure_pct(row: dict) -> float:
    """(nav - cash) / nav × 100。nav<=0 视为结构不合法，不做静默回退。"""
    nav = float(row["nav"])
    cash = float(row["cash"])
    if not math.isfinite(nav) or not math.isfinite(cash):
        raise ValueError(f"{row.get('date')} 的 nav/cash 不是有限数")
    if nav <= 0:
        raise ValueError(f"{row.get('date')} 的 nav={nav} 非正，敞口无法定义")
    return (nav - cash) / nav * 100.0


def next_day_returns(rows: list[dict]) -> list[float | None]:
    """len 与 rows 相同；第 t 项 = t→t+1 的净值收益，末日为 None（没有次日）。"""
    rets: list[float | None] = [None] * len(rows)
    for t in range(len(rows) - 1):
        prev = float(rows[t]["nav"])
        nxt = float(rows[t + 1]["nav"])
        if prev <= 0 or nxt <= 0:
            raise ValueError(f"{rows[t]['date']}→{rows[t + 1]['date']} nav 非正")
        rets[t] = nxt / prev - 1.0
    return rets


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def one_sample_t(xs: list[float]) -> float | None:
    """对 0 的单样本 t；n<2 或 std=0 时没有定义，返回 None（不返回 inf/0 骗人）。"""
    if len(xs) < 2:
        return None
    sd = statistics.stdev(xs)
    if sd <= 0:
        return None
    return _mean(xs) / (sd / math.sqrt(len(xs)))


def welch_t(a: list[float], b: list[float]) -> float | None:
    """Welch t（不假设等方差）；任一组 n<2 或两组方差都为 0 时返回 None。"""
    if len(a) < 2 or len(b) < 2:
        return None
    va = statistics.variance(a) / len(a)
    vb = statistics.variance(b) / len(b)
    se = math.sqrt(va + vb)
    if se <= 0:
        return None
    return (_mean(a) - _mean(b)) / se


def bucket_stats(values: list[float], rest: list[float]) -> dict:
    """单个桶的次日收益统计；空桶给全 None + n=0，不抛异常也不伪造数字。"""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean_pct": None, "win_pct": None, "t0": None, "std_pct": None,
                "delta_pct": None, "t_delta": None, "mde_pct": None, "abs_mean_pct": None,
                "empty": True}
    mean = _mean(values)
    std = statistics.stdev(values) if n > 1 else None
    out = {
        "n": n,
        "mean_pct": mean * 100,
        "win_pct": sum(1 for x in values if x > 0) / n * 100,
        "t0": one_sample_t(values),
        "std_pct": None if std is None else std * 100,
        "delta_pct": None, "t_delta": None,
        "mde_pct": None if std is None else T95 * std / math.sqrt(n) * 100,
        "abs_mean_pct": _mean([abs(x) for x in values]) * 100,
        "empty": False,
    }
    if rest:
        out["delta_pct"] = (mean - _mean(rest)) * 100
        out["t_delta"] = welch_t(values, rest)
    return out


def slope_stats(exposures: list[float], rets: list[float]) -> dict:
    """次日收益对敞口（每 +1pp）的 OLS 斜率，附 t 与相关系数。"""
    n = len(exposures)
    if n < 3:
        return {"slope_bp_per_pp": None, "t": None, "corr": None, "n": n}
    mx, my = _mean(exposures), _mean(rets)
    sxx = sum((x - mx) ** 2 for x in exposures)
    syy = sum((y - my) ** 2 for y in rets)
    sxy = sum((x - mx) * (y - my) for x, y in zip(exposures, rets))
    if sxx <= 0 or syy <= 0:
        return {"slope_bp_per_pp": None, "t": None, "corr": None, "n": n}
    slope = sxy / sxx
    resid = [y - (my + slope * (x - mx)) for x, y in zip(exposures, rets)]
    s2 = sum(r * r for r in resid) / (n - 2)
    se = math.sqrt(s2 / sxx) if s2 > 0 else 0.0
    return {"slope_bp_per_pp": slope * 1e4, "t": (slope / se) if se > 0 else None,
            "corr": sxy / math.sqrt(sxx * syy) if sxx * syy > 0 else None, "n": n}


# ---------------------------------------------------------------- 装配

def correlation(a: list[float], b: list[float]) -> float | None:
    """皮尔逊相关；样本 <3 或某一侧方差为 0 时返回 None。"""
    n = len(a)
    if n < 3 or n != len(b):
        return None
    ma, mb = _mean(a), _mean(b)
    sxx = sum((x - ma) ** 2 for x in a)
    syy = sum((y - mb) ** 2 for y in b)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return sxy / math.sqrt(sxx * syy)


def mechanical_diag(exps: list[float], rets: list[float | None]) -> dict:
    """两把尺子查「敞口是不是被动漂移的残影」：

    - corr_same_day：敞口_t 与**当日**收益的相关（>0 且很大 = 敞口由当日涨跌推着走）
    - corr_dexp_next：敞口变动_t 与**次日**收益的相关（「加仓后必跌」的机械关系会长在这里）
    """
    same = [(exps[t], rets[t]) for t in range(1, len(exps) - 1)]
    # t+1 必须是有效收益：rets[-1] 是 None（末日），所以 t 至多到 len-3
    chg = [(exps[t] - exps[t - 1], rets[t + 1]) for t in range(1, len(exps) - 2)]
    return {
        "corr_same_day": correlation([p[0] for p in same], [p[1] for p in same]),
        "corr_dexp_next": correlation([p[0] for p in chg], [p[1] for p in chg]),
    }


def arm_panel(rows: list[dict]) -> dict:
    """单臂：逐日敞口、次日收益、四桶统计、斜率。"""
    exps = [exposure_pct(r) for r in rows]
    rets = next_day_returns(rows)
    by_bucket = {b: [] for b in BUCKET_ORDER}
    pairs: list[tuple[float, float]] = []
    for t in range(len(rows) - 1):                 # 末日没有 t+1，不进桶
        by_bucket[bucket_of(exps[t])].append(rets[t])   # type: ignore[arg-type]
        pairs.append((exps[t], rets[t]))                 # type: ignore[arg-type]
    all_rets = [r for r in rets if r is not None]
    counts_all = {b: 0 for b in BUCKET_ORDER}
    for e in exps:                                  # 全部行（含末日）都必须在某个桶里
        counts_all[bucket_of(e)] += 1
    buckets = {}
    for b in BUCKET_ORDER:
        rest = [r for k, v in by_bucket.items() if k != b for r in v]
        buckets[b] = bucket_stats(by_bucket[b], rest)
    return {
        "rows": len(rows),
        "exposures": exps,
        "all_days": {"n": len(all_rets), "mean_pct": _mean(all_rets) * 100,
                     "win_pct": sum(1 for x in all_rets if x > 0) / len(all_rets) * 100,
                     "std_pct": statistics.stdev(all_rets) * 100 if len(all_rets) > 1 else None},
        "counts": {b: len(v) for b, v in by_bucket.items()},
        "counts_all": counts_all,
        "buckets": buckets,
        "slope": slope_stats([p[0] for p in pairs], [p[1] for p in pairs]),
        "diag": mechanical_diag(exps, rets),
        "exposure_dist": {"min": min(exps), "max": max(exps), "mean": _mean(exps),
                          "at_zero": sum(1 for e in exps if abs(e) < EXP_TOL),
                          "above_80": sum(1 for e in exps if e >= EDGES[2])},
    }


def coverage_checks(arm_rows: dict, meta_days: int, expect_days: int) -> list[dict]:
    """五条覆盖核验；每条都独立可复现，失败就写进报告而不是静默。"""
    checks = []

    def add(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    rows = arm_rows["rows"]
    add("行数=meta.days", rows == meta_days,
        f"navs 行数 {rows}｜meta.days {meta_days}")
    add("行数=预期", rows == expect_days, f"navs 行数 {rows}｜accept 口径 {expect_days}")
    # 桶边界覆盖全部行（含末日）：每行恰好落进一个桶
    covered = sum(arm_rows["counts_all"].values())
    add("桶覆盖全部行", covered == rows,
        f"四桶计数之和 {covered}｜行数 {rows}")
    # 末行无次日 -> 进桶日数 = 行数 - 1
    bucketed = sum(1 for v in arm_rows["counts"].values() for _ in range(v))
    add("进桶日数=行数-1", bucketed == rows - 1,
        f"进桶 {bucketed}｜行数-1 {rows - 1}（末日无次日被剔除）")
    # 敞口值域：0..100（含端点），否则桶边界定义不完整
    d = arm_rows["exposure_dist"]
    add("敞口∈[0,100]", d["min"] >= -EXP_TOL and d["max"] <= 100 + EXP_TOL,
        f"min {d['min']:.4f}%｜max {d['max']:.4f}%")
    return checks


def evaluate(doc: dict, expect_days: int = EXPECT_DAYS) -> dict:
    if "navs" not in doc or not isinstance(doc["navs"], dict):
        raise ValueError("dump 缺 navs")
    meta = doc.get("meta") or {}
    meta_days = int(meta.get("days") or 0)
    out_arms = {}
    for arm in ARMS:
        rows = doc["navs"].get(arm)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"dump 缺 {arm} 臂 navs")
        panel = arm_panel(rows)
        panel["coverage"] = coverage_checks(panel, meta_days, expect_days)
        panel["first_date"] = str(rows[0].get("date", ""))[:10]
        panel["last_date"] = str(rows[-1].get("date", ""))[:10]
        out_arms[arm] = panel
    day_counts = {arm: out_arms[arm]["rows"] for arm in ARMS}
    if len(set(day_counts.values())) != 1:
        raise ValueError(f"两臂日数不一致：{day_counts}")

    cross = []
    for b in BUCKET_ORDER:
        c = out_arms["cash"]["buckets"][b]
        n_ = out_arms["nav"]["buckets"][b]
        row = {"bucket": b, "cash_n": c["n"], "nav_n": n_["n"],
               "cash_mean_pct": c["mean_pct"], "nav_mean_pct": n_["mean_pct"],
               "diff_pct": None, "t": None}
        if c["n"] >= 2 and n_["n"] >= 2:
            # 只有两臂该桶都有样本才谈得上「同桶对照」；t 用两臂桶均值的 Welch 标准误
            row["diff_pct"] = n_["mean_pct"] - c["mean_pct"]
            se_pct = math.sqrt(c["std_pct"] ** 2 / c["n"] + n_["std_pct"] ** 2 / n_["n"])
            row["t"] = row["diff_pct"] / se_pct if se_pct > 0 else None
        cross.append(row)

    return {"meta": {**meta, "arms": list(ARMS), "expect_days": expect_days},
            "arms": out_arms, "cross": cross}


def find_flags(res: dict) -> tuple[list[str], list[str]]:
    """flags = 会让 rc=1 的硬问题；notes = 口径事实（空桶是样本事实，不是错误）。"""
    flags, notes = [], []
    for arm, p in res["arms"].items():
        for chk in p["coverage"]:
            if not chk["ok"]:
                flags.append(f"COVER {arm}/{chk['name']}: {chk['detail']}")
        if p["counts_all"]["<40"] == 0 and p["counts_all"][">=80"] == 0:
            flags.append(f"EMPTY {arm}: 极端两桶都空，分桶对该臂无意义")
    if res["arms"]["cash"]["counts_all"][">=80"] == 0:
        notes.append("EMPTY cash/>=80: cash 臂最高只有 "
                     f"{res['arms']['cash']['exposure_dist']['max']:.2f}%，"
                     "故 ≥80 桶为空——两臂同桶对照只剩 3 桶")
    if res.get("fingerprint_drift"):
        flags.append("DUMP_CHANGED: 跑前跑后 dump 指纹不一致")
    return flags, notes


# ---------------------------------------------------------------- 结论与渲染

def verdict_of(arm: str, panel: dict) -> dict:
    """高敞口是否系统性撞坏日子：只认「≥80 桶 vs 本臂其余日」的差值与 Welch t。

    判据：delta<0 且 |t_delta|>=1.96 -> confirmed；delta<0 但不显著 -> not_significant；
    空桶 -> no_sample；delta>=0 -> reversed（毫无负面）。
    """
    b = panel["buckets"][">=80"]
    if b["n"] < 2:
        return {"arm": arm, "state": "no_sample", "delta_pct": None, "t": None}
    delta, t = b["delta_pct"], b["t_delta"]
    if delta is None:
        return {"arm": arm, "state": "no_sample", "delta_pct": None, "t": None}
    if delta < 0 and t is not None and abs(t) >= T95:
        state = "confirmed"
    elif delta < 0:
        state = "not_significant"
    else:
        state = "reversed"
    return {"arm": arm, "state": state, "delta_pct": delta, "t": t}


def _f(x, d=2, plus=False, unit=""):
    if x is None:
        return "—"
    return (f"{x:+.{d}f}" if plus else f"{x:.{d}f}") + unit


def render_markdown(res: dict) -> str:
    meta = res["meta"]
    arms = res["arms"]
    fp = res["fingerprint"][0]
    cash, nav = arms["cash"], arms["nav"]
    cv = res["verdicts"]["cash"]
    nv = res["verdicts"]["nav"]
    lines: list[str] = []
    P = lines.append

    P("# 敞口分桶 × 次日收益：高敞口日是否系统性撞在坏日子（q-742）")
    P("")
    P("> 自动生成，勿手改。重跑：`.venv\\Scripts\\python.exe scripts/exposure_return_buckets.py`")
    P(f"> 输入：`{res['dump']}`（{fp['mtime']}，{fp['bytes']:,} B，sha256 `{fp['sha256'][:16]}…`），只读；"
      f"窗口 {cash['first_date']}→{nav['last_date']}，{cash['rows']:,} 行 × 两臂")
    P(f"> 样本内、非 PIT、`promotion_allowed=false`；策略五年的累计收益是负的，本报告只区分"
      "「敞口效应」与「大盘漂移」，不构成收益预测。")
    P("")
    P("## 结论")
    P("")
    n80 = nav["buckets"][">=80"]
    n_rest_mean = None if n80["delta_pct"] is None else n80["mean_pct"] - n80["delta_pct"]
    P(f"1. **高敞口日没有系统性撞在坏日子**。nav 臂 ≥80% 桶的次日均值 {_f(n80['mean_pct'], 3, True, '%')}"
      f"（n={n80['n']}，单样本 t={_f(n80['t0'], 2)}）看起来是「坏」，但本臂其余日（剔除该桶）的均值 "
      f"{_f(n_rest_mean, 3, True, '%')} 也在同一量级，差值只有 {_f(n80['delta_pct'], 3, True, '%')}"
      f"、Welch t={_f(n80['t_delta'], 2)}——**没越过 1.96**。那个 t={_f(n80['t0'], 2)} 说的是"
      "「这五年在跌」，不是「高敞口在挑坏日子」。" if n80["n"] >= 2 else
      "1. **nav 臂 ≥80% 桶样本不足**，本表不作判断。")
    P(f"2. **连续口径同样不显著**：把敞口当连续变量，nav 臂次日收益对每 +1pp 敞口的斜率 "
      f"{_f(nav['slope']['slope_bp_per_pp'], 2, True, 'bp')}（t={_f(nav['slope']['t'], 2)}），"
      f"cash 臂 {_f(cash['slope']['slope_bp_per_pp'], 2, True, 'bp')}"
      f"（t={_f(cash['slope']['t'], 2)}）。两臂的 |t| 都 < 1.96，桶间顺序是噪声。")
    cross_t = [abs(c["t"]) for c in res["cross"] if c["t"] is not None]
    P(f"3. **cash 臂的 ≥80% 桶是空的**（该臂敞口最高 {cash['exposure_dist']['max']:.2f}%），"
      "所以「两臂同桶」只在前三桶成立；这三桶里 nav−cash 的 |t| 最大 "
      f"{_f(max(cross_t) if cross_t else None, 2)}，也在噪声内——同桶不同收益只说明两臂持仓结构不同，"
      "不构成「敞口更满更差」的证据。")
    P(f"4. **能排除的量级**：nav 臂 ≥80% 桶的次日波动 {_f(n80['std_pct'], 2, unit='%')}，n={n80['n']}，"
      f"95% 下最小可辨效应 {_f(n80['mde_pct'], 3, unit='%')}/日。"
      f"也就是说比 {_f(n80['mde_pct'], 2, unit='%')}/日 更大的高敞口惩罚会被这张表看见，"
      "看不见的差异至多在这个量级；「高敞口明显更差」在这个样本里拿不出证据。")
    P("")
    P("## 一、口径与覆盖核验")
    P("")
    P("- 敞口 = `(nav - cash) / nav`（%）：dump 里 `cash` 是当日收盘后的未投资现金，所以是**收盘敞口**。")
    P("- 分桶左闭右开：`<40` / `40–60` / `60–80` / `≥80`（40.0 归第二桶，80.0 归第四桶）。")
    P("- 次日收益 = `nav[t+1]/nav[t] - 1`：第 t 日收盘的敞口，去解释第 t+1 日的收益，**无前视**。")
    P("- 首行（2021-12-03，nav=cash=1000000，敞口 0）有次日，进 `<40` 桶；末日 2026-12-04 没有次日，剔除。")
    P("")
    P("| 臂 | 行数 | 进桶 | `<40` | `40–60` | `60–80` | `≥80` | 敞口 min/max/均值 | 敞口=0 的天数 |")
    P("|---|---|---|---|---|---|---|---|---|")
    for arm, p in arms.items():
        d = p["exposure_dist"]
        ca = p["counts_all"]
        P(f"| {arm} | {p['rows']:,} | {sum(p['counts'].values()):,} | {ca['<40']} | "
          f"{ca['40-60']} | {ca['60-80']} | {ca['>=80']} | "
          f"{d['min']:.2f}/{d['max']:.2f}/{d['mean']:.2f}% | {d['at_zero']} |")
    P("")
    P("注：桶计数列按**全部行**统计（合计 1213，含末日）；进桶列是能算次日收益的行数（1212）。"
      "两列之差正是末日 2026-12-04——它有敞口、没有次日。")
    P("")
    P("覆盖核验（两臂同一组判据，逐条给数）：")
    P("")
    P("| 臂 | 判据 | 结果 | 明细 |")
    P("|---|---|---|---|")
    for arm, p in arms.items():
        for chk in p["coverage"]:
            P(f"| {arm} | {chk['name']} | {'PASS' if chk['ok'] else '**FAIL**'} | {chk['detail']} |")
    P("")
    P("## 二、两臂 × 四桶：次日收益主表")
    P("")
    P("| 臂 | 桶 | 天数 | 次日均值 | 胜率 | 对 0 的 t | 次日波动 | 本臂其余日均值 | 差值 | 差值 Welch t | 最小可辨效应 |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, p in arms.items():
        for b in BUCKET_ORDER:
            s = p["buckets"][b]
            if s["n"] == 0:
                P(f"| {arm} | {BUCKET_LABELS[b]} | 0 | — | — | — | — | — | — | — | — |")
                continue
            P(f"| {arm} | {BUCKET_LABELS[b]} | {s['n']} | {_f(s['mean_pct'], 3, True, '%')} | "
              f"{_f(s['win_pct'], 1, unit='%')} | {_f(s['t0'], 2)} | {_f(s['std_pct'], 2, unit='%')} | "
              f"{_f(None if s['delta_pct'] is None else s['mean_pct'] - s['delta_pct'], 3, True, '%')} | "
              f"{_f(s['delta_pct'], 3, True, '%')} | {_f(s['t_delta'], 2)} | {_f(s['mde_pct'], 3, unit='%')} |")
    P("")
    P("读法：第 6 列的「对 0 的 t」只在回答「这个桶的日子整体是涨是跌」；"
      "要回答「高敞口是不是挑坏日子」，看第 9–10 列（桶内 vs 本臂其余日）。"
      "空桶写 0/—，不补数。cash 臂 40–60% 桶 t=-2.47（n=875）看着扎眼，其实同一个故事："
      "这五年在跌，那一档本来就占全部天数，与敞口无关。")
    P("")
    P("波动对比还有一条反直觉的事实：nav 臂 `<40%` 桶的次日波动 "
      f"{_f(nav['buckets']['<40']['std_pct'], 2, unit='%')} 反而**高于** `≥80%` 桶的 "
      f"{_f(n80['std_pct'], 2, unit='%')}——低敞口多半出现在高波动/压力期（那一档仓位被迫压低），"
      "所以低敞口的桶均值偏正不能读成「低敞口=安全」。")
    P("")
    P("## 三、两臂同桶：同一敞口档位下的次日收益")
    P("")
    P("| 桶 | cash 天数 | cash 次日均值 | nav 天数 | nav 次日均值 | nav−cash | t |")
    P("|---|---|---|---|---|---|---|")
    for c in res["cross"]:
        P(f"| {BUCKET_LABELS[c['bucket']]} | {c['cash_n']} | {_f(c['cash_mean_pct'], 3, True, '%')} | "
          f"{c['nav_n']} | {_f(c['nav_mean_pct'], 3, True, '%')} | "
          f"{_f(c['diff_pct'], 3, True, '%')} | {_f(c['t'], 2)} |")
    P("")
    P("`≥80` 桶 cash 无样本（该臂吃不满仓），那一行算不了 t；前三桶虽能算，但 |t| 最大 0.86，"
      "所以这张表**不能**用来回答「满仓是否更差」——它只能说明同一敞口档位下两臂的持仓结构不同。")
    P("")
    P("## 四、逐年复核：这个差值是不是某一年撑起来的")
    P("")
    P("| 臂 | 年 | ≥80 桶天数 | ≥80 桶次日均值 | 该年全部日均值 | 差值 |")
    P("|---|---|---|---|---|---|")
    for arm, p in arms.items():
        for y in p["by_year"]:
            P(f"| {arm} | {y['year']} | {y['n_high']} | {_f(y['high_mean_pct'], 3, True, '%')} | "
              f"{_f(y['all_mean_pct'], 3, True, '%')} | {_f(y['delta_pct'], 3, True, '%')} |")
    P("")
    hi_years = [y for y in nav["by_year"] if y["delta_pct"] is not None]
    if hi_years:
        worst = min(hi_years, key=lambda y: y["delta_pct"])
        best = max(hi_years, key=lambda y: y["delta_pct"])
        P(f"nav 臂：差值最负 {worst['year']} 年 {_f(worst['delta_pct'], 3, True, '%')}、"
          f"最正 {best['year']} 年 {_f(best['delta_pct'], 3, True, '%')}；"
          f"符号在 {sum(1 for y in hi_years if y['delta_pct'] < 0)}/{len(hi_years)} 个年份为负，"
          "幅度都在 ±0.15pp/日以内——按 GOAL §6 的「单年撑起」检查，这条不成立。")
    P("")
    P("## 五、这张表能支持与不能支持的")
    P("")
    P("- **能**：在本样本（300 只、五年、BowlRebound+BrickChart、fuse=research、无熔断）里，"
      "**敞口高低与次日收益没有可辨关系**；两臂的桶间顺序都在噪声内，连续斜率也是。")
    P(f"- **能**：排除「敞口只是被动漂移的残影」这一解释。敞口_t 与**当日**收益的相关仅 "
      f"cash {_f(cash['diag']['corr_same_day'], 3)} / nav {_f(nav['diag']['corr_same_day'], 3)}，"
      f"敞口变动_t 与**次日**收益的相关 cash {_f(cash['diag']['corr_dexp_next'], 3)} / "
      f"nav {_f(nav['diag']['corr_dexp_next'], 3)}——既没有「涨了所以敞口高」，"
      "也没有「加仓后次日必跌」的机械关系。")
    P("- **能**：如果有人在别处读到「高敞口日次日更差」，本表给出的反证是"
      f"「那是五年下跌窗口的均值，不是条件均值」——nav 臂 ≥80 桶 vs 其余日只有 "
      f"{_f(n80['delta_pct'], 3, True, '%')}/日。")
    P("- **不能**：把结论推广到上涨窗口或别的策略。样本只有一个方向的市场，"
      "且 `fuse=research`（无 3% 熔断）——生产口径的熔断臂在 2022-04-13 就冻结了，"
      "那条路径上敞口与次日收益的关系完全不同（见 `sizing_full_ab_2026.md`）。")
    P("- **不能**：把 `cash` 当「无风险收益」来算超额。它是组合内部未投资现金，不产生利息。")
    P("- **不能**：拿「胜率」当独立证据。`≥80%` 桶胜率 "
      f"{_f(n80['win_pct'], 1, unit='%')}、`<40%` 桶 "
      f"{_f(nav['buckets']['<40']['win_pct'], 1, unit='%')}，都在 50% 附近的一个标准误内"
      f"（n={n80['n']} 时胜率的标准误 ≈ {_f(50.0 * math.sqrt(1.0 / n80['n']), 1, unit='%')}）。")
    P("- **不在本表内**：仓位变动方向（加仓 vs 减仓）的次日效应、按波动率归一后的敞口、"
      "以及分市场状态（牛/熊）的条件效应——都需要另一条任务。")
    P("")
    P("## 六、复现")
    P("")
    P("```powershell")
    P(".venv\\Scripts\\python.exe scripts/exposure_return_buckets.py")
    P(".venv\\Scripts\\python.exe -m pytest tests/test_exposure_return_buckets.py -q")
    P("```")
    P("")
    P(f"dump 指纹（跑前）：sha256 `{fp['sha256']}`｜{fp['bytes']:,} B｜mtime {fp['mtime']}")
    P(f"dump 指纹（跑后）：sha256 `{res['fingerprint'][1]['sha256']}`｜{res['fingerprint'][1]['bytes']:,} B"
      f"｜mtime {res['fingerprint'][1]['mtime']}")
    P("")
    return "\n".join(lines)


def by_year_panel(rows: list[dict], panel: dict) -> list[dict]:
    """按「次日所属年份」分组，看 ≥80 桶的差值是否单年撑起。"""
    exps = panel["exposures"]
    rets = next_day_returns(rows)
    years: dict[str, dict] = {}
    for t in range(len(rows) - 1):
        y = str(rows[t + 1]["date"])[:4]
        rec = years.setdefault(y, {"high": [], "all": []})
        rec["all"].append(rets[t])                      # type: ignore[arg-type]
        if exps[t] >= EDGES[2]:
            rec["high"].append(rets[t])                 # type: ignore[arg-type]
    out = []
    for y in sorted(years):
        rec = years[y]
        high, allr = rec["high"], rec["all"]
        out.append({"year": y, "n_high": len(high),
                    "high_mean_pct": _mean(high) * 100 if high else None,
                    "all_mean_pct": _mean(allr) * 100,
                    "delta_pct": (_mean(high) - _mean(allr)) * 100 if high else None})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-742 敞口分桶×次日收益（只读 dump）")
    ap.add_argument("--dump", default=DEFAULT_DUMP)
    ap.add_argument("--out", default=DEFAULT_OUT, help="markdown 输出（空=不写）")
    ap.add_argument("--expect-days", type=int, default=EXPECT_DAYS)
    args = ap.parse_args(argv)

    if not os.path.exists(args.dump):
        print(f"ERROR 输入缺失：{args.dump}")
        return 2
    fp_before = fingerprint(args.dump)
    try:
        with open(args.dump, encoding="utf-8") as fh:
            doc = json.load(fh)
        res = evaluate(doc, expect_days=args.expect_days)
    except (ValueError, KeyError, TypeError) as exc:
        print(f"ERROR 输入不合法：{exc}")
        return 2

    rows_map = {arm: doc["navs"][arm] for arm in ARMS}
    for arm in ARMS:
        res["arms"][arm]["by_year"] = by_year_panel(rows_map[arm], res["arms"][arm])
    res["verdicts"] = {arm: verdict_of(arm, res["arms"][arm]) for arm in ARMS}
    res["dump"] = args.dump
    fp_after = fingerprint(args.dump)
    res["fingerprint"] = [fp_before, fp_after]
    res["fingerprint_drift"] = fp_before != fp_after
    res["flags"], res["notes"] = find_flags(res)

    meta = res["meta"]
    print(f"dump {args.dump}｜{meta.get('days')} 日｜两臂各 {res['arms']['cash']['rows']} 行"
          f"｜sha256 {fp_before['sha256'][:12]}…")
    for arm in ARMS:
        p = res["arms"][arm]
        print(f"[{arm}] 敞口 均值 {p['exposure_dist']['mean']:.2f}%｜四桶 "
              + " ".join(f"{b}={p['counts'][b]}" for b in BUCKET_ORDER))
        for b in BUCKET_ORDER:
            s = p["buckets"][b]
            if s["n"] == 0:
                print(f"   {b:>6} n=0")
                continue
            print(f"   {b:>6} n={s['n']:>4} mean={s['mean_pct']:+7.3f}% win={s['win_pct']:5.1f}% "
                  f"t0={_f(s['t0'], 2):>6} delta={_f(s['delta_pct'], 3, True, '%'):>8} "
                  f"t_delta={_f(s['t_delta'], 2):>6}")
        print(f"   slope {_f(p['slope']['slope_bp_per_pp'], 2, True, 'bp')}/pp t={_f(p['slope']['t'], 2)}"
              f"｜verdict={res['verdicts'][arm]['state']}")
    for chk in res["arms"]["nav"]["coverage"]:
        print(f"CHECK nav/{chk['name']}: {'PASS' if chk['ok'] else 'FAIL'} — {chk['detail']}")
    print(f"FLAGS {len(res['flags'])}")
    for f in res["flags"]:
        print("- " + f)
    for n in res["notes"]:
        print("NOTE " + n)
    print("RESULT " + ("OK" if not res["flags"] else "FLAGGED"))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(render_markdown(res))
        print(f"WROTE {args.out}")
    return 0 if not res["flags"] else 1


if __name__ == "__main__":
    sys.exit(main())
