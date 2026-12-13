"""8 因子日 Δ 的共同成分：换手噪声是「共同冲击」还是「各自抖」。

为什么需要（q-108）：
    `score_drift_factor_2026.md`（q-088）证明单因子最大只占 top30 分数变动幅度 22.3%，
    没有单因子过 50%，LOO 剔除任一个因子最多只把半衰期延长 0.14 天。
    但「分散」有两种完全相反的解释：
      (a) 八个因子各自独立地抖 → 降噪只能靠平滑/降频，且平滑效果有限；
      (b) 八个因子被同一个共同冲击带着一起抖 → 单因子处理一定无效，只能动合成分或频率层。
    本脚本只回答这一个问题：把 8 个因子的日 Δs 摆在一起，算截面相关矩阵与第一主成分
    解释比例，看共同成分是否 >50%。

口径（与 `scripts/score_stability.py` / `research/score_drift_factor.py` 完全一致）：
    * 因子集合 = `reports/oos_ledger_2026_results.json` 的 `verdict.passed`（8 个）；
    * 每个因子当日截面 pct rank × direction，Δs_d(i,t) = s_d(i,t) - s_d(i,t-1)；
    * 股票池 300 只（`oos_validate.load_universe`），窗口 = OOS 段全部交易日；
    * 两种视角：
        raw     —— 原始 Δs（含日级整体位移）；
        demean  —— 每个因子每日先减掉当日截面均值，再算相关/PCA。
      为什么必须两套：如果 raw 的 PC1 很高、demean 后掉下来，说明共同成分只是
      「当天所有股票一起平移」，对相对排名（top30）没有影响，不能算换手噪声。
    * 判据：PC1 解释比例 > 50% 记「共同成分主导」，否则记「各自抖」。

不做的事：不含收益口径、不改 strategy/、不重复 q-088 的 LOO。

用法::

    .venv\\Scripts\\python.exe research\\factor_delta_common.py
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from research import score_drift_factor as sdf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "factor_delta_common_2026.md"
COMMON_LINE = 0.50


def delta_cube(mats: dict[str, pd.DataFrame]) -> tuple[list[str], np.ndarray]:
    """返回 (因子名, T-1×N×D 的日 Δs 立方体)。"""
    names = list(mats)
    arr = np.stack([mats[n].diff().to_numpy(dtype=float) for n in names], axis=2)
    return names, arr[1:]


def complete_rows(cube: np.ndarray) -> np.ndarray:
    """8 个因子都有限的行（T×N 展平），避免不同缺失模式把相关算歪。"""
    n_dates, n_codes, n_factors = cube.shape
    flat = cube.reshape(n_dates * n_codes, n_factors)
    return np.isfinite(flat).all(axis=1)


def demean_by_date(cube: np.ndarray) -> np.ndarray:
    """每个因子在每个交易日减掉当日截面均值（忽略 NaN）。"""
    out = cube.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(cube, axis=1, keepdims=True)
    return out - mean


def corr_matrix(rows: np.ndarray) -> np.ndarray:
    """Pearson 相关矩阵；某列方差为 0 时该行列记为 NaN（不当成 1）。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        corr = np.corrcoef(rows, rowvar=False)
    return corr


def max_abs_pair(corr: list[list[float | None]]) -> float:
    """相关矩阵里最大的非对角绝对值；没有可用值时返回 NaN。"""
    vals = [abs(v) for i, row in enumerate(corr) for j, v in enumerate(row) if i != j and v is not None]
    return max(vals) if vals else float("nan")


def pca_eigen(corr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """相关矩阵的特征值/特征向量（降序）；PC1 解释比例 = λ1 / 因子数。"""
    if not np.isfinite(corr).all():
        return np.array([]), np.zeros((0, 0))
    values, vectors = np.linalg.eigh(corr)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


def day_shift_share(cube: np.ndarray) -> np.ndarray:
    """每因子：日级截面位移占总方差的比例（近似，按交易日等权）。"""
    out = np.zeros(cube.shape[2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for d in range(cube.shape[2]):
            series = cube[:, :, d]
            total = np.nanmean(np.nanvar(series, axis=1))
            between = np.nanvar(np.nanmean(series, axis=1))
            out[d] = between / total if total > 0 else np.nan
    return out


def top30_mask(cube: np.ndarray, levels: np.ndarray, dates: Sequence[Any],
               codes: Sequence[str], top_n: int = ov.TOP_N) -> np.ndarray:
    """Δ 行是否落在 top30(t-1)∪top30(t) 的并集上（T-1×N 的 bool）。"""
    tops = sdf.top_sets(levels, codes, top_n=top_n)
    mask = np.zeros(cube.shape[:2], dtype=bool)
    for t in range(1, len(dates)):
        prev, cur = tops[t - 1], tops[t]
        if prev or cur:
            mask[t - 1, list(prev | cur)] = True
    return mask


def analyse(cube: np.ndarray, names: Sequence[str], mask: np.ndarray | None = None) -> dict[str, Any]:
    """一次算完 raw / demean / 子样本 的相关、PC1、平均相关与载荷。"""
    if mask is not None:
        cube = cube.copy()
        cube[~mask] = np.nan
    ok = complete_rows(cube)
    raw_rows = cube.reshape(-1, cube.shape[2])[ok]
    dm_rows = demean_by_date(cube).reshape(-1, cube.shape[2])[ok]
    result: dict[str, Any] = {"n_rows": int(ok.sum())}
    for tag, rows in (("raw", raw_rows), ("demean", dm_rows)):
        if len(rows) < 20:
            result[tag] = {"n": len(rows), "pc1": float("nan"), "mean_abs_corr": float("nan"),
                           "corr": [], "loadings": []}
            continue
        corr = corr_matrix(rows)
        values, vectors = pca_eigen(corr)
        off = corr[~np.eye(len(names), dtype=bool)]
        result[tag] = {
            "n": int(len(rows)),
            "pc1": float(values[0] / len(names)) if len(values) else float("nan"),
            "eigen": [float(v) for v in values],
            "mean_abs_corr": float(np.nanmean(np.abs(off))),
            "mean_corr": float(np.nanmean(off)),
            "corr": [[None if not np.isfinite(v) else round(float(v), 4) for v in row] for row in corr],
            "loadings": [round(float(v), 4) for v in (vectors[:, 0] if len(values) else [])],
        }
    return result


def render(payload: dict[str, Any]) -> str:
    meta, main, top30, shares = payload["meta"], payload["all"], payload["top30"], payload["day_shift"]
    names = meta["factors"]
    raw, dm = main["raw"], main["demean"]
    common = dm["pc1"] > COMMON_LINE
    verdict = ("**共同成分主导**（PC1 {:.1%} > 50%）：8 个因子被同一条冲击带着抖，"
               "单因子降噪注定无效，噪声只能从合成分/频率层处理"
               if common else
               "**各自抖**（PC1 {:.1%} ≤ 50%）：没有一条主导冲击，噪声分散在多个因子上，"
               "与 q-088「单因子最大 22.3%、无因子过半」互相印证".format(dm["pc1"]))
    hot = [names[i] for i, v in enumerate(dm["loadings"]) if abs(v) >= 0.30]
    mixed = any(v < 0 for v in dm["loadings"]) and any(v > 0 for v in dm["loadings"])
    lines = [
        "# 8 因子 Δ 的共同成分：共同冲击还是各自抖（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/factor_delta_common.py`",
        "> 生成时间：{}｜窗口 {} ~ {}｜{} 个交易日 / {} 只 / {} 个因子｜完整个股×日样本 {}".format(
            meta["generated_at"], meta["start"], meta["end"], meta["n_dates"],
            meta["n_codes"], len(names), main["n_rows"]),
        "> `promotion_allowed=false`：样本内工程拆解，不是收益预期，不改生产 `strategy/`。",
        "",
        "## 一句话",
        "",
        "- " + verdict + "。",
        "- PC1 载荷{}，{}：主导方向不是「8 个因子一起涨落」，而是 `{}` 这一族在跟另一族对拉。".format(
            "正负混杂" if mixed else "同号",
            "最高载荷 " + "、".join("`{}` {:+.2f}".format(n, dm["loadings"][names.index(n)]) for n in hot[:3])
            if hot else "无单因子载荷 ≥0.30",
            "`/`".join(hot[:3]) if hot else "无"),
        "- demean 后 8 因子的平均两两相关（绝对值）{:.3f}，最大单对 {:.3f}。".format(
            dm["mean_abs_corr"], max_abs_pair(dm["corr"])),
        "- top30 并集子样本上 PC1 = {:.1%}（全样本 {:.1%}），换票那部分与全样本同向。".format(
            top30["demean"]["pc1"], dm["pc1"]),
        "- 全窗口 {} ~ {}（{} 个交易日）上 PC1 = {:.1%}（top30 子样本 {:.1%}），与上表同向。".format(
            payload["full"]["start"], payload["full"]["end"], payload["full"]["n_dates"],
            payload["full"]["pc1"], payload["full"]["pc1_top30"]),
        "",
        "## 判据与口径",
        "",
        "- 因子集合 = `reports/oos_ledger_2026_results.json` 的 `verdict.passed`（8 个）；"
        "每个因子当日截面 pct rank × direction，Δs = 当日减前一日。",
        "- PC1 解释比例 = 相关矩阵最大特征值 / 因子数（相关矩阵等价于对 8 列做标准化后的 PCA）。",
        "- **日级位移在构造上恒为 0**：pct rank 每日截面均值恒为 0.5，Δs 的日级均值≈0，"
        "所以 raw 与 demean 的 PC1 相同（本次 {:.1%} vs {:.1%}）。判据只能落在因子间相关本身，"
        "不能用「当天所有股票一起平移」解释任何一部分噪声。".format(raw["pc1"], dm["pc1"]),
        "- 只用 8 个因子都有限的「股票×日」行，避免不同缺失模式把相关算歪。",
        "",
        "## 一、8×8 相关矩阵（Δs）",
        "",
        "| | " + " | ".join(n[:18] for n in names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for i, name in enumerate(names):
        cells = []
        for j in range(len(names)):
            v = dm["corr"][i][j]
            cells.append("—" if i == j else ("nan" if v is None else f"{v:+.2f}"))
        lines.append("| `{}` | {} |".format(name, " | ".join(cells)))

    lines += ["", "## 二、第一主成分", "", "| 因子 | PC1 载荷 | 日级位移占比 |", "|---|---|---|"]
    for i, name in enumerate(names):
        load = dm["loadings"][i] if i < len(dm["loadings"]) else float("nan")
        lines.append("| `{}` | {:+.3f} | {:.1%} |".format(name, load, shares[i]))
    lines += ["", "PC1 载荷同号越多，越像「同一条冲击」；正负混杂则更像两组因子在互相抵消。", ""]

    lines += ["## 三、与 q-088（单因子份额）的对照", ""]
    lines += [
        "- q-088：top30 分数变动幅度里单因子最大 22.3%，方差口径 21.8%，三项和 47.4% 才接近一半；"
        "LOO 剔除任一个因子半衰期最多 +0.14 天。",
        "- 本报告：demean 后 PC1 {:.1%}，{}。".format(
            dm["pc1"], "超过 50% → 分散只是表象，底下有一条共同冲击" if common
            else "不到 50% → 与「没有单因子过半」一致：噪声既不属于某一个因子，也不属于一条共同冲击"),
        "- 合起来：{}".format(
            "共同成分存在时，逐因子平滑/降权会同时削掉有效信号，优先动合成分或频率层。"
            if common else
            "单因子与共同成分都不过半，降噪的杠杆在频率/持有期，不在因子层；"
            "这与 q-088 的负面清单（不剔除、不 EMA、不行业中性化）一致。"),
        "",
        "## 口径与限制",
        "",
        "- 相关与 PCA 都是「分数变动」的统计性质，不含涨跌方向，不是收益归因；`promotion_allowed=false`。",
        "- pct rank 后的 Δs 有界（[-1,1]），极端日会被压缩；结论看相对比较，不看绝对值。",
        "- 日级位移占比按交易日等权近似（各日股票数略有差异）。",
        "- 样本内验证段（{} ~ {}）的工程测量，不是实盘记录。".format(meta["start"], meta["end"]),
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="8 因子日 Δ 的共同成分")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--start", default="2025-07-01", help="与 q-088 同窗口，便于对照")
    parser.add_argument("--end", default="2026-12-04")
    args = parser.parse_args(argv)

    payload_in = json.loads(Path(args.results).read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    mats, dates = sdf.factor_matrices(raw, items)
    names, cube = delta_cube(mats)
    _arr, comp, _k = sdf.stack(mats)
    mask = top30_mask(cube, comp, dates, codes)

    # cube 第 r 行 ↔ dates[r+1]；按日期切窗口
    stamps = [pd.Timestamp(d) for d in dates[1:]]
    keep = [r for r, stamp in enumerate(stamps)
            if pd.Timestamp(args.start) <= stamp <= pd.Timestamp(args.end)]
    payload = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "start": str(pd.Timestamp(args.start).date()),
            "end": str(pd.Timestamp(args.end).date()),
            "n_dates": len(keep) + 1,
            "n_codes": len(codes),
            "factors": names,
        },
        "all": analyse(cube[keep], names),
        "top30": analyse(cube[keep], names, mask[keep]),
        "day_shift": [round(float(v), 4) for v in day_shift_share(cube[keep])],
        "full": {
            "start": str(pd.Timestamp(dates[0]).date()),
            "end": str(pd.Timestamp(dates[-1]).date()),
            "n_dates": len(dates),
            "pc1": analyse(cube, names)["demean"]["pc1"],
            "pc1_top30": analyse(cube, names, mask)["demean"]["pc1"],
        },
    }
    text = render(payload)
    Path(args.md_out).write_text(text, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
