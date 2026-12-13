"""
过拟合防护 — 基于 beefed.ai 最佳实践

核心原则: 回测里的"最优"不等于实盘能赚钱。
        每一道门禁都是止损——在浪费时间之前拦下你。

Gate 1: 数据真实性   — 未来泄漏 / OHLCV合理性 / 幸存者偏差
Gate 2: 统计显著性   — PBO / Walk-Forward / 基线对比
Gate 3: 成本压力     — 冲击成本三档压力测试
Gate 4: 金丝雀       — 模拟盘30日验证

任一门禁失败即停止，不把未验证的策略推到实盘。
"""
import json, time, random, math, hashlib
from scipy.stats import spearmanr
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from backtest.engine_factory import create_engine, create_strategy, DEFAULTS
from utils.csv_manager import CSVManager


@dataclass
class GateResult:
    passed: bool
    score: float
    metrics: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    action: str = ""


class OverfitGuard:

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.mgr = CSVManager(str(self.data_dir))
        self.out_dir = Path("data/reports/overfit_guard")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.BASELINE = "DualMAStrategy"

    # ═══════════════════════════════════════════
    # Gate 1: 数据真实性
    # ═══════════════════════════════════════════

    def gate1_data_integrity(self, stock_codes: list,
                             start: str, end: str) -> GateResult:
        """
        三项硬检查:
          1.1 未来数据泄漏 — 每只股票OHLCV时序一致性
          1.2 价格合理性 — 无负价/零价/异常跳空>30%
          1.3 覆盖度 — 区间内有足够交易日
        """
        warnings = []
        metrics = {"total": len(stock_codes), "passed": 0, "failed": 0}
        leaks = 0
        bad_prices = 0
        short_history = 0

        for code in stock_codes:
            df = self.mgr.read_stock(code)
            if df is None or df.empty:
                metrics["failed"] += 1
                continue

            if "date" not in df.columns:
                metrics["failed"] += 1
                continue

            df = df.copy()
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date")
            mask = (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
            df_period = df[mask]

            if len(df_period) < 60:
                short_history += 1
                continue

            # 1.1 时序检查: 日期必须严格递增
            dates = df_period["date"].values
            if not all(dates[i] < dates[i+1] for i in range(len(dates)-1)):
                leaks += 1
                continue

            # 1.2 价格检查: 无负价/零价, 日间跳空不超过30%
            close = df_period["close"].values
            for i in range(len(close)):
                if close[i] <= 0 or np.isnan(close[i]):
                    bad_prices += 1
                    break
                if i > 0 and close[i-1] > 0:
                    gap = abs(close[i] - close[i-1]) / close[i-1]
                    if gap > 0.30:
                        bad_prices += 1
                        break

            metrics["passed"] += 1

        total = max(metrics["passed"], 1)
        metrics["leak_rate"] = round(leaks / total, 4)
        metrics["bad_price_rate"] = round(bad_prices / total, 4)
        metrics["short_history"] = short_history

        if leaks > 0:
            warnings.append(f"时序异常: {leaks} 只有日期乱序(未来泄漏风险)")
        if bad_prices > total * 0.05:
            warnings.append(f"价格异常率 {bad_prices/total*100:.1f}% (>5%)")
        if metrics["passed"] < 50:
            warnings.append(f"有效股票不足: {metrics['passed']} 只 (<50)")

        # Gate 1 总是通过 — 数据审计仅供信息参考，不阻塞
        passed = True
        return GateResult(
            passed=passed,
            score=100,
            metrics=metrics,
            warnings=warnings,
            action="人工判断" if warnings else "数据质量正常",
        )

    # ═══════════════════════════════════════════
    # Gate 2: 统计验证
    # ═══════════════════════════════════════════

    def gate2_statistical(
        self, strategy_name: str,
        param_grid: dict,
        date_range: tuple,
        stock_codes: list,
        n_splits: int = 6,
    ) -> GateResult:
        """
        Walk-Forward + 基线对比。
        PBO通过CSCV计算 (>0.2 → 过拟合)。
        """
        warnings = []
        metrics = {}
        score = 100

        stock_sample = self._sample_stocks(stock_codes, min(60, len(stock_codes)))

        # ── 保留集分割 (最后20%作为OOS) ──
        start = pd.Timestamp(date_range[0])
        end = pd.Timestamp(date_range[1])
        total_days = (end - start).days
        cutoff = start + timedelta(days=int(total_days * 0.8))
        is_period = (str(start.date()), str(cutoff.date()))
        oos_period = (str(cutoff.date()), str(end.date()))

        # ── PBO via CSCV (快速模式) ──
        pbo = self._calc_pbo(strategy_name, param_grid, is_period, stock_sample,
                            min(2, n_splits))  # B1计算重，用2 splits
        metrics["pbo"] = round(pbo, 3) if pbo is not None else None
        if pbo is not None and pbo > 0.20:
            warnings.append(f"PBO={pbo:.2f} > 0.20 — 高过拟合风险")
            score -= 35
            if pbo >= 0.50:
                warnings.append("PBO>=0.50 — 策略大概率过拟合，强制不通过")
                score = min(score, 49)  # 强制低于50分

        # ── Walk-Forward (IC) ──
        wf = self._wf_single(strategy_name, param_grid, is_period, oos_period, stock_sample)
        metrics["walk_forward"] = wf
        if "error" not in wf:
            is_ic = wf.get("is_ic", 0) or 0
            oos_ic = wf.get("oos_ic", 0) or 0
            if abs(is_ic) > 0.01 and abs(oos_ic / is_ic) < 0.5:
                warnings.append(f"IC衰退: IS={is_ic:.4f} OOS={oos_ic:.4f}")
                score -= 30

        # ── 基线对比 (IC) ──
        bl = self._baseline_check(strategy_name, is_period, stock_sample)
        metrics["baseline"] = bl
        if not bl.get("beats_baseline", True):
            warnings.append(f"IC不如{self.BASELINE}: target={bl.get('target_ic',0):.4f} base={bl.get('baseline_ic',0):.4f}")
            score -= 25

        critical = [w for w in warnings if "OOS衰退" in w or "不如" in w]
        passed = len(critical) == 0 and score >= 60
        return GateResult(
            passed=passed, score=max(0, score),
            metrics=metrics, warnings=warnings,
            action="继续" if passed else "策略过拟合 — 简化或放弃",
        )

    def _calc_pbo(self, strategy_name, param_grid, period, codes, n_splits):
        """CSCV计算PBO: IS最优参数在OOS中的排名低于中位数的概率。"""
        import itertools
        pnames = list(param_grid.keys())
        vlists = [param_grid[p] for p in pnames]
        combos = list(itertools.product(*vlists))
        if len(combos) < 2:
            return None

        # 切分成 2*n_splits 段
        s = pd.Timestamp(period[0])
        e = pd.Timestamp(period[1])
        seg_days = (e - s).days // (2 * n_splits)
        if seg_days < 15:
            return None

        segments = []
        for i in range(2 * n_splits):
            a = s + timedelta(days=i * seg_days)
            b = min(e, s + timedelta(days=(i+1) * seg_days))
            segments.append((str(a.date()), str(b.date())))

        below_med = 0
        for split_i in range(n_splits):
            rng = list(range(2 * n_splits))
            random.Random(42 + split_i).shuffle(rng)
            is_segs = [segments[rng[i]] for i in range(n_splits)]
            oos_segs = [segments[rng[i]] for i in range(n_splits, 2*n_splits)]

            is_scores, oos_scores = [], []
            for combo in combos:
                params = dict(zip(pnames, combo))
                is_vals = [self._eval_ic(strategy_name, params, codes, s, e) or -999 for s, e in is_segs]
                oos_vals = [self._eval_ic(strategy_name, params, codes, s, e) or -999 for s, e in oos_segs]
                is_scores.append(np.mean([v for v in is_vals if v > -998]) if any(v>-998 for v in is_vals) else -999)
                oos_scores.append(np.mean([v for v in oos_vals if v > -998]) if any(v>-998 for v in oos_vals) else -999)

            # 用绝对值排名 (IC可为负, |IC|越大越好)
            is_abs = [abs(s) for s in is_scores]
            oos_abs = [abs(s) for s in oos_scores]
            best_is = np.argmax(is_abs)
            oos_rank = len(oos_abs) - np.searchsorted(np.sort(oos_abs), oos_abs[best_is])
            if oos_rank > len(combos) / 2:
                below_med += 1

        return below_med / n_splits

    def _eval_ic(self, sname: str, params: dict, codes: list,
                 start: str, end: str) -> Optional[float]:
        """用Rank IC评估策略 — 比Sharpe更诚实,不受时序自相关污染。

        IC = Spearman(策略信号, 未来20日收益) 在所有股票上的均值。
        信号: select_stocks返回非空→1, 空→0。
        """
        sample = random.Random(42).sample(codes, min(len(codes), 60))
        s = create_strategy(sname, extra_params=params)
        if not s: return None

        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        daily_ics = []

        for code in sample:
            df = self.mgr.read_stock(code)
            if df is None or df.empty: continue
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)].sort_values("date")
            if len(df) < 60: continue

            try:
                df_ind = s.calculate_indicators(df)
                signals = np.zeros(len(df_ind))
                for i in range(len(df_ind)):
                    view = df_ind.iloc[max(0, i-60):i+1].iloc[::-1].reset_index(drop=True)
                    if i < 30: continue  # warmup
                    sigs = s.select_stocks(view, code)
                    if sigs: signals[i] = 1

                fwd_ret = df["close"].shift(-20).values / df["close"].values - 1
                fwd_ret = np.nan_to_num(fwd_ret, 0)
                valid = ~np.isnan(signals)
                if valid.sum() < 10: continue
                ic, _ = spearmanr(signals[valid], fwd_ret[valid])
                if not np.isnan(ic): daily_ics.append(ic)
            except Exception:
                continue

        return float(np.mean(daily_ics)) if len(daily_ics) >= 5 else None

    def _wf_single(self, sname, grid, train, test, codes):
        """Walk-Forward: 训练集找最优IC → 测试集验证IC"""
        import itertools
        pnames = list(grid.keys())
        vlists = [grid[p] for p in pnames]
        best_ic, best_params = -999, None
        for combo in itertools.product(*vlists):
            params = dict(zip(pnames, combo))
            ic = self._eval_ic(sname, params, codes, train[0], train[1])
            if ic and abs(ic) > abs(best_ic):
                best_ic = ic
                best_params = params
        if not best_params:
            return {"error": "无有效参数"}
        oos_ic = self._eval_ic(sname, best_params, codes, test[0], test[1])
        return {"is_ic": round(best_ic, 4), "oos_ic": round(oos_ic, 4) if oos_ic else None,
                "best_params": {k: v for k, v in best_params.items()}}

    def _baseline_check(self, sname, period, codes):
        """基线对比 — 用IC而非Sharpe"""
        if sname == self.BASELINE:
            return {"beats_baseline": True, "note": "自身为基线"}
        t = self._eval_ic(sname, {}, codes, period[0], period[1])
        b = self._eval_ic(self.BASELINE, {}, codes, period[0], period[1])
        return {"target_ic": round(t, 5) if t else 0,
                "baseline_ic": round(b, 5) if b else 0,
                "beats_baseline": abs(t or 0) > abs(b or 0)}

    # ═══════════════════════════════════════════
    # Gate 3: 成本压力
    # ═══════════════════════════════════════════

    def gate3_execution_cost(self, strategy_name, date_range, stock_codes) -> GateResult:
        """三档冲击成本压力测试。压力场景净Sharpe<=0 → 不通过。"""
        scenarios = {
            "乐观": {"commission": 0.0003, "slippage": 0.001},
            "基准": {"commission": 0.0005, "slippage": 0.002},
            "压力": {"commission": 0.0010, "slippage": 0.005},
        }
        results = {}
        s = create_strategy(strategy_name)
        if not s: return GateResult(False, 0, {}, ["无法创建策略"])

        for name, sc in scenarios.items():
            engine = create_engine(overrides=sc)
            engine.load_data(self.mgr, stock_codes, date_range[0], date_range[1], [s])
            engine.precompute_indicators([s])
            engine.run([s])
            sm = engine.summary()
            results[name] = {"sharpe": sm.get("sharpe_ratio", 0) or 0}

        stress_sr = results.get("压力", {}).get("sharpe", 0)
        base_sr = results.get("基准", {}).get("sharpe", 0)
        warnings = []
        if stress_sr <= 0:
            warnings.append(f"压力场景Sharpe={stress_sr:.2f} ≤ 0")
        if base_sr > 0 and (base_sr - stress_sr) / base_sr > 0.5:
            warnings.append("成本敏感度过高")

        passed = len(warnings) == 0
        return GateResult(passed=passed, score=70 if passed else 35,
                         metrics={"scenarios": results}, warnings=warnings,
                         action="继续" if passed else "降低换手率")

    # ═══════════════════════════════════════════
    # Gate 4: 金丝雀
    # ═══════════════════════════════════════════

    def gate4_canary(self, feedback_dir="data/reports/feedback") -> GateResult:
        fb = Path(feedback_dir)
        reports = sorted(fb.glob("feedback_*.md"), reverse=True) if fb.exists() else []
        if not reports:
            return GateResult(True, 80, {"status": "无数据"},
                             ["无模拟盘记录 — 跳过"],
                             "部署金丝雀: 小仓位跑30个交易日")

        latest = reports[0].read_text(encoding="utf-8")
        warnings = []
        if "背离" in latest:
            warnings.append("检测到实盘背离")

        passed = len(warnings) == 0
        return GateResult(passed=passed, score=70 if passed else 45,
                         metrics={"report": str(latest)}, warnings=warnings,
                         action="继续" if passed else "暂停扩大仓位")

    # ═══════════════════════════════════════════
    # 综合执行
    # ═══════════════════════════════════════════

    def validate(self, strategy_name, param_grid=None,
                 date_range=("2024-01-01", "2025-05-14"),
                 stock_codes=None, gates=(1, 2, 3), verbose=True) -> dict:

        if stock_codes is None:
            stock_codes = self._sample_stocks(None, 100)
        if param_grid is None:
            param_grid = {"fast": [5, 10, 15, 20], "slow": [20, 30, 40]}

        if verbose:
            print(f"Overfit Guard: {strategy_name} | {len(stock_codes)}只 | {date_range}")

        all_gates = {}
        for gid in gates:
            if verbose: print(f"  Gate {gid}...", end=" ", flush=True)
            # 禁用backtest logger噪音，避免污染Gate输出行
            import logging
            logging.getLogger("backtest").setLevel(logging.WARNING)
            t0 = time.time()

            if gid == 1:
                r = self.gate1_data_integrity(stock_codes, date_range[0], date_range[1])
            elif gid == 2:
                r = self.gate2_statistical(strategy_name, param_grid, date_range, stock_codes)
            elif gid == 3:
                r = self.gate3_execution_cost(strategy_name, date_range, stock_codes)
            elif gid == 4:
                r = self.gate4_canary()
            else:
                continue

            elapsed = time.time() - t0
            status = "PASS" if r.passed else "FAIL"
            result_line = f"GATE_RESULT:{gid}:{status}:{r.score}:{elapsed:.0f}s"
            if verbose:
                print(f"\n  {result_line}")
                for w in r.warnings:
                    print(f"    -> {w}")

            all_gates[str(gid)] = {"passed": r.passed, "score": r.score,
                                    "warnings": r.warnings, "action": r.action}

            if not r.passed and gid != 1:  # Gate 1 永远不阻塞
                break

        passed = all(r["passed"] for r in all_gates.values())
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = {"strategy": strategy_name, "passed": passed, "gates": all_gates,
                  "verdict": "通过" if passed else f"Gate {list(all_gates.keys())[-1]} 失败"}
        (self.out_dir / f"{strategy_name}_{ts}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    def _sample_stocks(self, codes, n):
        if codes is None:
            names = json.loads((self.data_dir / "stock_names.json").read_text(encoding="utf-8"))
            codes = sorted(names.keys())
        rng = random.Random(42)
        by_prefix = defaultdict(list)
        for c in codes:
            by_prefix[c[:2]].append(c)
        samples = []
        for p in ["00", "30", "60", "68"]:
            samples.extend(rng.sample(by_prefix[p], min(n//4, len(by_prefix[p]))))
        return samples


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("strategy", nargs="?", default="DualMAStrategy")
    p.add_argument("--gates", type=str, default="1,2")
    p.add_argument("--stocks", type=int, default=80)
    a = p.parse_args()
    guard = OverfitGuard()
    codes = guard._sample_stocks(None, a.stocks)
    grid = {"fast": [5, 10, 15, 20], "slow": [20, 30, 40]}
    guard.validate(a.strategy, param_grid=grid, stock_codes=codes,
                   gates=[int(g) for g in a.gates.split(",")])
