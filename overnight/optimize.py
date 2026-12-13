"""通宵因子挖掘 + 组合回测循环。

流程：Qwen 4B 特调模型生成候选表达式 -> 训练/验证/测试三段 IC 门禁
-> 合格或接近合格的因子跑组合回测 -> 回写登记簿 -> 根据结果进化下一批想法。
所有轮次写入 data/reports/overnight/<run_id>/，可断点续跑。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "data" / "reports" / "overnight"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _deadline(until: str) -> datetime:
    now = datetime.now()
    hour, minute = (int(part) for part in until.split(":"))
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return target


def base_ideas() -> list[str]:
    ideas: list[str] = []
    for window in (5, 10, 20, 60, 120):
        ideas.append(f"{window}日价格反转：过去{window}日收益率最低的股票，未来更可能反弹")
        ideas.append(f"{window}日动量：过去{window}日收益率最高的股票，未来延续强势")
        ideas.append(f"{window}日波动率：过去{window}日收益波动越低，未来风险调整后收益越好")
        ideas.append(f"{window}日平均换手率：换手率异常高低与未来收益的关系")
        ideas.append(f"{window}日振幅：日内高低振幅所代表的情绪与未来收益")
        ideas.append(f"距离{window}日高点：收盘价接近区间高点的突破含义")
        ideas.append(f"{window}日成交量变化率：放量或缩量对后续收益的指示")
    extra = [
        "Amihud 非流动性：单位成交额带来的价格冲击，流动性差的股票是否有溢价",
        "收盘位置：收盘价在当日最高最低区间中的位置，衡量尾盘强弱",
        "隔夜跳空：开盘相对昨收的跳空幅度与日内反转",
        "VWAP 偏离：收盘价相对成交均价的偏离，衡量主动买卖压力",
        "量价相关：过去20日收益率与成交量的滚动相关性",
        "缩量回调：价格上涨后成交量收缩，是否代表健康调整",
        "放量滞涨：成交量放大但价格涨幅落后，是否代表派发",
        "高波动反转：高波动股票在超跌后的反转弹性",
        "低波动动量：低波动股票中的趋势延续",
        "市值中性反转：剔除流通市值影响后的短期反转",
        "换手率加权反转：高换手股票的反转是否更强",
        "碗口形态：价格在60日高点附近横盘、成交量收缩后突破",
        "反心理极值：极端振幅与极端换手同时出现后的反向机会",
        "趋势质量：20日收益为正且波动低的股票",
        "下行波动：只统计负收益日的波动率，是否更能解释风险",
        "收益偏度：过去60日收益偏度与未来收益",
        "成交额集中度：过去5日成交额占过去60日成交额比例",
        "价格效率：20日净涨幅除以20日累计绝对涨幅",
        "均线偏离：close 相对 20/60 日均线的偏离",
        "高低价差趋势：high-low 价差的趋势变化",
        "尾盘强度：close 相对 (high+low)/2 的位置",
        "跳空回补：大幅高开后回落，或低开后修复",
        "量价背离：价格新高但成交量未新高",
        "波动率收缩：20日波动率处于60日低位后的突破",
        "换手率反转：极端高换手后的短期回落",
        "市值与换手交互：小市值高换手的投机强度",
        "成交额加权动量：用成交额加权的价格趋势",
        "最大回撤修复：从60日高点回撤后的修复速度",
        "区间突破：close 突破过去60日最高价",
        "区间跌破：close 跌破过去60日最低价后的反转",
        "收益自相关：过去20日收益的一阶自相关",
        "成交量自相关：成交量放量后的持续性",
        "价量弹性：成交量变化1%对应的收益变化",
        "波动调整动量：动量除以20日波动率",
        "振幅收缩：连续低振幅后的波动扩张",
        "换手率趋势：5日均换手相对20日均换手",
        "资金流强度：收盘位置乘以成交额",
        "聪明钱：大成交额日的价格方向",
        "小单反转：低成交额日的价格反转",
        "趋势加速：20日动量相对60日动量的加速度",
        "趋势衰竭：60日动量高但20日动量转负",
        "超跌缩量：大幅下跌但成交量萎缩",
        "超涨放量：大幅上涨且成交量放大后的回落",
        "行业相对强弱不可用，改用市值分层内的相对反转",
        "波动率风险溢价：高波动组合的横截面收益差",
        "换手率流动性溢价：低换手股票的流动性溢价",
        "价格粘性：close 对成交均价的回归速度",
        "缺口延续：高开高走与低开低走",
        "日内反转：开盘到收盘的方向与次日收益",
        "成交量脉冲：单日异常放量后的5日收益",
        "成交量枯竭：连续缩量后的方向选择",
        "收益分布尾部：过去60日最差单日收益后的修复",
        "收益分布头部：过去60日最好单日收益后的延续",
        "波动率偏度：上行波动与下行波动之比",
        "市值加权换手：流通市值与换手率的交互",
        "价格通道：20日价格通道宽度与突破",
        "量价同步：价格与成交量同时新高的持续性",
        "量价背离反转：价格新高、成交量新低",
        "低开修复：低开幅度与日内修复",
        "高开回落：高开幅度与日内回落",
        "换手率极值：过去60日换手率分位与未来收益",
        "波动率极值：过去60日波动率分位与未来收益",
        "成交额极值：过去60日成交额分位与未来收益",
        "收益极值：过去60日单日收益极值与未来反转",
        "价格分位：close 在60日区间中的分位",
        "成交量分位：volume 在60日区间中的分位",
        "换手分位：turnover 在60日区间中的分位",
        "多因子组合：反转 + 低波动 + 低换手",
        "多因子组合：动量 + 低波动 + 放量",
        "多因子组合：反转 + 高振幅 + 高换手",
        "多因子组合：突破 + 缩量 + 低波动",
        "多因子组合：超跌 + 缩量 + 市值中性",
        "多因子组合：趋势 + 价格效率 + 成交额",
        "条件因子：只有低波动股票才使用反转",
        "条件因子：只有高换手股票才使用动量",
        "条件因子：只有收盘位置强才使用突破",
        "条件因子：只有市场市值分层内才使用反转",
    ]
    return ideas + extra


def _evolve(top: list[dict[str, Any]]) -> list[str]:
    ideas: list[str] = []
    for record in top[:5]:
        proposal = record.get("proposal") or {}
        expression = proposal.get("formula") or proposal.get("expression") or ""
        name = proposal.get("name") or "该因子"
        ideas.extend([
            f"把 {name}（{expression}）的窗口缩短到10日，观察是否更灵敏",
            f"把 {name}（{expression}）的窗口拉长到60日，观察是否更稳定",
            f"对 {name}（{expression}）做20日时序标准化后再排序",
            f"把 {name}（{expression}）与20日换手率做滚动相关，观察交互",
            f"把 {name}（{expression}）与20日波动率组合，做条件筛选",
            f"对 {name}（{expression}）取相反方向，检查是否方向判断反了",
            f"把 {name}（{expression}）乘以收盘位置，加入尾盘强弱信息",
            f"把 {name}（{expression}）与成交额变化率组合，过滤放量/缩量",
        ])
    return ideas


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


class Runner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.run_dir = Path(args.out_dir) / f"run_{datetime.now():%Y%m%d_%H%M}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "trials.jsonl"
        self.summary_path = self.run_dir / "summary.md"
        self.state_path = self.run_dir / "state.json"

        from factor_discovery.store import FactorRegistry
        self.registry = FactorRegistry()
        self.registry_path = self.registry.path

        from qwen_tuning.runtime import TaskQwen
        from factor_discovery.generator import FactorGenerator
        self.qwen = TaskQwen("factor_expr")
        self.generator = FactorGenerator(self.qwen.client)

        self.results: list[dict[str, Any]] = []
        self.ideas = base_ideas()
        self.idea_index = 0
        self.best = self.registry.top(8)

    def _health(self) -> bool:
        import requests
        try:
            return requests.get("http://127.0.0.1:8082/health", timeout=3).status_code == 200
        except Exception:
            return False

    def _restart_server(self) -> None:
        script = PROJECT_ROOT / "scripts" / "start_qwen35_lora.ps1"
        try:
            subprocess.Popen(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(35)
        except Exception:
            pass

    def _next_idea(self) -> str:
        if self.idea_index < len(self.ideas):
            idea = self.ideas[self.idea_index]
            self.idea_index += 1
            return idea
        evolved = _evolve(self.best)
        if evolved:
            self.ideas.extend(evolved)
            idea = self.ideas[self.idea_index]
            self.idea_index += 1
            return idea
        # 兜底：循环已有想法，靠去重避免重复
        idea = self.ideas[self.idea_index % len(self.ideas)]
        self.idea_index += 1
        return idea

    def run_one(self, idea: str) -> dict[str, Any]:
        from factor_discovery.evaluator import evaluate_proposals

        avoid = self.registry.expressions()
        generation = self.generator.propose(idea, n=1, avoid=avoid)
        if not generation.proposals:
            return {"idea": idea, "status": "no_proposal",
                    "rejected": generation.rejected[:2], "at": _now()}
        proposal = generation.proposals[0]
        if proposal.formula in avoid:
            return {"idea": idea, "status": "duplicate", "expression": proposal.formula, "at": _now()}

        evaluation = evaluate_proposals(generation.proposals, n_stocks=self.args.stocks)
        self.registry.save_batch(generation, evaluation)
        item = evaluation["results"][0]
        record = {
            "idea": idea,
            "status": "evaluated",
            "name": proposal.name,
            "expression": proposal.formula,
            "hypothesis": proposal.hypothesis,
            "direction": item["direction"],
            "eligible": item["eligible"],
            "reason": item["reason"],
            "train_ic": item["train"].get("ic_adj"),
            "val_ic": item["val"].get("ic_adj"),
            "test_ic": item["test"].get("ic_adj"),
            "train_t": item["train"].get("t_stat"),
            "n_train": item["train"].get("n"),
            "at": _now(),
        }

        should_backtest = bool(item["eligible"]) or abs(float(item["val"].get("ic_adj") or 0)) >= self.args.backtest_ic
        if should_backtest:
            from factor_discovery.factor_backtest import run_factor_backtest
            bt = run_factor_backtest(
                name=proposal.name,
                expression=proposal.formula,
                direction=item["direction"],
                top_n=self.args.top_n,
                stocks=self.args.stocks,
                rebalance="monthly",
                start="2024-01-01",
                end="2025-12-31",
                data_dir="data",
            )
            summary = bt.get("summary") or {}
            record["backtest"] = {
                "total_return": summary.get("total_return"),
                "annual_return": summary.get("annual_return"),
                "max_drawdown": summary.get("max_drawdown"),
                "sharpe": summary.get("sharpe_ratio"),
                "trades": summary.get("total_trades"),
                "win_rate": summary.get("win_rate"),
            }
            if record["eligible"]:
                # 只给通过门禁的因子挂完整回测，避免登记簿被研究性回测污染
                for saved in self.registry.load():
                    if (saved.get("proposal") or {}).get("formula") == proposal.formula:
                        self.registry.attach_backtest(saved["record_id"], bt)
                        break
        return record

    def summary(self) -> str:
        evaluated = [r for r in self.results if r.get("status") == "evaluated"]
        eligible = [r for r in evaluated if r.get("eligible")]
        backtests = [r for r in evaluated if r.get("backtest")]
        bt_sorted = sorted(
            backtests,
            key=lambda r: float((r.get("backtest") or {}).get("sharpe") or -9),
            reverse=True,
        )
        lines = [
            f"# 通宵因子挖掘报告 {datetime.now():%Y-%m-%d %H:%M}",
            "",
            f"- 轮次：{len(self.results)}（评估 {len(evaluated)}，通过门禁 {len(eligible)}，回测 {len(backtests)}）",
            f"- 登记簿：`{self.registry_path}`",
            f"- 明细：`{self.log_path}`",
            "",
            "## 门禁通过因子",
            "",
        ]
        if eligible:
            lines += ["| 因子 | 表达式 | Val IC | Test IC | 回测 Sharpe | 总收益 |", "|---|---|---:|---:|---:|---:|"]
            for r in eligible[:15]:
                bt = r.get("backtest") or {}
                lines.append(
                    f"| {r['name']} | `{r['expression']}` | {r.get('val_ic')} | {r.get('test_ic')} | "
                    f"{bt.get('sharpe')} | {bt.get('total_return')} |"
                )
        else:
            lines.append("本轮没有因子通过 Bonferroni + 验证段方向一致门禁。")
        lines += ["", "## 回测表现最好的研究性因子", ""]
        if bt_sorted:
            lines += ["| 因子 | Sharpe | 总收益 | 最大回撤 | 胜率 | 是否过门禁 |", "|---|---:|---:|---:|---:|---|"]
            for r in bt_sorted[:15]:
                bt = r.get("backtest") or {}
                lines.append(
                    f"| {r['name']} | {bt.get('sharpe')} | {bt.get('total_return')} | "
                    f"{bt.get('max_drawdown')} | {bt.get('win_rate')} | {r.get('eligible')} |"
                )
        else:
            lines.append("还没有回测结果。")
        lines += ["", "## 失败原因 Top", ""]
        reasons: dict[str, int] = {}
        for r in evaluated:
            for part in str(r.get("reason") or "").split("；"):
                if part:
                    reasons[part] = reasons.get(part, 0) + 1
        for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1])[:10]:
            lines.append(f"- {count}x {reason}")
        lines += ["", "## 结论与下一步", "",
                  "- 优先关注同时通过训练/验证门禁、且回测 Sharpe 稳定的因子；单看 Test IC 不作为入选依据。",
                  "- 研究性回测只用于观察，不进入实盘或选股默认路径。",
                  "- 后续可把通过门禁的因子加入 `ml_factor` 或选股打分，但需要独立 walk-forward 与行业中性验证。"]
        text = "\n".join(lines) + "\n"
        self.summary_path.write_text(text, encoding="utf-8")
        return text

    def run(self) -> None:
        deadline = _deadline(self.args.until)
        print(f"run_dir={self.run_dir} deadline={deadline.isoformat()} server={self._health()}", flush=True)
        failures = 0
        while datetime.now() < deadline and len(self.results) < self.args.max_iterations:
            idea = self._next_idea()
            started = time.monotonic()
            try:
                if not self._health():
                    failures += 1
                    if failures >= 2:
                        self._restart_server()
                        failures = 0
                    record = {"idea": idea, "status": "server_down", "at": _now()}
                else:
                    record = self.run_one(idea)
                    failures = 0
            except Exception as exc:  # noqa: BLE001
                record = {"idea": idea, "status": "error", "error": str(exc),
                          "traceback": traceback.format_exc()[-1000:], "at": _now()}
                failures += 1
            record["elapsed_s"] = round(time.monotonic() - started, 2)
            self.results.append(record)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.state_path.write_text(json.dumps({
                "updated_at": _now(),
                "deadline": deadline.isoformat(),
                "iterations": len(self.results),
                "eligible": sum(1 for r in self.results if r.get("eligible")),
                "backtests": sum(1 for r in self.results if r.get("backtest")),
                "last": record,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            if record.get("status") == "evaluated":
                self.best = self.registry.top(8)
            if len(self.results) % 5 == 0:
                self.summary()
                print(f"[{len(self.results)}] {record.get('status')} {record.get('expression', '')} "
                      f"val_ic={record.get('val_ic')} {record.get('elapsed_s')}s", flush=True)
            time.sleep(self.args.sleep)

        self.summary()
        print(f"done {len(self.results)} trials -> {self.summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", default="07:30", help="运行到下一个该时刻")
    parser.add_argument("--max-iterations", type=int, default=400)
    parser.add_argument("--stocks", type=int, default=120)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--backtest-ic", type=float, default=0.025)
    parser.add_argument("--sleep", type=float, default=2.0)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    Runner(args).run()


if __name__ == "__main__":
    main()
