#!/usr/bin/env python3
"""
每日收盘后自动管线
  1. 增量数据更新（收盘后拉取当天数据）
  2. 数据质量检查（新鲜度/覆盖率/异常检测）
  3. 选股 + 多策略协同评分
  4. AI 选股分析 + 钉钉推送
  5. 异常告警（数据过期、选股异常、连续零信号、进程失败）
  6. 策略评估闭环（周五跑：AI 预测 vs 实际表现）

定时执行: 每个交易日 16:00
"""
import sys
import os
import io
import json
import logging
import time
from pathlib import Path
from datetime import datetime, timedelta

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from utils.logger import get_logger, run_scope
logger = get_logger(__name__)


def _today_selection_dirs(data_dir, day=None):
    """当日选股目录（只认含 selection.json 的目录，新结构优先、旧结构兜底）。

    历史教训：index.linked_selections 长期恒为空，盘后对账只能看到「15 个选股目录
    一个都没挂到 archive」这种二手症状。这里把「找目录」抽出来，让「挂上去」和
    「挂失败」都能被同一套口径判定。
    """
    from utils.trading_calendar import shanghai_now
    day = day or shanghai_now().strftime('%Y-%m-%d')
    root = Path(data_dir)
    out = []
    for base in (root / 'reports' / 'selections', root / 'reports'):
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir() or not d.name.startswith(day):
                continue
            if not (d / 'selection.json').exists():
                continue
            if d not in out:
                out.append(d)
    return out


def _link_selections(data_dir, report_dirs=None, day=None):
    """把当日选股目录挂到 current 数据版本；失败/无 current 必须可见，不许吞。

    返回 {status, candidates, linked, already, failed}，status 取值：
    ok / no_candidates / no_current / read_failed / link_failed / partial。
    """
    from utils.data_archive import DataArchive
    dirs = list(report_dirs) if report_dirs else _today_selection_dirs(data_dir, day=day)
    stats = {"status": "ok", "candidates": len(dirs), "linked": 0,
             "already": 0, "failed": 0}
    if not dirs:
        stats["status"] = "no_candidates"
        logger.info("归档关联: 当日没有选股目录，跳过")
        logger.event("archive.link", stage="selection", status="no_candidates")
        return stats

    arch = DataArchive(data_dir)
    try:
        current = arch.current()
    except Exception as exc:  # 索引损坏/读不到 —— 必须报，不能当成「没有归档」
        stats["status"] = "read_failed"
        logger.warning(f"归档关联失败：读不到归档索引 {exc}")
        logger.event("archive.link", level=logging.ERROR, stage="selection",
                     status="read_failed", error=f"{type(exc).__name__}: {exc}")
        return stats
    if not current:
        stats["status"] = "no_current"
        logger.warning(f"归档关联跳过：current 为空，{len(dirs)} 个选股目录没挂上")
        logger.event("archive.link", level=logging.WARNING, stage="selection",
                     status="no_current", candidates=len(dirs),
                     dirs=[d.name for d in dirs])
        return stats

    archive_id = current['archive_id']
    for d in dirs:
        try:
            added = arch.link_selection(archive_id, str(d))
            stats["linked" if added else "already"] += 1
        except Exception as exc:
            stats["failed"] += 1
            logger.warning(f"归档关联失败: {d.name} → {archive_id}: {exc}")
            logger.event("archive.link", level=logging.ERROR, stage="selection",
                         status="link_failed", archive=archive_id, dir=d.name,
                         error=f"{type(exc).__name__}: {exc}")

    if stats["failed"] and stats["linked"]:
        stats["status"] = "partial"
    elif stats["failed"]:
        stats["status"] = "link_failed"
    logger.info(f"归档关联: {stats['linked']} 新挂 / {stats['already']} 已挂 "
                f"/ {stats['failed']} 失败 → {archive_id}")
    logger.event("archive.link", stage="selection", status=stats["status"],
                 archive=archive_id, **{k: stats[k] for k in
                                        ("candidates", "linked", "already", "failed")})
    return stats


def _link_ai_report(result, data_dir):
    """有效报告包含正常空结果和失败诊断，不要求存在成功候选。

    走 `_link_selections` 同一入口：current 为空或写索引失败会留 warning/event，
    不再像以前那样静默跳过。
    """
    if result and result.get('report_dir'):
        _link_selections(data_dir, report_dirs=[result['report_dir']])


def main():
    from utils.trading_calendar import CalendarCoverageError, is_trading_day, shanghai_now
    now = shanghai_now()
    try:
        if not is_trading_day(now.date()) or now.hour < 16:
            logger.info("当前不是交易日盘后日线时段，跳过每日管线")
            logger.event("daily.skip", reason="not_trading_day_or_before_16",
                         now=now.strftime("%Y-%m-%d %H:%M"))
            return
    except CalendarCoverageError as exc:
        logger.error(str(exc))
        logger.event("daily.skip", level=logging.ERROR, reason="calendar_error",
                     error=str(exc))
        return

    started = time.monotonic()
    with run_scope("daily", trade_date=now.strftime("%Y-%m-%d")):
        _run_pipeline_body(now, started)


def _run_pipeline_body(now, started):
    from main import QuantSystem
    from utils.process_guard import ProcessGuard
    from utils.anomaly_alerts import AlertManager

    quant = QuantSystem("config/config.yaml")
    alerts = AlertManager(quant.notifier)
    guard = ProcessGuard("daily_pipeline")

    # ── 检查上次运行告警 ──
    guard_alert = guard.check_alert()
    if guard_alert and quant.notifier and quant.notifier.webhook_url:
        try:
            quant.notifier.send_markdown("进程守护告警", guard_alert)
        except Exception:
            pass

    try:
        with guard:
            logger.info("=" * 50)
            logger.info("每日管线启动 (进程守护已激活)")
            logger.info("=" * 50)
            logger.event("daily.start", trade_date=now.strftime("%Y-%m-%d"))

            # ---- 阶段 1: 数据更新 ----
            logger.info("阶段 1/5: 增量数据更新...")
            guard.heartbeat("update")
            try:
                quant.smart_update()
                # 数据归档快照
                try:
                    from utils.data_archive import DataArchive
                    arch = DataArchive(quant.data_dir)
                    arch.snapshot(
                        source=quant.config.get("data_source", "unknown"),
                        total_stocks=quant.csv_manager.get_stock_count(),
                        updated=getattr(quant, '_last_update_count', 0),
                        failed=getattr(quant, '_last_failed_count', 0),
                        reference_date=now.strftime("%Y-%m-%d"),
                    )
                except Exception as e:
                    logger.warning(f"数据归档失败: {e}")
                # 共享指标归档 — 盘后算一次，全系统复用
                try:
                    from data_sources.context import DataContext
                    dc = DataContext(quant.data_dir, csv_manager=quant.csv_manager)
                    if not dc.daily_ready():
                        manifest = dc.archive_daily()
                        logger.info(f"共享指标归档: ok={manifest['ok']} fail={manifest['fail']}")
                        # 数据测试结果推送钉钉
                        if manifest.get('freshness', {}).get('status') == 'stale':
                            alerts.send_data_alert(f"数据过期{manifest['freshness'].get('csv_stale_days')}天")
                        if manifest.get('signal_matrix'):
                            logger.info(f"信号矩阵已归档: {manifest['signal_matrix']['rows']}条")
                    else:
                        logger.info("共享指标今日已归档，跳过")
                except Exception as e:
                    logger.warning(f"共享指标归档失败: {e}")
                    if quant.notifier and quant.notifier.webhook_url:
                        try:
                            quant.notifier.send_markdown("归档失败", f"共享指标归档异常: {e}")
                        except Exception:
                            pass
            except Exception as e:
                logger.error(f"数据更新失败: {e}")
                alerts.send_update_failure(str(e), stage="update")
                logger.info("管线因更新失败而中止")
                logger.event("daily.stage", level=logging.ERROR, stage="update",
                             status="failed", error=f"{type(e).__name__}: {e}",
                             exc_info=True)
                return
            logger.info("阶段 1/5: 完成")
            logger.event("daily.stage", stage="update", status="done")

            # ---- 阶段 2: 数据质量检查 ----
            logger.info("阶段 2/5: 数据质量检查...")
            guard.heartbeat("quality_check")
            quality_report = {}
            try:
                from utils.data_quality import DataQualityChecker
                checker = DataQualityChecker(quant.data_dir)
                quality_report = checker.run_full_check()
            except Exception as e:
                logger.warning(f"数据质量检查失败: {e}")
                quality_report = {"healthy": False, "trade_ready": False,
                                  "errors": [str(e)], "trade_blockers": [str(e)]}
            if not quality_report.get("trade_ready", False):
                try:
                    alerts.send_health_check(quality_report)
                except Exception as exc:
                    logger.warning(f"数据门禁告警发送失败: {exc}")
                logger.error(f"数据质量门禁未通过，停止选股和交易: {quality_report.get('trade_blockers', [])}")
                logger.event("daily.stage", level=logging.ERROR, stage="quality",
                             status="blocked", blockers=quality_report.get('trade_blockers', [])[:5])
                return
            logger.info("阶段 2/5: 完成")
            logger.event("daily.stage", stage="quality", status="done",
                         healthy=quality_report.get("healthy"),
                         health_score=quality_report.get("health_score"))

            # ---- 阶段 3: 选股 + 协同评分 ----
            logger.info("阶段 3/5: 选股 + 多策略协同评分...")
            guard.heartbeat("selection")
            selection_count = 0
            consensus_text = ""
            scored = []
            results = {}
            try:
                # 传统选股（一次调用同时获取 results + stock_data）
                results, stock_names, stock_data = quant.select_stocks(
                    category='all', max_stocks=None, return_data=True
                )

                # 协同评分（非阻塞，失败不回滚选股结果）
                try:
                    from strategy.consensus import ConsensusScorer
                    scorer = ConsensusScorer(quant.registry)
                    scored = scorer.score(results, stock_data)
                    quant._last_consensus = scored
                    if scored:
                        consensus_text = scorer.format_report(scored, top_n=10)
                        logger.info(f"协同评分: {len(scored)} 只, "
                                    f"Top3: {', '.join(s['code'] for s in scored[:3])}")
                        if quant.notifier and quant.notifier.webhook_url:
                            try:
                                quant.notifier.send_markdown(
                                    "多策略协同评分", consensus_text
                                )
                            except Exception:
                                pass
                except Exception as e:
                    logger.warning(f"协同评分失败: {e}")

                selection_count = sum(
                    len(signals) for signals in results.values()
                )
            except Exception as e:
                logger.error(f"选股失败: {e}")
                logger.event("daily.stage", level=logging.ERROR, stage="selection",
                             status="failed", error=f"{type(e).__name__}: {e}", exc_info=True)
            logger.info("阶段 3/5: 完成")
            logger.event("daily.stage", stage="selection", status="done",
                         selected=selection_count, consensus=len(scored),
                         per_strategy={k: len(v) for k, v in (results or {}).items()})

            # 选股目录 → 数据版本关联（current 为空/写索引失败都留 warning + event）
            try:
                _link_selections(quant.data_dir)
            except Exception as e:
                logger.warning(f"归档关联异常: {e}")
                logger.event("archive.link", level=logging.ERROR, stage="selection",
                             status="exception", error=f"{type(e).__name__}: {e}")

            # ---- 阶段 3.5: 模拟盘交易 ----
            logger.info("阶段 3.5/5: 模拟盘交易...")
            try:
                from simulation import SimAccount, SimBroker
                from data_sources.context import DataContext
                dc = DataContext(quant.data_dir, csv_manager=quant.csv_manager)
                account = SimAccount.load_or_create("data/simulation")
                broker = SimBroker(account)
                # 信号在收盘后生成：排入下一交易日开盘的模拟委托。
                if scored:
                    broker.execute_signals(scored)
                # 检查离场 + 每日结算
                broker.daily_settle(dc)
                logger.info(f"模拟盘: 现金{account.cash/1e4:.0f}万 "
                            f"持仓{len(account.positions)}只 待成交{len(account.pending_orders)}只 "
                            f"收益{account.total_return_pct:+.1f}% "
                            f"胜率{account.win_rate:.0%}")
                # 成功交易反馈案例库
                recent_wins = [t for t in account.closed_trades[-10:]
                               if t.get('pnl_pct', 0) > 10]
                if recent_wins:
                    pending_file = Path("data/pending_cases.json")
                    existing = []
                    if pending_file.exists():
                        try:
                            existing = json.loads(pending_file.read_text(encoding='utf-8'))
                        except Exception:
                            pass
                    for t in recent_wins:
                        entry = {
                            'code': t['code'], 'name': t['name'],
                            'category': t.get('category', ''),
                            'reason': f"模拟盘盈利{t['pnl_pct']:.1f}% [{t.get('exit_reason','')}]",
                            'date': t.get('exit_date', ''),
                            'suggested_at': datetime.now().strftime('%Y-%m-%d %H:%M'),
                            'source': 'simulation',
                        }
                        if entry['code'] not in {e.get('code') for e in existing}:
                            existing.append(entry)
                    pending_file.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding='utf-8')
                    logger.info(f"模拟盘: {len(recent_wins)}个盈利交易推入候选案例库")
            except Exception as e:
                logger.warning(f"模拟盘交易异常: {e}")
                logger.event("daily.stage", level=logging.WARNING, stage="simulation",
                             status="error", error=f"{type(e).__name__}: {e}")

            # ---- 阶段 4: AI 分析 ----
            logger.info("阶段 4/5: AI 选股分析...")
            guard.heartbeat("ai_analysis")
            ai_count = 0
            ai_status = 'ok'
            try:
                from ai_selector.run_ai_analysis import run_ai_analysis
                result = run_ai_analysis(
                    category='all', max_stocks=None, top_n=None,
                    min_similarity=None, lookback_days=None,
                    no_dingtalk=False, config_file="config/config.yaml",
                )
                if result and result.get('ai_analyzed'):
                    ai_count = len(result['ai_analyzed'])
                    top_3 = [
                        f"{s['stock_code']} {s['stock_name']} AI:{s['ai_confidence']}%"
                        for s in result['ai_analyzed'][:3]
                    ]
                    logger.info(f"AI Top 3: {' | '.join(top_3)}")
                else:
                    logger.info("AI 分析未产出结果")
                _link_ai_report(result, quant.data_dir)
                if result is None:
                    ai_status = 'unavailable'
                elif result.get('ai_failed'):
                    ai_status = 'partial_failure' if result.get('ai_analyzed') else 'failed'
            except Exception as e:
                ai_status = 'failed'
                logger.error(f"AI 分析失败: {e}")
            logger.info(f"阶段 4/5: 结束，状态={ai_status}")
            logger.event("daily.stage", stage="ai", status=ai_status, analyzed=ai_count)

            # ---- 阶段 5: 告警 + 评估 ----
            logger.info("阶段 5/5: 异常检测与评估闭环...")
            guard.heartbeat("alerts_and_eval")

            # 5a. 选股异常
            alerts.record_selection(selection_count)
            alerts.send_selection_anomaly(selection_count)

            # 5b. 连续零信号
            zero_msg = alerts.check_consecutive_zero_signals()
            if zero_msg and quant.notifier and quant.notifier.webhook_url:
                try:
                    quant.notifier.send_markdown("连续零信号告警", zero_msg)
                except Exception:
                    pass

            # 5c. 置信度校准（每次运行都做）
            try:
                from strategy.calibration import CalibrationAnalyzer
                # 从 eval_loop 的原始预测数据构建校准输入
                from strategy.eval_loop import EvalLoop
                ev = EvalLoop(
                    data_dir=quant.data_dir,
                    reports_dir=str(project_root / 'data' / 'reports'),
                )
                cutoff = datetime.now() - timedelta(days=60)
                raw_preds = ev.load_reports_since(cutoff)
                if len(raw_preds) >= 20:
                    # 验证每条预测
                    verified = []
                    for p in raw_preds:
                        outcome = ev.verify_prediction(p, forward_days=5)
                        if outcome:
                            verified.append(outcome)
                    if len(verified) >= 15:
                        ca = CalibrationAnalyzer()
                        calib_report = ca.analyze(verified)
                        if "error" not in calib_report:
                            ca.send_dingtalk(calib_report, quant.notifier)
            except Exception as e:
                logger.warning(f"校准分析失败: {e}")

            # 5d. 评估闭环 + 参数优化（仅周五）
            if datetime.now().weekday() == 4:
                try:
                    # 独立构建 EvalLoop（历史缺陷：曾直接复用 5c try 块内
                    # 定义的 ev，5c 一旦在赋值前抛异常，周五评估必然
                    # NameError 失败）
                    from strategy.eval_loop import EvalLoop as _EvalLoop
                    ev = _EvalLoop(
                        data_dir=quant.data_dir,
                        reports_dir=str(project_root / 'data' / 'reports'),
                    )
                    eval_report = ev.evaluate(lookback_days=30, forward_days=5)
                    if not eval_report.get("skipped"):
                        ev.send_dingtalk(eval_report, quant.notifier)
                except Exception as e:
                    logger.warning(f"策略评估失败: {e}")

                # 参数自优化（每月第一周执行，耗时较长）
                if datetime.now().day <= 7:
                    try:
                        from strategy.param_optimizer import ParamOptimizer
                        opt = ParamOptimizer(data_dir=quant.data_dir)
                        result = opt.optimize(
                            strategy_name="BowlReboundStrategy",
                            param_grid={
                                "J_VAL": [15, 18, 20, 22, 25],
                                "N": [1.5, 2.0, 2.5, 3.0],
                                "M": [20, 25, 30, 35],
                            },
                            method="grid",
                            metric="sharpe_ratio",
                            max_stocks=500,
                        )
                        if "error" not in result and quant.notifier.webhook_url:
                            report_text = opt.format_report(result)
                            quant.notifier.send_markdown(
                                "策略参数优化报告", report_text
                            )
                    except Exception as e:
                        logger.warning(f"参数优化失败: {e}")

            # ── 阶段 5: 实盘反馈闭环 ──
            logger.info("阶段 5/5: 实盘反馈闭环")
            try:
                from simulation.feedback import load_account, analyze, build_report
                account = load_account()
                if account.get("closed_trades"):
                    analysis = analyze(account, days=30)
                    if "error" not in analysis and analysis["total_trades"] >= 5:
                        report = build_report(analysis)
                        # 存到 feedback 目录
                        from simulation.feedback import FEEDBACK_DIR
                        FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        (FEEDBACK_DIR / f"feedback_{ts}.md").write_text(report, encoding='utf-8')
                        # 有背离时推送到钉钉
                        if analysis.get("deviations"):
                            alerts_text = "\n".join(
                                f"- ⚠ {d['strategy']}: {d['metric']} 预期{d['expected']}%→实际{d['real']}%"
                                for d in analysis["deviations"] if d["alert"]
                            )
                            if alerts_text and quant.notifier and quant.notifier.webhook_url:
                                quant.notifier.send_markdown("实盘背离预警", f"## 策略衰减检测\n\n{alerts_text}")
                        logger.info(f"  反馈报告: {analysis['total_trades']}笔, 胜率{analysis['win_rate']}%")
                    else:
                        logger.info(f"  交易不足，跳过反馈")
                else:
                    logger.info("  无模拟交易记录，跳过")
            except Exception as e:
                logger.warning(f"反馈闭环失败: {e}")

            logger.info("=" * 50)
            logger.info("每日管线结束")
            logger.info("=" * 50)
            logger.event("daily.done", selected=selection_count, ai=ai_count,
                         ai_status=ai_status, consensus=len(scored),
                         duration_s=round(time.monotonic() - started, 1))

    except RuntimeError as e:
        # 进程锁冲突
        logger.warning(f"进程守护: {e}")
        logger.event("daily.blocked", level=logging.WARNING, reason="process_lock",
                     error=str(e))
        if quant.notifier and quant.notifier.webhook_url:
            try:
                quant.notifier.send_markdown(
                    "进程冲突",
                    f"## ⚠️ 管线未能启动\n{e}\n\n可能上一轮仍在运行。"
                )
            except Exception:
                pass


if __name__ == '__main__':
    main()
