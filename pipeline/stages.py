"""
Pipeline Stages — 选股流水线各阶段。

每个 Stage 负责单一职责：
  1. DataLoadStage   — 加载股票列表 + 名称 + 市值
  2. IndicatorStage  — 共享指标预计算
  3. StrategyStage   — 四策略并行扫描
  4. PatternStage    — B1 完美图形匹配
  5. SignalStage     — 多信号源增强
  6. ScoreStage      — 协同评分 + 排序
  7. AIReviewStage   — AI 闭环审核
  8. OutputStage     — 报告生成 + 推送

策略信号逻辑（calculate_indicators / select_stocks）完全不动。
"""
import json
import os
import logging
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from typing import Optional

import pandas as pd

from .context import PipelineContext
from utils.shared_indicators import SharedIndicators
from utils.logger import get_logger

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════
# 策略扫描进程池 worker（模块级，保证可 pickle）
# 策略指标计算是 CPU 密集 + GIL 锁死的 pandas 小操作，线程加速≈0，
# 用多进程跑满 16 核。worker 从共享指标归档重载单只数据 → 跑全部策略。
# ═══════════════════════════════════════════════════════════════

_STRATEGY_WORKER = {}


def _strategy_worker_init(strategies, stock_names, realtime_caps, data_dir, category):
    """每进程初始化一次：策略实例 + 名称/市值映射 + 归档目录 + 分类过滤。"""
    from utils import logger as log_mod
    from utils.csv_manager import CSVManager
    # 子进程不写文件日志（多进程并发写 app.log 会把行写花），只保留控制台
    log_mod.decouple_worker_logging()
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'
    # 共享指标归档只解析一次：复用实例 + 固定归档日期，
    # 避免 worker 逐股 new 实例 + get_date() 遍历 reports_root 目录树
    si = SharedIndicators(data_dir)
    _STRATEGY_WORKER.update({
        'strategies': strategies,
        'stock_names': stock_names,
        'realtime_caps': realtime_caps,
        'data_dir': data_dir,
        'category': category,
        # csv_manager 供归档缺失时现场计算回退（与串行 IndicatorStage 一致）
        'csv_manager': CSVManager(data_dir),
        'si': si,
        'archive_date': si.get_date(),
    })


def _strategy_scan_worker(code):
    """单只股票跑全部策略，返回 (code, signals, indicator_df, cat_counts)。
    与串行 _run_serial 逻辑严格一致：同数据源、同过滤、同策略调用。
    """
    w = _STRATEGY_WORKER
    name = w['stock_names'].get(code, '未知')  # 默认值与串行一致
    # 与 _run_serial 严格一致：不做 ST/退市 预过滤（交由策略内部处理）
    try:
        # 复用 init 缓存的归档实例 + 固定日期，避免逐股扫目录
        df = w['si'].load_daily(
            code, csv_manager=w['csv_manager'], date_str=w['archive_date'])
    except Exception as e:
        # 单只损坏 CSV（read_csv 可能抛 out of memory 等）只跳过自己，
        # 绝不能炸掉整个进程池
        logger.warning(f"进程worker加载失败 {code}: {e}")
        logger.event("strategy.stock_load_error", level=logging.DEBUG, code=code,
                     error=f"{type(e).__name__}: {e}")
        return code, [], None, {}
    if df is None or df.empty or len(df) < 60:
        return code, [], None, {}
    df = df.sort_values('date', ascending=False).reset_index(drop=True)
    df['code'] = code

    signals = []       # [(s_name, signal_dict), ...]
    cat_counts = {}
    indicator_df = None
    for s_name, s_obj in w['strategies'].items():
        try:
            d2 = s_obj.calculate_indicators(df, w['realtime_caps'])
            sig_list = s_obj.select_stocks(d2, name)
            if sig_list:
                for s in sig_list:
                    cat = s.get('category', 'unknown')
                    cat_counts[cat] = cat_counts.get(cat, 0) + 1
                    if w['category'] == 'all' or cat == w['category']:
                        signals.append((s_name, s))
                        indicator_df = d2
        except Exception as e:
            # 与串行 _run_serial 一致：记录策略失败，不静默掩盖系统性崩溃
            logger.warning(f"策略 {s_name} 处理 {code} 失败: {e}")
    return code, signals, indicator_df, cat_counts


# ═══════════════════════════════════════════════════════════════
# Stage 基类
# ═══════════════════════════════════════════════════════════════

class Stage:
    """流水线 Stage 基类。"""
    name: str = "base"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        raise NotImplementedError

    def __repr__(self):
        return f"<Stage: {self.name}>"


# ═══════════════════════════════════════════════════════════════
# Stage 1: 数据加载
# ═══════════════════════════════════════════════════════════════

class DataLoadStage(Stage):
    """加载股票列表、名称映射、批量实时市值。"""
    name = "data_load"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        dc = ctx.data

        # 股票代码列表
        all_codes = dc.list_stocks()
        if not all_codes:
            ctx.errors.append("没有股票数据")
            logger.event("dataload.empty", level=logging.ERROR)
            return ctx
        ctx.stock_codes = all_codes[:ctx.max_stocks] if ctx.max_stocks else all_codes
        logger.info(f"[{self.name}] 股票总数: {len(ctx.stock_codes)}")

        # 名称映射
        ctx.stock_names = dc.get_stock_names()
        logger.info(f"[{self.name}] 名称映射: {len(ctx.stock_names)} 条")

        # 批量市值
        ctx.realtime_caps = dc.get_market_caps(ctx.stock_codes)
        logger.info(f"[{self.name}] 实时市值: {len(ctx.realtime_caps)} 只")
        cap_ratio = (len(ctx.realtime_caps) / len(ctx.stock_codes)) if ctx.stock_codes else 0
        logger.event("dataload.done", codes=len(ctx.stock_codes),
                     names=len(ctx.stock_names), caps=len(ctx.realtime_caps),
                     cap_coverage=round(cap_ratio, 3),
                     limited_by_max_stocks=bool(ctx.max_stocks))
        if ctx.stock_codes and len(ctx.realtime_caps) < max(1, len(ctx.stock_codes) // 10):
            # 市值覆盖率 <10% → 策略市值过滤将静默放行，必须醒目告警
            logger.warning(
                f"[{self.name}] 市值覆盖率过低: {len(ctx.realtime_caps)}/{len(ctx.stock_codes)}，"
                f"市值过滤将大面积默认放行（可能为行情接口不可用或网络受限），请检查 .mcap_cache.json 与日志"
            )
            logger.event("dataload.cap_coverage_low", level=logging.WARNING,
                         caps=len(ctx.realtime_caps), codes=len(ctx.stock_codes))

        return ctx


# ═══════════════════════════════════════════════════════════════
# Stage 2: 共享指标预计算
# ═══════════════════════════════════════════════════════════════

class IndicatorStage(Stage):
    """从归档加载共享指标 — 不再各自计算，直接读盘后批量归档。"""
    name = "indicator"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        dc = ctx.data

        # 优先从盘后归档批量加载
        batch = dc.get_stock_batch(ctx.stock_codes)
        valid = 0

        for code in ctx.stock_codes:
            name = ctx.stock_names.get(code, '')
            if any(kw in name for kw in ['退', '未知', '退市', '已退']):
                continue
            if name.startswith('ST') or name.startswith('*ST'):
                continue

            df = batch.get(code) if batch else None
            if df is None:
                df = dc.get_stock_data(code)
            if df is None or (hasattr(df, 'empty') and df.empty):
                continue
            if len(df) < 60:
                continue

            df = df.copy()
            df['code'] = code
            # 确保降序（共享指标存的是升序）
            if 'date' in df.columns:
                df = df.sort_values('date', ascending=False).reset_index(drop=True)
            ctx.stock_data[code] = df
            valid += 1

        logger.info(f"[{self.name}] 归档加载: {valid}/{len(ctx.stock_codes)} 只")
        ctx.stats['valid'] = valid
        logger.event("indicator.loaded", loaded=valid, requested=len(ctx.stock_codes),
                     batch=len(batch or {}),
                     skipped=len(ctx.stock_codes) - valid)
        return ctx


# ═══════════════════════════════════════════════════════════════
# Stage 3: 策略扫描
# ═══════════════════════════════════════════════════════════════

class StrategyStage(Stage):
    """并行执行所有策略的选股逻辑。

    策略本身 (calculate_indicators / select_stocks) 完全不动，
    只负责编排和并行调度。
    """
    name = "strategy"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if not ctx.strategies:
            ctx.errors.append("无可用策略")
            return ctx

        strategy_names = list(ctx.strategies.keys())
        codes = list(ctx.stock_data.keys())
        cat_counts = {}

        if ctx.parallel and len(codes) > 100:
            results = self._run_parallel(ctx, strategy_names, codes, cat_counts)
        else:
            logger.event("strategy.backend", backend="serial", stocks=len(codes),
                         strategies=strategy_names)
            results = self._run_serial(ctx, strategy_names, codes, cat_counts)

        ctx.results = results
        ctx.stats['cat_counts'] = cat_counts

        # 多周期共振：日线信号 + 周线确认 → 加分标记
        confirmed = 0
        for s_name, signals in results.items():
            if s_name not in ('BowlReboundStrategy', 'BrickChartStrategy'):
                continue
            for signal in signals:
                code = signal['code']
                # 不能用 `or`：DataFrame 的 __bool__ 会抛 ambiguous 错误，
                # 导致整个 strategy 阶段异常、结果被流水线错误隔离吞掉
                df = ctx.indicators.get(code)
                if df is None:
                    df = ctx.stock_data.get(code)
                if df is None or df.empty:
                    continue
                # 检查周线 MA20 > MA60（多头排列）
                w_ma20 = df.iloc[0].get('w_ma20', None)
                w_ma60 = df.iloc[0].get('w_ma60', None)
                if w_ma20 is not None and w_ma60 is not None and w_ma20 > w_ma60:
                    for s in signal.get('signals', []):
                        if '周线共振' not in s.get('reasons', []):
                            s['reasons'] = s.get('reasons', []) + ['周线共振']
                    confirmed += 1

        total = sum(len(v) for v in results.values())
        per_strategy = {name: len(signals) for name, signals in results.items()}
        for s_name, signals in results.items():
            for sig in signals:
                logger.event("signal.found", level=logging.DEBUG, strategy=s_name,
                             code=sig.get('code'),
                             stock_name=sig.get('name'),
                             categories=[s.get('category') for s in sig.get('signals', [])],
                             reasons=[r for s in sig.get('signals', [])
                                      for r in (s.get('reasons') or [])][:6])
        logger.info(f"[{self.name}] 策略扫描完成: {total} 个信号 (周线共振{confirmed})")
        logger.event("strategy.signals", total=total, per_strategy=per_strategy,
                     weekly_confirmed=confirmed, cat_counts=cat_counts,
                     scanned=len(codes))
        return ctx

    def _run_parallel(self, ctx, strategy_names, codes, cat_counts):
        """多进程策略扫描：CPU 密集指标计算被 GIL 锁死，线程加速≈0，
        改用进程池跑满多核。策略对象可 pickle（已实测 1272B），
        每进程一次 init 注入只读共享状态，逐股扫描互不依赖。"""
        num_workers = min(os.cpu_count() or 4, 16)
        results = {name: [] for name in strategy_names}
        indicators = {}
        logger.event("strategy.backend", backend="process", workers=num_workers,
                     stocks=len(codes), strategies=strategy_names)
        try:
            with ProcessPoolExecutor(
                    max_workers=num_workers,
                    initializer=_strategy_worker_init,
                    initargs=(ctx.strategies, ctx.stock_names,
                              ctx.realtime_caps, str(ctx.data.data_dir),
                              ctx.category)) as ex:
                for code, signals, indf, cc in ex.map(_strategy_scan_worker, codes):
                    for s_name, sig in signals:
                        results[s_name].append({
                            'code': code,
                            'name': ctx.stock_names.get(code, '未知'),
                            'signals': [sig],
                        })
                        indicators[code] = indf
                    for cat, cnt in cc.items():
                        cat_counts[cat] = cat_counts.get(cat, 0) + cnt
        except Exception as e:
            logger.warning(f"进程池策略扫描失败，回退线程模式: {e}")
            logger.event("strategy.backend_fallback", level=logging.WARNING,
                         backend="thread", reason=f"{type(e).__name__}: {e}")
            # ex.map 是惰性迭代，中途失败时 cat_counts 已写入部分已处理股，
            # 回退线程会重扫全部股 → 清空避免双计数
            cat_counts.clear()
            return self._run_parallel_threads(
                ctx, strategy_names, codes, cat_counts)

        ctx.indicators.update(indicators)
        return results

    def _run_parallel_threads(self, ctx, strategy_names, codes, cat_counts):
        """线程模式回退（进程池在 python -c 等场景不可 pickle 时）。"""
        num_workers = min(8, os.cpu_count() or 4)
        chunks = [codes[i::num_workers] for i in range(num_workers)]
        strategies = ctx.strategies
        results = {name: [] for name in strategy_names}
        indicators = {}
        logger.event("strategy.backend", backend="thread", workers=num_workers,
                     stocks=len(codes), strategies=strategy_names)

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(
                    self._process_chunk, chunk, ctx, strategy_names, strategies
                ): i for i, chunk in enumerate(chunks)
            }
            for future in as_completed(futures):
                try:
                    lr, li, lc = future.result()
                    for sn in strategy_names:
                        results[sn].extend(lr[sn])
                    indicators.update(li)
                    for cat, cnt in lc.items():
                        cat_counts[cat] = cat_counts.get(cat, 0) + cnt
                except Exception as e:
                    ctx.errors.append(f"并行 chunk 失败: {e}")
                    logger.event("strategy.chunk_failed", level=logging.ERROR,
                                 error=f"{type(e).__name__}: {e}", exc_info=True)

        ctx.indicators.update(indicators)
        return results

    def _run_serial(self, ctx, strategy_names, codes, cat_counts):
        strategies = ctx.strategies
        results = {name: [] for name in strategy_names}

        for i, code in enumerate(codes):
            df = ctx.stock_data.get(code)
            if df is None:
                continue
            name = ctx.stock_names.get(code, '未知')

            for s_name in strategy_names:
                try:
                    s_obj = strategies[s_name]
                    df_s = s_obj.calculate_indicators(df, ctx.realtime_caps)
                    signal_list = s_obj.select_stocks(df_s, name)
                    if signal_list:
                        for s in signal_list:
                            cat = s.get('category', 'unknown')
                            cat_counts[cat] = cat_counts.get(cat, 0) + 1
                            if ctx.category == 'all' or cat == ctx.category:
                                results[s_name].append({
                                    'code': code, 'name': name,
                                    'signals': [s]
                                })
                                ctx.indicators[code] = df_s
                except Exception as e:
                    logger.warning(f"策略 {s_name} 处理 {code} 失败: {e}")
                    logger.event("strategy.stock_error", level=logging.DEBUG,
                                 strategy=s_name, code=code,
                                 error=f"{type(e).__name__}: {e}")

            if (i + 1) % 200 == 0:
                total = sum(len(v) for v in results.values())
                logger.info(f"  进度: [{i+1}/{len(codes)}] 选出 {total} 只")

        return results

    @staticmethod
    def _process_chunk(chunk, ctx, strategy_names, strategies):
        """独立线程处理一个股票子集。"""
        local_results = {name: [] for name in strategy_names}
        local_indicators = {}
        local_cat_count = {}

        for code in chunk:
            name = ctx.stock_names.get(code, '未知')
            df = ctx.stock_data.get(code)
            if df is None:
                continue

            for s_name in strategy_names:
                try:
                    s_obj = strategies[s_name]
                    df_s = s_obj.calculate_indicators(df, ctx.realtime_caps)
                    signal_list = s_obj.select_stocks(df_s, name)
                    if signal_list:
                        for s in signal_list:
                            cat = s.get('category', 'unknown')
                            local_cat_count[cat] = local_cat_count.get(cat, 0) + 1
                            if ctx.category == 'all' or cat == ctx.category:
                                local_results[s_name].append({
                                    'code': code, 'name': name,
                                    'signals': [s]
                                })
                                local_indicators[code] = df_s
                except Exception as e:
                    logger.warning(f"策略 {s_name} 处理 {code} 失败: {e}")
                    logger.event("strategy.stock_error", level=logging.DEBUG,
                                 strategy=s_name, code=code,
                                 error=f"{type(e).__name__}: {e}",
                                 mode="thread")

        return local_results, local_indicators, local_cat_count


# ═══════════════════════════════════════════════════════════════
# Stage 4: B1 模式匹配
# ═══════════════════════════════════════════════════════════════

class PatternStage(Stage):
    """B1 完美图形匹配 — 选股结果与 10 个历史案例比对排序。"""
    name = "pattern"
    _B1_STRATEGIES = {"BowlReboundStrategy", "B1OptimizedStrategy"}

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if not ctx.enable_pattern:
            return ctx

        total_selected = sum(len(v) for v in ctx.results.values())
        if total_selected == 0:
            return ctx

        from strategy.pattern_config import MIN_SIMILARITY_SCORE, DEFAULT_LOOKBACK_DAYS
        from strategy.pattern_library import B1PatternLibrary

        try:
            library = B1PatternLibrary(ctx.data.csv)
            if not library.cases:
                logger.warning(f"[{self.name}] 案例库为空")
                logger.event("pattern.library_empty", level=logging.WARNING)
                return ctx
        except Exception as e:
            ctx.errors.append(f"案例库加载失败: {e}")
            logger.event("pattern.library_error", level=logging.ERROR,
                         error=f"{type(e).__name__}: {e}", exc_info=True)
            return ctx

        logger.event("pattern.start", selected=total_selected,
                     cases=len(getattr(library, "cases", []) or []),
                     lookback_days=ctx.lookback_days, min_similarity=ctx.min_similarity)

        matched = []
        skipped = 0

        for strategy_name, signals in ctx.results.items():
            # 案例库是 B1 形态库；只为原始 B1 信号写入相似度，避免将
            # B1 形态评分误作为其它策略的共振票。
            if strategy_name not in self._B1_STRATEGIES:
                continue
            for signal in signals:
                code = signal['code']
                name = signal.get('name', ctx.stock_names.get(code, '未知'))
                df = ctx.indicators.get(code)
                if df is None:
                    df = ctx.stock_data.get(code)
                if df is None or (hasattr(df, 'empty') and df.empty):
                    continue

                # 碗口结构硬校验（仍然执行，这是 B1 核心前置）
                if not Selector.validate_bowl_structure(df):
                    skipped += 1
                    continue

                try:
                    lookback = DEFAULT_LOOKBACK_DAYS if ctx.lookback_days is None else ctx.lookback_days
                    threshold = MIN_SIMILARITY_SCORE if ctx.min_similarity is None else ctx.min_similarity
                    match = library.find_best_match(code, df, lookback_days=lookback)
                    if match.get('best_match'):
                        best = match['best_match']
                        score = best.get('similarity_score', 0)
                        if score >= threshold:
                            raw_signals = signal.setdefault('signals', [])
                            # ConsensusScorer 从原始 signal 读取 similarity_score。
                            # 在此处写回，使模式阶段的结果真正参与随后的排序。
                            for raw_signal in raw_signals:
                                raw_signal['similarity_score'] = score

                            s = raw_signals[0] if raw_signals else {}
                            matched.append({
                                'stock_code': code,
                                'stock_name': name,
                                'strategy': strategy_name,
                                'category': s.get('category', 'unknown'),
                                'close': s.get('close', '-'),
                                'J': s.get('J', '-'),
                                'similarity_score': score,
                                'matched_case': best.get('case_name', ''),
                                'matched_date': best.get('case_date', ''),
                                'breakdown': best.get('breakdown', {}),
                                'tags': best.get('tags', []),
                            })
                except Exception as e:
                    logger.warning(f"匹配 {code} 失败: {e}")
                    logger.event("pattern.match_error", level=logging.DEBUG,
                                 code=code, error=f"{type(e).__name__}: {e}")

        matched.sort(key=lambda x: x['similarity_score'], reverse=True)
        ctx.matched = matched
        ctx.stats['pattern_skipped'] = skipped
        logger.info(f"[{self.name}] 匹配完成: {len(matched)} 只 (跳过 {skipped} 只)")
        logger.event("pattern.matched", matched=len(matched), skipped=skipped,
                     top=[(m['stock_code'], m['similarity_score']) for m in matched[:5]])
        return ctx


# ═══════════════════════════════════════════════════════════════
# Stage 5: 信号增强
# ═══════════════════════════════════════════════════════════════

class SignalStage(Stage):
    """多信号源增强 — 从归档加载，不再逐股请求API（盘后已算好）。"""
    name = "signal"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if not ctx.enable_signals:
            return ctx

        dc = ctx.data
        # 从归档加载信号矩阵（archive_daily时已算好）
        import pandas as pd
        signal_file = dc.data_dir / "reports" / (dc._latest_archive_date() or "latest") / "signal_matrix.csv"
        if signal_file.exists():
            try:
                matrix = pd.read_csv(signal_file)
                ctx.signal_matrix = matrix
                logger.info(f"[{self.name}] 信号矩阵(归档): {len(matrix)} 条")
                logger.event("signal.matrix", source="archive", rows=len(matrix),
                             file=str(signal_file))
                return ctx
            except Exception as exc:
                logger.event("signal.archive_unreadable", level=logging.WARNING,
                             file=str(signal_file), error=f"{type(exc).__name__}: {exc}")

        # 归档不可用 → 轻量降级（仅取候选股票的信号，不扫全市场）
        all_codes = []
        for signals in ctx.results.values():
            for s in signals:
                all_codes.append(s['code'])
        if not all_codes:
            logger.event("signal.matrix", source="skipped", reason="no_candidates")
            return ctx
        try:
            matrix = dc.build_signal_matrix(all_codes[:100])  # 最多100只
            if not matrix.empty:
                ctx.signal_matrix = matrix
                logger.info(f"[{self.name}] 信号矩阵(降级): {len(matrix)} 条")
            logger.event("signal.matrix", source="degraded", rows=len(matrix),
                         codes=len(all_codes[:100]))
        except Exception as e:
            ctx.errors.append(f"信号矩阵失败: {e}")
            logger.event("signal.matrix_error", level=logging.ERROR,
                         error=f"{type(e).__name__}: {e}", exc_info=True)

        return ctx


# ═══════════════════════════════════════════════════════════════
# Stage 6: 协同评分
# ═══════════════════════════════════════════════════════════════

class ScoreStage(Stage):
    """多策略协同评分 + AI 闭环参与 composite_score。"""
    name = "score"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        from strategy.consensus import ConsensusScorer

        scorer = ConsensusScorer()
        stock_data_for_score = {
            code: df for code, df in ctx.indicators.items()
        }

        scored = scorer.score(ctx.results, stock_data_for_score)

        # ── AI 审核反馈闭环 ──
        if ctx.ai_review:
            for item in scored:
                code = item['code']
                review = ctx.ai_review.get(code, {})
                if review.get('veto'):
                    item['composite_score'] *= 0.3  # AI 否决 → 打三折
                    item['ai_veto'] = True
                    item['ai_veto_reason'] = review.get('reason', '')
                elif review.get('boost'):
                    item['composite_score'] = min(item['composite_score'] * 1.2, 100)
                    item['ai_boost'] = True

        scored.sort(key=scorer.sort_key)
        ctx.consensus = scored

        # 行业分散过滤：单行业>40%的信号降权
        try:
            from utils.industry_classifier import IndustryClassifier
            ic = IndustryClassifier(str(ctx.data.data_dir))
            # 批量查行业，避免逐股走百度 API(0.3s限速)+每次全量写盘（349只曾达113s）
            industry_map = ic.get_industry_batch([s['code'] for s in scored])
            industry_counts = {}
            for s in scored:
                ind = industry_map.get(str(s['code']).zfill(6), '')
                s['industry'] = ind
                industry_counts[ind] = industry_counts.get(ind, 0) + 1
            total = len(scored)
            for s in scored:
                ind = s.get('industry', '')
                ratio = industry_counts.get(ind, 0) / max(total, 1)
                if ratio > 0.4:
                    s['composite_score'] *= 0.7  # 过度集中打七折
                    s['industry_overweight'] = True
            scored.sort(key=scorer.sort_key)
            ctx.consensus = scored
            logger.info(f"[{self.name}] 行业分散: {len(set(s.get('industry','') for s in scored))}个行业")
            logger.event("score.industry", industries=len(set(s.get('industry', '') for s in scored)),
                         overweight=sum(1 for s in scored if s.get('industry_overweight')))
        except Exception as e:
            logger.debug(f"行业分类跳过: {e}")
            logger.event("score.industry_skipped", level=logging.DEBUG,
                         error=f"{type(e).__name__}: {e}")

        logger.info(f"[{self.name}] 协同评分完成: {len(scored)} 只")
        logger.event("score.done", scored=len(scored),
                     vetoed=sum(1 for s in scored if s.get('ai_veto')),
                     boosted=sum(1 for s in scored if s.get('ai_boost')),
                     top=[(s.get('code'), round(float(s.get('composite_score', 0)), 1))
                          for s in scored[:5]])
        return ctx


# ═══════════════════════════════════════════════════════════════
# Stage 7: AI 闭环审核
# ═══════════════════════════════════════════════════════════════

class AIReviewStage(Stage):
    """AI 深度审核 — 不再是外挂打分卡，而是真正的闭环。

    1. 逐票审核 → 否决/加分 → 直接参与 ScoreStage
    2. 识别高质量信号 → 候选推入案例库
    3. 检测异常模式 → 建议策略参数调整方向
    """
    name = "ai_review"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if not ctx.enable_ai:
            return ctx

        # 收集候选（取各策略 Top N）
        candidates = self._collect_top_candidates(ctx)
        if not candidates:
            return ctx

        try:
            client, candidate_limit, workers, is_local = self._resolve_review_backend()
            if client is None:
                logger.info(f"[{self.name}] 没有可用的审核后端，跳过 AI 审核")
                logger.event("ai.skipped", reason="no_backend")
                return ctx
            if not client.is_available:
                logger.info(f"[{self.name}] 审核后端不可用，跳过 AI 审核")
                logger.event("ai.skipped", reason="backend_unavailable")
                return ctx

            logger.event("ai.backend", backend="local" if is_local else "deepseek",
                         model=getattr(client, "model", None),
                         candidates=len(candidates), limit=candidate_limit,
                         workers=workers)

            if is_local:
                # 本地模型不注入长参考文献，避免 8K 上下文被挤爆；适配器内用紧凑提示词
                system_prompt = ""
                logger.info(f"[{self.name}] 本地模型复核 {candidate_limit} 只（串行）")
            else:
                from ai_selector.ai_prompt_builder import SYSTEM_PROMPT
                from ai_selector.reference_loader import inject_into_prompt
                # 注入Z哥战法参考文献（反心理特征+买方知识圈）
                system_prompt = inject_into_prompt(SYSTEM_PROMPT)

            review_results = {}
            suggestions = {"new_cases": [], "param_hints": []}

            candidates15 = candidates[:candidate_limit]
            # 云端 AI 是网络 I/O，5 路并发；本地单实例必须串行（workers=1）
            with ThreadPoolExecutor(max_workers=min(workers, len(candidates15))) as ex:
                futures = [
                    ex.submit(self._review_one, cand, ctx, system_prompt, client)
                    for cand in candidates15
                ]
                for fut in as_completed(futures):
                    code, cand, parsed, err = fut.result()
                    if err is not None:
                        logger.warning(f"AI 审核 {code} 失败: {err}")
                        logger.event("ai.review_error", level=logging.WARNING,
                                     code=code, error=str(err)[:300])
                        continue
                    review_results[code] = parsed

                    # 高分 → 候选入库
                    if parsed.get('confidence', 0) >= 80:
                        suggestions['new_cases'].append({
                            'code': code,
                            'name': cand.get('name', ''),
                            'category': cand.get('category', ''),
                            'reason': parsed.get('reason', ''),
                            'date': datetime.now().strftime('%Y-%m-%d'),
                        })

            # 参数调整建议（从审核结果中检测系统性模式）
            suggestions['param_hints'] = self._detect_param_hints(review_results, candidates)

            # 更新静默列表（AI否决≥3次的股票30天内不再出信号）
            self._update_silence_list(review_results)

            ctx.ai_review = review_results
            ctx.ai_suggestions = suggestions
            logger.info(f"[{self.name}] AI 审核完成: {len(review_results)} 只, "
                        f"候选入库 {len(suggestions['new_cases'])} 只, "
                        f"参数建议 {len(suggestions['param_hints'])} 条")
            logger.event("ai.review_done", reviewed=len(review_results),
                         vetoed=sum(1 for r in review_results.values() if r.get('veto')),
                         boosted=sum(1 for r in review_results.values() if r.get('boost')),
                         high_confidence=len(suggestions['new_cases']),
                         param_hints=len(suggestions['param_hints']),
                         failed=len(candidates15) - len(review_results))
        except Exception as e:
            ctx.errors.append(f"AI 审核模块异常: {e}")
            logger.event("ai.failed", level=logging.ERROR,
                         error=f"{type(e).__name__}: {e}", exc_info=True)

        return ctx

    @staticmethod
    def _resolve_review_backend():
        """按配置/环境变量选择审核后端。

        返回 ``(client, 候选上限, 并发数, 是否本地)``；没有可用后端返回
        ``(None, 0, 0, False)``。

        配置（config/config.yaml，gitignored）::

            ai_review:
              provider: deepseek     # deepseek / local
              local_fallback: false  # DeepSeek 无 key 时是否退到本地
              local_max_candidates: 5
        """
        from utils.config_loader import load_yaml_config

        config_path = Path(__file__).resolve().parents[1] / 'config' / 'config.yaml'
        config = load_yaml_config(config_path)
        section = config.get('ai_review') if isinstance(config, dict) else {}
        section = section if isinstance(section, dict) else {}

        provider = (os.environ.get('AI_REVIEW_PROVIDER')
                    or section.get('provider') or 'deepseek').strip().lower()
        local_limit = int(os.environ.get(
            'AI_REVIEW_LOCAL_MAX', section.get('local_max_candidates', 5)
        ))
        local_limit = max(1, min(local_limit, 10))
        fallback = str(section.get('local_fallback', False)).lower() in ('1', 'true', 'yes', 'on')

        if provider == 'local':
            from ai_selector.local_review_client import LocalReviewClient
            return LocalReviewClient(), local_limit, 1, True

        from ai_selector.deepseek_client import get_client
        ds_client = get_client()
        if ds_client.is_available:
            return ds_client, 15, 5, False

        if fallback:
            from ai_selector.local_review_client import LocalReviewClient
            logger.info("DeepSeek 不可用，按配置回退到本地模型复核")
            return LocalReviewClient(), local_limit, 1, True

        logger.info("DeepSeek API key 未配置，且未开启本地回退，跳过 AI 审核")
        return None, 0, 0, False

    @staticmethod
    def _update_silence_list(review_results: dict):
        """AI 否决 ≥3 次的股票加入静默列表，30天不再出信号。"""
        import json
        silence_file = Path('data/ai_silence.json')
        silence = {}
        if silence_file.exists():
            try:
                silence = json.loads(silence_file.read_text(encoding='utf-8'))
            except Exception:
                pass

        from datetime import datetime as dt, timedelta
        today = dt.now().strftime('%Y-%m-%d')
        expire = (dt.now() + timedelta(days=30)).strftime('%Y-%m-%d')

        for code, result in review_results.items():
            if result.get('veto'):
                if code not in silence:
                    silence[code] = {'count': 0, 'until': expire}
                silence[code]['count'] += 1
                silence[code]['until'] = expire
                if silence[code]['count'] >= 3:
                    logger.info(f"  🔇 {code} 被AI否决{silence[code]['count']}次，静默至{expire}")

        # 清理过期
        silence = {k: v for k, v in silence.items() if v.get('until', '') >= today}

        silence_file.parent.mkdir(parents=True, exist_ok=True)
        silence_file.write_text(json.dumps(silence, ensure_ascii=False), encoding='utf-8')

    @staticmethod
    def _detect_param_hints(review_results: dict, candidates: list) -> list:
        """从 AI 审核结果中检测策略参数调整方向。

        当多个股票出现相同的否决/加分模式时，建议调整对应参数。
        """
        hints = []
        veto_count = sum(1 for r in review_results.values() if r.get('veto'))
        boost_count = sum(1 for r in review_results.values() if r.get('boost'))
        total = len(review_results)

        if total == 0:
            return hints

        # 高否决率 → J值阈值可能太松
        if veto_count / total > 0.3:
            hints.append({
                'param': 'BowlReboundStrategy.J_VAL',
                'direction': 'tighten',
                'current_hint': 'AI连连否决，J值阈值可能太松，建议收紧J_VAL（如 20→15）',
                'severity': 'high' if veto_count / total > 0.5 else 'medium',
            })

        # 高加分率 → 当前参数可能偏严，可适当放宽
        if boost_count / total > 0.5 and total >= 5:
            hints.append({
                'param': 'BowlReboundStrategy.macd.enabled',
                'direction': 'review',
                'current_hint': 'AI持续加分，MACD过滤可能过严，建议检查veto_mode',
                'severity': 'low',
            })

        # J值普遍偏低
        j_vals = [c.get('J', 50) for c in candidates if isinstance(c.get('J'), (int, float))]
        if j_vals:
            avg_j = sum(j_vals) / len(j_vals)
            if avg_j < 15:
                hints.append({
                    'param': 'BowlReboundStrategy.J_VAL',
                    'direction': 'review',
                    'current_hint': f'候选平均J={avg_j:.1f}，极低，可能是极端超卖机会，也可能是市场崩盘',
                    'severity': 'medium',
                })

        return hints

    @staticmethod
    def _collect_top_candidates(ctx: PipelineContext) -> list:
        """收集各策略 Top 信号用于 AI 审核。跳过静默列表中的股票。"""
        import json
        silence = {}
        silence_file = Path('data/ai_silence.json')
        if silence_file.exists():
            try:
                silence = json.loads(silence_file.read_text(encoding='utf-8'))
            except Exception:
                pass

        today_str = datetime.now().strftime('%Y-%m-%d')
        seen = set()
        candidates = []
        for strategy_name, signals in ctx.results.items():
            for signal in signals:
                code = signal['code']
                if code in seen:
                    continue
                # 静默列表检查：30天内被AI否决≥3次的跳过
                si = silence.get(code, {})
                if si.get('count', 0) >= 3 and si.get('until', '') >= today_str:
                    continue
                seen.add(code)
                s = signal['signals'][0] if signal.get('signals') else {}
                candidates.append({
                    'code': code,
                    'name': signal.get('name', ''),
                    'strategy': strategy_name,
                    'category': s.get('category', ''),
                    'close': s.get('close', 0),
                    'J': s.get('J', '-'),
                    'reasons': s.get('reasons', []),
                })
        match_map = {m['stock_code']: m.get('similarity_score', 0) for m in ctx.matched}
        candidates.sort(key=lambda c: match_map.get(c['code'], 0), reverse=True)
        return candidates

    @staticmethod
    def _build_review_prompt(candidate: dict, ctx: PipelineContext) -> str:
        """构建单票审核 prompt。"""
        lines = [
            f"审核股票: {candidate['code']} {candidate['name']}",
            f"策略来源: {candidate['strategy']}",
            f"信号类型: {candidate['category']}",
            f"价格: {candidate['close']}",
            f"策略理由: {', '.join(candidate.get('reasons', []))}",
        ]
        # 市值/换手率上下文
        mcap = ctx.realtime_caps.get(candidate['code'], 0)
        if mcap:
            # DataContext 的统一契约是元；展示层才显式转换为亿元。
            lines.append(f"总市值: {mcap / 100_000_000:.0f}亿")
        # 信号矩阵增强
        if ctx.signal_matrix is not None and not ctx.signal_matrix.empty:
            row = ctx.signal_matrix[ctx.signal_matrix['code'] == candidate['code']]
            if not row.empty:
                lines.append(f"信号评分: composite={row.iloc[0].get('composite_score', '-')}")
        lines.append("\n请评估该信号质量，输出 JSON:")
        lines.append('{"confidence": 0-100, "veto": bool, "boost": bool, "reason": "一句话"}')
        return "\n".join(lines)

    @staticmethod
    def _parse_review_response(response: str) -> dict:
        """解析 AI 审核响应 — 兼容 JSON / markdown代码块 / 自然语言。

        DeepSeek 实测返回格式：
          ```json\\n{"confidence": 72, "veto": false, "boost": true, "reason": "..."}\\n```
        这里做多层 fallback：
          1. markdown ```json 代码块提取
          2. 裸 JSON 正则提取
          3. 中文键 JSON {"置信度": 85, "否决": false}
          4. 文本正则 fallback
        """
        import re
        result = {"confidence": 50, "veto": False, "boost": False, "reason": ""}

        # 提取 JSON 内容（可能被 markdown 代码块包裹）
        json_str = None
        md_match = re.search(r'```(?:json)?\s*\n?(\{[\s\S]*?\})\s*```', response)
        if md_match:
            json_str = md_match.group(1)
        else:
            json_match = re.search(r'\{[^{}]*\}', response)
            if json_match:
                json_str = json_match.group()

        if json_str:
            try:
                data = json.loads(json_str)
                result["confidence"] = int(data.get("confidence", data.get("置信度", 50)))
                result["veto"] = bool(data.get("veto", data.get("否决", False)))
                result["boost"] = bool(data.get("boost", data.get("推荐", data.get("加分", False))))
                result["reason"] = str(data.get("reason", data.get("理由", "")))
                return result
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

        # Fallback: 文本正则提取
        conf_match = re.search(r'(\d{1,3})\s*分', response)
        if conf_match:
            result['confidence'] = min(int(conf_match.group(1)), 100)

        if re.search(r'否决|不推荐|风险过高|不建议买入|pass', response):
            result['veto'] = True
            result['confidence'] = min(result['confidence'], 30)
        if re.search(r'推荐|强烈推荐|高分|优质信号|加分', response):
            result['boost'] = True
            if result['confidence'] < 70:
                result['confidence'] = max(result['confidence'], 70)

        reason_match = re.search(r'理由[：:]\s*(.+?)(?:[。\n]|$)', response)
        if reason_match:
            result['reason'] = reason_match.group(1).strip()[:100]
        elif not result.get('reason'):
            first_line = response.strip().split('\n')[0]
            if len(first_line) < 200 and not first_line.startswith('{'):
                result['reason'] = first_line[:100]

        return result

    def _review_one(self, cand, ctx, system_prompt, client):
        """单票 AI 审核（线程安全，只读 ctx，供并发调用）。

        审核是「confidence/veto/boost/reason 四字段」的轻量分类，用 low 思考强度，
        避免 max 档超长思维链把单次调用拖到 ~64s（192s 的根源）。
        """
        code = cand['code']
        try:
            response = client.chat(
                system_prompt,
                self._build_review_prompt(cand, ctx),
                temperature=0.3, max_tokens=800,
                reasoning_effort="low",
            )
            parsed = self._parse_review_response(response)
            return code, cand, parsed, None
        except Exception as e:
            return code, cand, None, str(e)


# ═══════════════════════════════════════════════════════════════
# Stage 8: 输出
# ═══════════════════════════════════════════════════════════════


def ensure_selection_contract(meta: dict, ts: str) -> dict:
    """保证归档 ``evaluation_metadata`` 带契约字段（q-568，写侧兜底）。

    正常路径 ``strategy.ranking_validation.snapshot_metadata`` 已给全：
    ``signal_date``=最新完整交易日、``point_in_time_complete``=bool。本函数只在
    字段缺失/类型不对时按归档时间戳 ``ts``（``YYYY-MM-DD_HHMMSS_ffffff``）补保守值，
    并把补过哪些键记进 ``meta["contract"]["patched"]`` —— 读侧
    （``pipeline/forward_ledger.py::resolve_archive_contract``）因此永远有原值可抄，
    forward record 不会只剩 None。

    **不把 False 改成 True**：这里只保证键在、类型对，不认证数据新鲜度；
    新鲜度仍由 ``snapshot_metadata`` 按"候选都有当天数据"判定。
    """
    from pipeline.forward_ledger import ARCHIVE_CONTRACT  # 契约名单一来源
    patched: list[str] = []
    signal = meta.get("signal_date")
    try:
        datetime.strptime(str(signal), "%Y-%m-%d")
    except ValueError:
        meta["signal_date"] = ts[:10]
        patched.append("signal_date")
    if not isinstance(meta.get("point_in_time_complete"), bool):
        meta["point_in_time_complete"] = False
        patched.append("point_in_time_complete")
    meta["contract"] = {"name": ARCHIVE_CONTRACT, "patched": patched}
    return meta


class OutputStage(Stage):
    """报告生成 + 归档 + 钉钉推送 + 案例库更新。"""
    name = "output"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        from pipeline.amv_gate import B1_STRATEGIES, enforce_amv_gate
        from pipeline.forward_ledger import record_b1_observation
        raw_b1_results = {
            name: list(signals) for name, signals in ctx.results.items()
            if name in B1_STRATEGIES
        }
        ctx = enforce_amv_gate(ctx)
        report = self._build_report(ctx)
        ctx.stats['report'] = report
        logger.info(f"[{self.name}] 报告生成完成")
        logger.event("output.report", lines=report.count("\n") + 1,
                     selected=sum(len(v) for v in ctx.results.values()),
                     matched=len(ctx.matched), consensus=len(ctx.consensus))

        # 归档
        self._archive(ctx, report)
        try:
            ctx.stats['forward_observation'] = str(record_b1_observation(ctx, raw_b1_results))
            logger.event("output.forward_ledger", status="ok",
                         path=ctx.stats['forward_observation'],
                         b1_observations=sum(len(v) for v in raw_b1_results.values()))
        except Exception as exc:
            ctx.errors.append(f"前向观察账本写入失败: {exc}")
            logger.event("output.forward_ledger", level=logging.WARNING, status="error",
                         error=f"{type(exc).__name__}: {exc}")

        # AI 建议的候选案例 → 写入待确认文件
        if ctx.ai_suggestions.get('new_cases'):
            self._save_case_suggestions(ctx)

        return ctx

    def _build_report(self, ctx: PipelineContext) -> str:
        lines = [
            "=" * 60,
            f"📊 选股报告 — {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "=" * 60,
            f"候选股票: {ctx.stats.get('valid', 0)} 只",
        ]
        timing = ctx.stats.get('amv_timing', {})
        if timing:
            lines.append(f"原版0AMV择时: {timing.get('status')} | 允许新增买入: {timing.get('allow_new_entries', False)} | 信号日: {timing.get('signal_date', '-')} | 次一可成交开盘执行")
            if timing.get('reason'):
                lines.append(f"择时阻断原因: {timing['reason']}")
            if timing.get('exit_required') and timing.get('status') != 'validated':
                lines.append("区间外/数据不可用：禁止新增买入；已有持仓需按可成交条件处理退出。此流程不发送券商订单。")

        for s_name, signals in ctx.results.items():
            lines.append(f"\n## {s_name}: {len(signals)} 只")
            for sig in signals[:10]:
                code = sig['code']
                name = sig.get('name', '')
                for s in sig['signals']:
                    reasons = ', '.join(s.get('reasons', []))
                    lines.append(f"  {code} {name}: {s.get('close','-')} | {reasons}")

        if ctx.matched:
            lines.append(f"\n## B1 完美图形匹配 Top 5")
            for i, m in enumerate(ctx.matched[:5], 1):
                lines.append(
                    f"  {i}. {m['stock_code']} {m['stock_name']} "
                    f"相似度 {m['similarity_score']}% → {m['matched_case']}"
                )

        if ctx.consensus:
            lines.append(f"\n## 协同评分 Top 5")
            for i, s in enumerate(ctx.consensus[:5], 1):
                lines.append(
                    f"  {i}. {s['code']} {s['name']} "
                    f"得分 {s['composite_score']:.0f} [{s['macd_status']}]"
                )

        return "\n".join(lines)

    def _archive(self, ctx: PipelineContext, report: str):
        """归档到 data/reports/selections/。"""
        try:
            from core.archive import FileArchive

            ts = datetime.now().strftime('%Y-%m-%d_%H%M%S_%f')
            archive = FileArchive(ctx.data.data_dir / 'reports' / 'selections')
            archive_dir = archive.new_dir(ts)

            archive.write_text(archive_dir / 'report.md', report)

            # JSON 结构化存档
            from strategy.ranking_validation import snapshot_metadata
            meta = ensure_selection_contract(snapshot_metadata(ctx.stock_data, ctx.consensus), ts)
            if meta["contract"]["patched"]:
                logger.event("output.archive_contract_patched",
                             fields=meta["contract"]["patched"], dir=str(archive_dir))
            payload = {
                'timestamp': ts,
                'evaluation_metadata': meta,
                'stats': ctx.stats,
                'consensus': ctx.consensus,
                'matched': ctx.matched[:20],
                'ai_suggestions': ctx.ai_suggestions,
            }
            archive.write_json(archive_dir / 'selection.json', payload)

            ctx.stats['archive_dir'] = str(archive_dir)
            logger.event("output.archived", dir=str(archive_dir),
                         consensus=len(ctx.consensus), matched=len(ctx.matched),
                         ai_cases=len(ctx.ai_suggestions.get('new_cases', [])))
        except Exception as e:
            ctx.errors.append(f"归档失败: {e}")
            logger.event("output.archive_failed", level=logging.ERROR,
                         error=f"{type(e).__name__}: {e}", exc_info=True)

    def _save_case_suggestions(self, ctx: PipelineContext):
        """保存 AI 候选案例，并触发回测验证。"""
        try:
            pending_file = ctx.data.data_dir / 'pending_cases.json'
            existing = []
            if pending_file.exists():
                try:
                    existing = json.loads(pending_file.read_text(encoding='utf-8'))
                except Exception:
                    pass

            # 打时间标记
            now = datetime.now().strftime('%Y-%m-%d %H:%M')
            for case in ctx.ai_suggestions['new_cases']:
                case['suggested_at'] = now
                case['source'] = 'AI_review'

            existing.extend(ctx.ai_suggestions['new_cases'])
            # 去重
            seen = set()
            deduped = []
            for case in existing:
                cid = case.get('code', '')
                if cid not in seen:
                    seen.add(cid)
                    deduped.append(case)
            pending_file.write_text(
                json.dumps(deduped, ensure_ascii=False, indent=2),
                encoding='utf-8')
            logger.info(f"[{self.name}] 候选案例已保存: {len(deduped)} 个")

            # ── 触发回测验证 ──
            try:
                from strategy.pattern_library import B1PatternLibrary
                lib = B1PatternLibrary(ctx.data.csv)
                verify_result = lib.promote_pending_via_backtest()
                if verify_result.get('promoted'):
                    logger.info(f"[{self.name}] 回测验证通过 {len(verify_result['promoted'])} 个，已永久入库")
                if verify_result.get('rejected'):
                    logger.info(f"[{self.name}] 回测验证驳回 {len(verify_result['rejected'])} 个")
                logger.event("output.cases_verified",
                             promoted=len(verify_result.get('promoted', [])),
                             rejected=len(verify_result.get('rejected', [])),
                             pending=len(deduped))
            except Exception as e:
                logger.warning(f"[{self.name}] 回测验证异常: {e}")
                logger.event("output.cases_verify_failed", level=logging.WARNING,
                             error=f"{type(e).__name__}: {e}")

            # ── 保存 AI 参数调整建议 ──
            if ctx.ai_suggestions.get('param_hints'):
                hints_file = ctx.data.data_dir / 'ai_param_hints.json'
                try:
                    hints_file.write_text(
                        json.dumps(ctx.ai_suggestions['param_hints'], ensure_ascii=False, indent=2),
                        encoding='utf-8')
                    logger.info(f"[{self.name}] AI 参数建议已保存: {len(ctx.ai_suggestions['param_hints'])} 条")
                except Exception as e:
                    ctx.errors.append(f"参数建议保存失败: {e}")

        except Exception as e:
            ctx.errors.append(f"案例保存失败: {e}")


# 跨 Stage 引用（PatternStage 用到 Selector 的静态方法）
from selector import Selector
