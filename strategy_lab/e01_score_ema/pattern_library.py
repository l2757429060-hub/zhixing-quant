"""
完美图形库管理 - 预计算案例特征，支持动态扩展
"""
import json
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from strategy_lab.e01_score_ema.pattern_config import B1_PERFECT_CASES, SIMILARITY_WEIGHTS, MIN_SIMILARITY_SCORE
from strategy_lab.e01_score_ema.pattern_feature_extractor import PatternFeatureExtractor
from strategy_lab.e01_score_ema.pattern_matcher import PatternMatcher

logger = logging.getLogger(__name__)


class B1PatternLibrary:
    """
    B1完美图形库
    - 预计算10个历史成功案例的特征向量
    - 支持序列化/反序列化（缓存）
    - 支持动态添加新案例
    - 为B2、B3等扩展预留空间
    """
    
    CACHE_FILE = Path(__file__).parent.parent / "data" / "b1_pattern_library_cache.json"
    
    def __init__(self, csv_manager):
        self.csv_manager = csv_manager
        self.extractor = PatternFeatureExtractor()
        self.matcher = PatternMatcher(SIMILARITY_WEIGHTS)
        self.cases = {}  # {case_id: {meta, features}}
        
        # 尝试从缓存加载，否则重新计算
        if not self._load_from_cache():
            self._build_library()
    
    def _build_library(self):
        """从本地CSV构建案例库"""
        logger.info("🏗️ 构建B1完美图形库...")
        
        for case in B1_PERFECT_CASES:
            try:
                df = self.csv_manager.read_stock(case["code"])
                
                if df.empty:
                    logger.info(f"  ⚠️ 跳过 {case['name']}({case['code']}): 无数据")
                    continue
                
                # 提取突破日期窗口的数据
                window_df = self._extract_window(df, case["breakout_date"], case["lookback_days"])
                
                if window_df.empty or len(window_df) < 10:
                    logger.info(f"  ⚠️ 跳过 {case['name']}: 日期 {case['breakout_date']} 附近数据不足")
                    continue
                
                # 提取特征
                features = self.extractor.extract(window_df)
                
                self.cases[case["id"]] = {
                    "meta": case,
                    "features": features,
                }
                logger.info(f"  ✅ {case['name']} - 特征提取完成")
                
            except Exception as e:
                logger.info(f"  ❌ {case['name']} 处理失败: {e}")
                continue
        
        # 保存缓存
        if self.cases:
            self._save_to_cache()
            logger.info(f"🏁 案例库构建完成: {len(self.cases)} 个案例")
        else:
            logger.info("⚠️ 警告: 没有成功加载任何案例")
    
    def _extract_window(self, df: pd.DataFrame, breakout_date: str, lookback_days: int):
        """提取突破日期前lookback天的数据（不包含突破当天）"""
        df = df.copy()
        
        # 确保date列是datetime
        if not pd.api.types.is_datetime64_any_dtype(df['date']):
            df['date'] = pd.to_datetime(df['date'])
        
        breakout_dt = pd.to_datetime(breakout_date)
        
        # 取突破日期之前的数据（不包含突破当天）
        # 这样才能捕捉到"突破前"的整理形态
        mask = df['date'] < breakout_dt
        filtered = df[mask]
        
        # 取breakout_date之前lookback_days天
        return filtered.head(lookback_days)
    
    def find_best_match(self, stock_code: str, stock_df: pd.DataFrame, lookback_days: int = 25) -> dict:
        """
        为单只股票找到最匹配的B1完美图形案例
        
        Args:
            stock_code: 股票代码
            stock_df: 股票数据
            lookback_days: 回看天数，默认25天
        """
        if not self.cases:
            return {
                "stock_code": stock_code,
                "best_match": None,
                "all_matches": [],
                "candidate_features": {},
            }
        
        # 提取候选股特征（使用指定回看天数）
        candidate_features = self.extractor.extract(stock_df, lookback_days=lookback_days)
        
        # 与所有案例对比
        matches = []
        for case_id, case_data in self.cases.items():
            try:
                similarity = self.matcher.match(
                    candidate_features,
                    case_data["features"]
                )
                
                matches.append({
                    "case_id": case_id,
                    "case_name": case_data["meta"]["name"],
                    "case_date": case_data["meta"]["breakout_date"],
                    "case_code": case_data["meta"]["code"],
                    "similarity_score": similarity["total_score"],
                    "breakdown": similarity["breakdown"],
                    "tags": case_data["meta"].get("tags", []),
                })
            except Exception as e:
                logger.info(f"  ⚠️ 匹配 {case_id} 失败: {e}")
                continue
        
        # 按相似度排序
        matches.sort(key=lambda x: x["similarity_score"], reverse=True)
        
        # 返回最佳匹配和所有匹配
        best_match = matches[0] if matches else None
        
        return {
            "stock_code": stock_code,
            "best_match": best_match,
            "all_matches": matches,
            "candidate_features": candidate_features,
        }
    
    def match_batch(self, stocks_data: list) -> list:
        """
        批量匹配多只股票
        stocks_data: [{code, df, stock_info}, ...]
        """
        results = []
        
        for stock in stocks_data:
            try:
                match_result = self.find_best_match(stock["code"], stock["df"])
                
                if match_result["best_match"]:
                    results.append({
                        "stock_code": stock["code"],
                        "stock_name": stock.get("name", ""),
                        **match_result,
                        **stock.get("info", {}),
                    })
            except Exception as e:
                logger.info(f"  ⚠️ 匹配 {stock['code']} 失败: {e}")
                continue
        
        # 按相似度排序
        results.sort(key=lambda x: x["best_match"]["similarity_score"] if x.get("best_match") else 0, reverse=True)
        
        return results
    
    def add_case(self, case_config: dict):
        """动态添加新案例"""
        try:
            # 重新计算该案例特征
            df = self.csv_manager.read_stock(case_config["code"])
            window_df = self._extract_window(
                df, 
                case_config["breakout_date"], 
                case_config.get("lookback_days", 25)
            )
            features = self.extractor.extract(window_df)
            
            self.cases[case_config["id"]] = {
                "meta": case_config,
                "features": features,
            }
            
            # 更新缓存
            self._save_to_cache()
            logger.info(f"✅ 新增案例: {case_config['name']}")
            
        except Exception as e:
            logger.info(f"❌ 添加案例失败: {e}")
    
    def remove_case(self, case_id: str):
        """移除案例"""
        if case_id in self.cases:
            del self.cases[case_id]
            self._save_to_cache()
            logger.info(f"✅ 移除案例: {case_id}")
    
    def list_cases(self):
        """列出所有案例"""
        return [
            {
                "id": case_id,
                "name": data["meta"]["name"],
                "code": data["meta"]["code"],
                "date": data["meta"]["breakout_date"],
            }
            for case_id, data in self.cases.items()
        ]
    
    def _save_to_cache(self):
        """序列化案例库到缓存"""
        try:
            cache_data = {}
            for case_id, case_data in self.cases.items():
                cache_data[case_id] = {
                    "meta": case_data["meta"],
                    "features": self._serialize_features(case_data["features"]),
                }
            
            with open(self.CACHE_FILE, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            logger.info(f"⚠️ 缓存保存失败: {e}")
    
    def _load_from_cache(self) -> bool:
        """从缓存加载案例库"""
        if not self.CACHE_FILE.exists():
            return False
        
        try:
            with open(self.CACHE_FILE, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            for case_id, data in cache_data.items():
                self.cases[case_id] = {
                    "meta": data["meta"],
                    "features": self._deserialize_features(data["features"]),
                }
            
            logger.info(f"📚 从缓存加载案例库: {len(self.cases)} 个案例")
            return True
            
        except Exception as e:
            logger.info(f"⚠️ 缓存加载失败: {e}，将重新构建")
            return False
    
    def _serialize_features(self, features: dict) -> dict:
        """序列化特征（处理numpy数组）"""
        serialized = {}
        for key, value in features.items():
            if isinstance(value, dict):
                serialized[key] = self._serialize_features(value)
            elif isinstance(value, list):
                serialized[key] = value
            elif isinstance(value, np.ndarray):
                serialized[key] = value.tolist()
            elif isinstance(value, (np.integer, np.floating)):
                serialized[key] = float(value)
            elif isinstance(value, (bool, np.bool_)):
                serialized[key] = bool(value)
            elif isinstance(value, str):
                serialized[key] = value
            else:
                serialized[key] = value
        return serialized
    
    def _deserialize_features(self, features: dict) -> dict:
        """反序列化特征"""
        deserialized = {}
        for key, value in features.items():
            if isinstance(value, dict):
                deserialized[key] = self._deserialize_features(value)
            elif isinstance(value, list):
                deserialized[key] = np.array(value)
            else:
                deserialized[key] = value
        return deserialized
    
    def clear_cache(self):
        """清除缓存，强制重新构建"""
        if self.CACHE_FILE.exists():
            self.CACHE_FILE.unlink()
        self.cases = {}
        logger.info("🗑️ 缓存已清除")

    # ── AI 闭环：候选 → 回测验证 → 永久入库 ──────────

    PENDING_FILE = Path(__file__).parent.parent / "data" / "pending_cases.json"
    CONFIRMED_FILE = Path(__file__).parent.parent / "data" / "confirmed_cases.json"
    REVIEW_CYCLE_DAYS = 90  # 确认案例每 90 天重新验证
    MAX_CONFIRMED_CASES = 50  # 永久库上限

    def promote_pending_via_backtest(
        self,
        start_date: str = "2024-01-01",
        end_date: str = None,
        min_profit_pct: float = 3.0,
        min_win_rate: float = 0.4,
    ) -> dict:
        """用回测验证 pending 候选，通过则永久入库。

        流程：pending → 15日窗口回测 → 盈利且胜率达标 → 确认入库(打时间戳)

        Returns: {promoted: [...], rejected: [...], remaining_pending: int}
        """
        from datetime import datetime as dt

        if end_date is None:
            end_date = dt.now().strftime('%Y-%m-%d')

        if not self.PENDING_FILE.exists():
            return {"promoted": [], "rejected": [], "remaining_pending": 0}

        try:
            pending = json.loads(self.PENDING_FILE.read_text(encoding='utf-8'))
        except Exception:
            return {"promoted": [], "rejected": [], "remaining_pending": 0}

        if not pending:
            return {"promoted": [], "rejected": [], "remaining_pending": 0}

        # 加载已确认库
        confirmed = self._load_confirmed()

        promoted = []
        rejected = []
        next_id = max(
            [int(cid.replace('case_', '')) for cid in list(self.cases.keys()) + list(confirmed.keys())] + [10]
        ) + 1

        for case in pending:
            code = case.get('code', '')
            if not code:
                continue

            try:
                # 跑一次轻量回测（15天窗口）
                bt_result = self._quick_backtest_verify(
                    code, start_date, end_date, hold_days=15
                )

                if bt_result['total_return'] >= min_profit_pct and bt_result['win_rate'] >= min_win_rate:
                    # 提取完整特征快照
                    df = self.csv_manager.read_stock(code)
                    features = {}
                    if not df.empty and len(df) >= 60:
                        try:
                            features = self.extractor.extract(df, lookback_days=25)
                        except Exception:
                            pass

                    case_id = f"case_{next_id:03d}"
                    confirmed[case_id] = {
                        "meta": {
                            "id": case_id,
                            "name": case.get('name', ''),
                            "code": code,
                            "breakout_date": case.get('date', ''),
                            "lookback_days": 25,
                            "tags": [case.get('category', ''), "AI推荐", "回测验证"],
                            "description": case.get('reason', ''),
                        },
                        "features": self._serialize_features(features),
                        "backtest": bt_result,
                        "confirmed_at": dt.now().strftime('%Y-%m-%d %H:%M'),
                        "review_at": (dt.now() + pd.Timedelta(days=self.REVIEW_CYCLE_DAYS)).strftime('%Y-%m-%d'),
                    }
                    next_id += 1
                    promoted.append({"case_id": case_id, "code": code, "name": case.get('name', ''),
                                     "profit": bt_result['total_return'], "win_rate": bt_result['win_rate']})
                    logger.info(f"  ✅ 回测通过 → 永久入库: {case_id} {case.get('name', code)} "
                          f"(收益{bt_result['total_return']:.1f}% 胜率{bt_result['win_rate']:.0%})")
                else:
                    rejected.append({
                        "code": code, "name": case.get('name', ''),
                        "profit": bt_result['total_return'],
                        "reason": f"收益{bt_result['total_return']:.1f}%<{min_profit_pct}% "
                                  f"或胜率{bt_result['win_rate']:.0%}<{min_win_rate:.0%}"
                    })
                    logger.info(f"  ❌ 回测不通过: {code} {case.get('name', '')} → {rejected[-1]['reason']}")

            except Exception as e:
                rejected.append({"code": code, "name": case.get('name', ''), "reason": str(e)})

        # 保存确认库 + 清除已处理的 pending
        self._save_confirmed(confirmed)
        # 同时更新活跃案例缓存
        for cid, cdata in confirmed.items():
            if cid not in self.cases:
                self.cases[cid] = {
                    "meta": cdata["meta"],
                    "features": self._deserialize_features(cdata["features"]),
                }
        self._save_to_cache()

        remaining = [p for p in pending if p.get('code', '') not in
                     {c['meta']['code'] for c in confirmed.values()}]
        # rejected 的也从 pending 清除
        rejected_codes = {r['code'] for r in rejected}
        remaining = [p for p in remaining if p.get('code', '') not in rejected_codes]
        self.PENDING_FILE.write_text(
            json.dumps(remaining, ensure_ascii=False, indent=2), encoding='utf-8')

        return {
            "promoted": promoted,
            "rejected": rejected,
            "remaining_pending": len(remaining),
            "total_confirmed": len(confirmed),
        }

    def review_stale_cases(self) -> dict:
        """定期复查已确认案例：过期的重新回测验证，失效的降级。

        每 REVIEW_CYCLE_DAYS 天检查一次。
        """
        from datetime import datetime as dt

        confirmed = self._load_confirmed()
        if not confirmed:
            return {"reviewed": 0, "kept": 0, "demoted": 0}

        today = dt.now()
        reviewed = 0
        kept = 0
        demoted = 0

        for cid, cdata in list(confirmed.items()):
            review_at_str = cdata.get('review_at', '')
            if not review_at_str:
                continue

            try:
                review_at = dt.strptime(review_at_str, '%Y-%m-%d')
            except ValueError:
                continue

            if today < review_at:
                continue  # 还没到复查时间

            reviewed += 1
            code = cdata['meta']['code']
            try:
                bt = self._quick_backtest_verify(code, hold_days=15)
                if bt['total_return'] > 0 and bt['win_rate'] >= 0.3:
                    # 仍然有效 → 更新复查时间
                    cdata['review_at'] = (today + pd.Timedelta(days=self.REVIEW_CYCLE_DAYS)).strftime('%Y-%m-%d')
                    cdata['backtest'] = bt  # 更新最新回测数据
                    kept += 1
                    logger.info(f"  🔄 案例 {cid} {cdata['meta']['name']} 复查通过，续期至 {cdata['review_at']}")
                else:
                    # 失效 → 降级
                    del confirmed[cid]
                    if cid in self.cases:
                        del self.cases[cid]
                    demoted += 1
                    logger.info(f"  🗑️ 案例 {cid} {cdata['meta']['name']} 失效降级 (收益{bt['total_return']:.1f}%)")
            except Exception as e:
                logger.info(f"  ⚠️ 复查 {cid} 失败: {e}")

        self._save_confirmed(confirmed)
        if demoted > 0:
            self._save_to_cache()

        return {"reviewed": reviewed, "kept": kept, "demoted": demoted}

    def list_pending_cases(self) -> list:
        """列出待确认的 AI 候选案例。"""
        if not self.PENDING_FILE.exists():
            return []
        try:
            return json.loads(self.PENDING_FILE.read_text(encoding='utf-8'))
        except Exception:
            return []

    def list_confirmed_cases(self) -> list:
        """列出所有回测验证通过的永久案例。"""
        confirmed = self._load_confirmed()
        return [
            {"id": cid, "name": c['meta']['name'], "code": c['meta']['code'],
             "confirmed_at": c.get('confirmed_at', ''),
             "review_at": c.get('review_at', ''),
             "profit": c.get('backtest', {}).get('total_return', 0),
             "win_rate": c.get('backtest', {}).get('win_rate', 0)}
            for cid, c in confirmed.items()
        ]

    # ── 内部 ──────────────────────────────────────

    def _quick_backtest_verify(self, code: str, start_date: str = "2024-01-01",
                               end_date: str = None) -> dict:
        """用真实策略回测验证候选案例。

        不走简化规则，而是跑实际 B1 策略的完整回测链路：
          calculate_indicators → select_stocks → 止盈止损离场
        策略逻辑完全不改，只通过回测引擎验证信号质量。
        """
        from datetime import datetime as dt

        if end_date is None:
            end_date = dt.now().strftime('%Y-%m-%d')

        df = self.csv_manager.read_stock(code)
        if df.empty or len(df) < 120:
            return {"total_return": -999, "win_rate": 0, "trades": 0, "error": "数据不足"}

        try:
            from backtest.engine import BacktestEngine
            from strategy_lab.e01_score_ema.bowl_rebound import BowlReboundStrategy
            from strategy_lab.e01_score_ema.strategy_registry import get_registry

            # 用标准 B1 参数初始化策略（与生产一致）
            registry = get_registry()
            registry.auto_register_from_directory("strategy")
            b1 = BowlReboundStrategy(params={
                'N': 2, 'M': 30, 'CAP': 4_000_000_000,
                'J_VAL': 20, 'duokong_pct': 5, 'short_pct': 4,
                'prior_shrink_days': 5,
                'macd': {'enabled': True, 'fast': 12, 'slow': 26, 'signal': 9,
                         'signal_lookback': 21, 'veto_mode': 'moderate'},
            })

            # 跑回测（仅此一只股票，真实策略链路）
            engine = BacktestEngine(
                initial_cash=100_000,
                hold_days=10,
                take_profit=0.15,
                stop_loss=-0.05,
                max_positions=5,
                position_size=0.2,
            )
            engine.data_dir = str(self.csv_manager.data_dir)
            engine.load_data(self.csv_manager, [code], start_date, end_date, [b1])
            engine.precompute_indicators([b1])

            # 记录信号
            trades = []
            for i, today in enumerate(engine.trading_days[60:], start=60):
                signals = engine._get_signals(b1, today)
                for sig in signals:
                    if sig['code'] == code:
                        trades.append({
                            'signal_date': str(today)[:10],
                            'category': sig.get('category', ''),
                            'reasons': sig.get('reasons', []),
                        })

            # 如果有信号 → 跑完整回测
            if trades:
                engine.run([b1])
                summary = engine.summary()
                return {
                    "total_return": round(float(summary.get('total_return', 0)), 2),
                    "win_rate": round(float(summary.get('win_rate', 0)), 3),
                    "trades": int(summary.get('total_trades', 0)),
                    "sharpe": round(float(summary.get('sharpe', 0)), 3),
                    "strategy": "BowlReboundStrategy",
                    "signals": trades[:10],
                }
            else:
                return {"total_return": 0, "win_rate": 0, "trades": 0,
                        "strategy": "BowlReboundStrategy", "note": "无信号"}

        except Exception as e:
            return {"total_return": -999, "win_rate": 0, "trades": 0, "error": str(e)}

    def _load_confirmed(self) -> dict:
        if not self.CONFIRMED_FILE.exists():
            return {}
        try:
            return json.loads(self.CONFIRMED_FILE.read_text(encoding='utf-8'))
        except Exception:
            return {}

    def _save_confirmed(self, confirmed: dict):
        # 上限裁剪
        if len(confirmed) > self.MAX_CONFIRMED_CASES:
            # 按确认时间排序，保留最新的
            sorted_items = sorted(
                confirmed.items(),
                key=lambda x: x[1].get('confirmed_at', ''),
                reverse=True
            )[:self.MAX_CONFIRMED_CASES]
            confirmed = dict(sorted_items)

        self.CONFIRMED_FILE.write_text(
            json.dumps(confirmed, ensure_ascii=False, indent=2),
            encoding='utf-8')
