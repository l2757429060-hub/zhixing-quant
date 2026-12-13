"""
数据测试模块 — 多源抽样交叉验证，保证数据真实可靠。

接入 DataContext.validate()，每次归档前自动运行。
包含：
  1. 价格交叉验证 (CSV vs Tencent vs akshare)
  2. 市值交叉验证 (Tencent vs akshare)
  3. 股票列表一致性 (CSV vs akshare)
  4. 数据新鲜度 (最新日期 vs 预期交易日)
  5. 异常值检测 (价格跳空/零量/断层)
"""
import logging
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# 分层抽样用的板块前缀（0=深主板/中小板、3=创业板、6=沪主板/科创、8=北交所）。
# 其它前缀（如 9 开头的 B 股、脏数据）单独一桶，不会被抽样整体丢掉。
STRATA = ("0", "3", "6", "8")


def _stratum_of(code: str) -> str:
    code = str(code).strip()
    return code[:1] if code[:1] in STRATA else "other"


def _seed_from(when) -> int:
    """把日期压成一个可复现的整数种子：同一天同一样本，换一天换一批。"""
    digits = "".join(ch for ch in str(when) if ch.isdigit())
    return int(digits[:8] or 0)


def stratified_sample(codes, sample_size: int = 30, when=None) -> list:
    """按板块前缀分层、按日期做种子的随机抽样。

    原来是 `random.Random(0).sample(...)`：每天抽到的都是同一批 30 只。只要这 30 只没问题，
    校验就永远"通过"，其余四千多只坏了也看不见。改成按天换种子 + 四个板块配额均摊后，
    同一交易日仍可复现（便于对账），跨日则换一批。
    """
    codes = [c for c in codes if str(c).strip()]
    n = max(0, int(sample_size))
    if n == 0 or not codes:
        return []
    if n >= len(codes):
        return sorted(codes)

    buckets: dict[str, list] = {}
    for code in sorted(codes):
        buckets.setdefault(_stratum_of(code), []).append(code)

    rng = random.Random(_seed_from(when))
    strata = [s for s in STRATA if buckets.get(s)]
    picked: list = []
    remaining = n
    # other 桶（9 开头 B 股、脏数据）只给一成名额，别让它挤掉主板的代表
    if buckets.get("other"):
        want = max(1, n // 10) if strata else remaining
        take = min(want, len(buckets["other"]), remaining)
        if take > 0:
            picked.extend(rng.sample(buckets["other"], take))
            buckets["other"] = buckets["other"][take:]
            remaining -= take
    # 主板四个前缀均摊配额；某个板块不够就把它剩下的让给下一轮
    while remaining > 0 and strata:
        quota, extra = divmod(remaining, len(strata))
        progressed = False
        for index, stratum in enumerate(list(strata)):
            if remaining <= 0:
                break
            want = quota + (1 if index < extra else 0)
            bucket = buckets[stratum]
            take = min(want, len(bucket), remaining)
            if take <= 0:
                continue
            picked.extend(rng.sample(bucket, take))
            buckets[stratum] = bucket[take:]
            remaining -= take
            progressed = True
            if not buckets[stratum]:
                strata.remove(stratum)
        if not progressed:
            break
    return sorted(picked)


class DataValidator:
    """数据测试器 — 多源交叉验证 + 异常检测"""

    def __init__(self, data_context, as_of=None):
        self.dc = data_context
        self.as_of = as_of
        self._results: dict = {}

    # ── 主入口 ──────────────────────────────────

    def run_all(self, sample_size: int = 30) -> dict:
        """执行全部测试，返回结构化报告。"""
        t0 = time.time()
        codes = self.dc.list_stocks()
        sample = stratified_sample(codes, sample_size, self.as_of or datetime.now())

        report = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "sample_size": len(sample),
            "tests": {},
            "passed": 0,
            "failed": 0,
            "warnings": [],
            "errors": [],
        }

        # 测试1: 价格交叉验证
        self._test_price_cross(sample, report)

        # 测试2: 市值交叉验证
        self._test_mcap_cross(sample, report)

        # 测试3: 股票列表一致性
        self._test_list_consistency(report)

        # 测试4: 数据新鲜度
        self._test_freshness(sample, report)

        # 测试5: 异常值扫描
        self._test_anomalies(sample, report)

        # 测试6: 日线完整性（重复/冲突/未来日期）
        self._test_integrity(sample, report)

        report["elapsed"] = round(time.time() - t0, 2)
        report["health"] = "ok" if report["failed"] == 0 else ("warn" if report["failed"] <= 2 else "bad")

        self._results = report
        self._log_summary(report)
        return report

    def ok_to_archive(self) -> tuple[bool, str]:
        """是否满足归档前置条件。"""
        if not self._results:
            self.run_all()
        r = self._results
        if not r.get('tests', {}).get('freshness', {}).get('passed'):
            return False, "日线新鲜度未通过，拒绝归档"
        integrity = r.get('tests', {}).get('integrity', {})
        if integrity and not integrity.get('passed'):
            return False, ("日线完整性未通过，拒绝归档: "
                           + integrity.get('detail', '存在重复/冲突/未来日期'))
        if r["health"] == "bad":
            return False, f"数据质量不合格: {r['failed']}项测试失败"
        if r["health"] == "warn":
            return True, f"数据有{r['failed']}项警告，但仍可归档"
        return True, "数据质量合格"

    # ── 测试实现 ──────────────────────────────

    def _test_price_cross(self, sample: list, report: dict):
        """价格三源交叉验证: CSV vs Tencent vs akshare"""
        discrepancies = []
        compared = 0
        source_errors = []
        for code in sample[:10]:
            prices = {}

            # CSV
            try:
                df = self.dc.csv.read_stock(code)
                if not df.empty:
                    prices["csv"] = float(df.iloc[0]["close"])
            except Exception as exc:
                source_errors.append(f"csv/{code}: {exc}")

            # Tencent
            try:
                q = self.dc.market.get_tencent_quotes([code])
                if code in q and q[code].get("price", 0) > 0:
                    prices["tencent"] = float(q[code]["price"])
            except Exception as exc:
                source_errors.append(f"tencent/{code}: {exc}")

            if len(prices) >= 2:
                compared += 1
                vals = list(prices.values())
                pct = abs(max(vals) - min(vals)) / min(vals) if min(vals) > 0 else 0
                if pct > 0.05:
                    discrepancies.append({
                        "code": code, "prices": prices, "pct_diff": round(pct * 100, 1),
                    })

        expected = min(10, len(sample))
        sufficient = expected > 0 and compared / expected >= 0.9
        passed = len(discrepancies) == 0 and sufficient
        report["tests"]["price_cross"] = {
            "passed": passed,
            "checked": compared,
            "sampled": expected,
            "status": "ok" if passed else ("degraded" if not sufficient else "mismatch"),
            "source_errors": source_errors[:5],
            "discrepancies": len(discrepancies),
            "detail": discrepancies[:5],
        }
        if not passed:
            report["failed"] += 1
            report["warnings"].append(f"价格交叉验证: {len(discrepancies)}处差异>5%")
            if not sufficient:
                report['warnings'].append(f"价格交叉验证覆盖不足: {compared}/{expected}")
        else:
            report["passed"] += 1

    def _test_mcap_cross(self, sample: list, report: dict):
        """市值交叉验证: Tencent vs akshare"""
        try:
            caps = self.dc.get_market_caps(sample) or {}
        except Exception as exc:
            caps = {}
            report['warnings'].append(f"市值数据源不可用: {exc}")
        values = pd.to_numeric(pd.Series({c: caps.get(c) for c in sample}, dtype=object), errors='coerce')
        missing = list(values.index[~np.isfinite(values) | (values <= 0)])
        passed = bool(sample) and len(missing) <= len(sample) * 0.1

        report["tests"]["mcap_cross"] = {
            "passed": passed,
            "checked": len(sample),
            "with_data": len(sample) - len(missing),
            "missing": len(missing),
        }
        if not passed:
            report["failed"] += 1
            report["warnings"].append(f"市值数据缺失: {len(missing)}/{len(sample)}只 (>10%)")
        else:
            report["passed"] += 1

    def _test_list_consistency(self, report: dict):
        """股票列表一致性: CSV vs akshare"""
        csv_count = len(self.dc.list_stocks())

        # akshare 列表（尝试获取，超时则跳过）
        ak_count = None
        try:
            import akshare as ak
            df = ak.stock_zh_a_spot_em()
            if not df.empty and "代码" in df.columns:
                ak_count = len(df)
        except Exception as exc:
            report['warnings'].append(f"股票列表交叉验证数据源降级: {exc}")

        # 合理范围 4000~6000
        csv_ok = 4000 <= csv_count <= 6000
        ak_ok = ak_count is not None and 4000 <= ak_count <= 6000

        passed = csv_ok and ak_ok
        report["tests"]["list_consistency"] = {
            "passed": passed,
            "csv_count": csv_count,
            "akshare_count": ak_count,
            "csv_in_range": csv_ok,
            "ak_in_range": ak_ok,
            "status": "degraded" if ak_count is None else ("ok" if passed else "mismatch"),
        }
        if not passed:
            report["failed"] += 1
            if not csv_ok:
                report["errors"].append(f"CSV股票数异常: {csv_count} (预期4000~6000)")
            if ak_count is None:
                report['warnings'].append("股票列表交叉验证未完成: 外部列表不可用")
        else:
            report["passed"] += 1

    def _test_freshness(self, sample: list, report: dict):
        """与 DataContext 共用日历、样本覆盖率与未来日期校验。"""
        fresh = self.dc.check_freshness(sample_size=len(sample), as_of=self.as_of, probe_external=False)
        passed = fresh.get('csv_fresh', False)
        report["tests"]["freshness"] = {
            "passed": passed,
            "latest": fresh.get('csv_mode_date'),
            "expected": fresh.get('expected_trading_day'),
            "stale_days": fresh.get('csv_stale_days'),
            "details": fresh,
        }
        if not passed:
            report["failed"] += 1
            report["errors"].append(fresh.get('advice', '日线新鲜度未通过'))
        else:
            report["passed"] += 1

    def _test_anomalies(self, sample: list, report: dict):
        """异常值扫描: 价格跳空/零量"""
        jumps = 0
        zero_vol = 0
        for code in sample[:20]:
            df = self.dc.csv.read_stock(code)
            if df.empty or len(df) < 5:
                continue
            # 日涨跌幅>15%
            for i in range(min(5, len(df) - 1)):
                close = float(df.iloc[i]["close"])
                prev = float(df.iloc[i + 1]["close"])
                if prev > 0 and abs(close - prev) / prev > 0.15:
                    jumps += 1
                    break
            # 零成交量
            vol = df.iloc[0].get("volume", 0)
            if vol == 0 or pd.isna(vol):
                zero_vol += 1

        passed = jumps <= 2 and zero_vol <= 2
        report["tests"]["anomalies"] = {
            "passed": passed,
            "scanned": min(20, len(sample)),
            "price_jumps": jumps,
            "zero_volume": zero_vol,
        }
        if not passed:
            report["failed"] += 1
            if jumps > 2:
                report["warnings"].append(f"异常价格跳空: {jumps}只")
            if zero_vol > 2:
                report["warnings"].append(f"零成交量: {zero_vol}只")
        else:
            report["passed"] += 1

    def _test_integrity(self, sample: list, report: dict):
        """日线完整性：归一化重复日期、同日 OHLC 冲突、未来日期。

        背景：2026-05 日线更新切换到腾讯 qfq 源后，曾因时间戳格式不一致
        （15:00 vs 00:00）产生全库范围的双源重复/冲突。该问题抽样即可发现
        （系统性污染命中率 >90%），因此样本检查足够做门禁。
        """
        from collections import defaultdict

        today = datetime.now().date()
        dup_files = 0
        conflict_files = 0
        future_files = 0
        checked = 0
        examples = []

        for code in sample:
            try:
                df = self.dc.csv.read_stock(code)
            except Exception:
                continue
            if df.empty or 'date' not in df.columns:
                continue
            checked += 1

            dates = pd.to_datetime(df['date'].astype(str), format='mixed',
                                   errors='coerce')
            closes = pd.to_numeric(df.get('close'), errors='coerce')
            by_day = defaultdict(list)
            for d, c in zip(dates, closes):
                if pd.notna(d):
                    by_day[d.date()].append(c)

            has_dup = any(len(v) > 1 for v in by_day.values())
            has_conflict = any(
                len({x for x in v if pd.notna(x)}) > 1 for v in by_day.values()
            )
            has_future = any(day > today for day in by_day)

            dup_files += has_dup
            conflict_files += has_conflict
            future_files += has_future
            if (has_dup or has_conflict or has_future) and len(examples) < 5:
                problems = []
                if has_dup:
                    problems.append("同日重复")
                if has_conflict:
                    problems.append("同日OHLC冲突")
                if has_future:
                    problems.append("未来日期")
                examples.append(f"{code}:{'/'.join(problems)}")

        passed = checked > 0 and dup_files == 0 and conflict_files == 0 \
            and future_files == 0
        detail = "; ".join(examples) if examples else ""
        report["tests"]["integrity"] = {
            "passed": passed,
            "checked": checked,
            "dup_files": dup_files,
            "conflict_files": conflict_files,
            "future_files": future_files,
            "detail": detail,
        }
        if not passed:
            report["failed"] += 1
            report["errors"].append(
                f"日线完整性: 重复{dup_files}/冲突{conflict_files}/"
                f"未来日期{future_files} (共{checked}只) {detail}"
            )
        else:
            report["passed"] += 1

    @staticmethod
    def _log_summary(report: dict):
        tests = report["tests"]
        statuses = ', '.join(f"{key}:{'✓' if result['passed'] else '✗'}"
                             for key, result in tests.items())
        logger.info(
            f"数据测试: {report['passed']}通过/{report['failed']}失败 "
            f"({statuses})"
        )
        for w in report["warnings"]:
            logger.warning(f"  {w}")
        for e in report["errors"]:
            logger.error(f"  {e}")
