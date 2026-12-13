"""测试共享指标日报"""
import sys, json, random
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

from utils.shared_indicators import SharedIndicators, calculate_shared_indicators
from utils.csv_manager import CSVManager
from tests.validate_indicators import DF_DESC

# 1. calculate_shared_indicators 函数
df = DF_DESC.head(30).copy()
result = calculate_shared_indicators(df)
print(f'1. 共享指标函数 OK, 新增列: {[c for c in result.columns if c not in ["date","open","high","low","close","volume"]]}')

# 2. 日报计算（临时目录，避免 50 只抽样写进生产归档 data/reports/ 污染完整归档）
import tempfile, shutil
names = json.load(open('data/stock_names.json', 'r', encoding='utf-8'))
codes = sorted(names.keys())[:50]
mgr = CSVManager('data')
_tmp = tempfile.mkdtemp()
si = SharedIndicators(_tmp)
m = si.compute_daily(mgr, codes)
print(f'2. 日报: date={m["date"]} ok={m["ok"]} fail={m["fail"]}')

# 3. 复用检查（partial 归档 total=50 < 500 → 应判为不完整，就绪 False）
print(f'3. 就绪(partial应False): {si.today_ready()}')
print(f'4. 日期列表: {si.list_dates()[:3]}')

# 4. 加载
d = si.load_daily('000001')
print(f'5. 加载 000001: {"OK" if d is not None else "FAIL"}, 列数={len(d.columns) if d is not None else 0}')

# 5. 批量加载
batch = si.load_daily_batch(codes[:10], mgr)
print(f'6. 批量加载: {len(batch)}/{min(10,len(codes))}')

shutil.rmtree(_tmp, ignore_errors=True)

# 6. import 不报错
from utils.shared_indicators import calculate_shared_indicators as csi
print(f'7. 函数导入 OK')

print('\n全部通过!')


# ── 进程池崩溃回退：与纯串行路径逐条一致 ──────────────────────────
def test_compute_daily_pool_fallback_matches_serial(tmp_path, monkeypatch, caplog):
    """池抛 BrokenProcessPool 后回退串行：计数/逐条产物/文件集合与纯串行一致。"""
    import logging
    import concurrent.futures.process as _cfp
    from pathlib import Path as _Path
    from utils import shared_indicators as _si_mod

    codes = [f"600{i:03d}" for i in range(25)]  # >20 才进进程池分支
    date_str = "2026-12-04"

    def fake_worker(args):
        code, data_dir, _date = args
        path = SharedIndicators(data_dir)._stock_path(code, date_str)
        if int(code[-3:]) % 2 == 0:
            return code, "fail"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("ok", encoding="utf-8")
        return code, "ok"

    monkeypatch.setattr(_si_mod, "_compute_daily_worker", fake_worker)

    # 基线：纯串行（workers=1，不进池分支）
    serial_dir = tmp_path / "serial"
    si_serial = SharedIndicators(str(serial_dir))
    m_serial = si_serial.compute_daily(
        None, codes, date_str=date_str, workers=1)

    # 回退路径：workers=8、25 只，池在 map 阶段抛 BrokenProcessPool
    class _BrokenPool:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, *args, **kwargs):
            raise _cfp.BrokenProcessPool("simulated pool crash")

    monkeypatch.setattr(
        _si_mod, "ProcessPoolExecutor",
        lambda **kwargs: _BrokenPool(),
    )

    caplog.set_level(logging.WARNING, logger=_si_mod.logger.name)
    fallback_dir = tmp_path / "fallback"
    si_fallback = SharedIndicators(str(fallback_dir))
    m_fallback = si_fallback.compute_daily(
        None, codes, date_str=date_str, workers=8)

    # 计数逐条一致
    assert m_fallback["total"] == m_serial["total"] == len(codes)
    assert m_fallback["ok"] == m_serial["ok"]
    assert m_fallback["fail"] == m_serial["fail"]

    def _stock_files(root):
        d = _Path(root) / "reports" / date_str / "shared_indicators"
        return {p.stem for p in d.glob("*.csv")}

    # 产物文件集合一致（ok 写文件，fail 不写）
    assert _stock_files(fallback_dir) == _stock_files(serial_dir)

    # 回退 warning 落日志
    assert any("回退串行" in rec.message for rec in caplog.records)
