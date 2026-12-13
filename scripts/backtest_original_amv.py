"""Fixed-rule B1 baseline versus original-AMV overlay; research, not promotion."""
import json
from pathlib import Path
import random
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backtest.amv_engine import OriginalAmvEngine
from strategy.bowl_rebound import BowlReboundStrategy
from utils.csv_manager import CSVManager
from utils.amv_timing import OriginalAmvTiming, current_timing


def main():
    live = current_timing()
    if live['status'] != 'validated':
        raise ValueError(live)
    timing = OriginalAmvTiming.from_export(live['export_directory'])
    rng = random.Random(42)
    codes = []
    for prefix in ('00','30','60','68'):
        pool=sorted(p.stem for p in (ROOT/'data'/prefix).glob('*.csv'))
        codes.extend(rng.sample(pool,min(25,len(pool))))
    strategy = BowlReboundStrategy()
    engine = OriginalAmvEngine()
    # Historical audit must recompute indicators, not reuse current archives.
    with patch('utils.shared_indicators.SharedIndicators.list_dates', return_value=[]):
        engine.load_data(CSVManager(str(ROOT/'data')),codes,'2023-01-01','2026-09-04',
                         [strategy],evaluation_start='2024-01-03')
    engine.precompute_indicators([strategy])
    results={}
    for name, overlay in [('baseline',None),('original_amv',timing)]:
        engine.reset_run_state()
        engine.amv_timing=overlay
        engine.run([strategy])
        results[name]={'summary':engine.summary(), 'nav':engine.daily_nav,
                       'exits': [{'date':str(t.exit_date),'reason':t.exit_reason} for t in engine.closed_trades]}
        print(name, json.dumps(results[name]['summary'],default=str),flush=True)
    report={'rule':'daily close/previous close >=1.04 opens, <0.977 closes; next open execution',
            'start':'2024-01-03','end':'2026-09-04','seed':42,'requested_codes':codes,
            'loaded_codes':sorted(engine.data),'data_rejections':engine._data_rejections,
            'source':live['export_directory'],'results':results,
            'risk_breakers':'unchanged, enabled in both arms',
            'indicator_source':'CSV, recomputed; archive reuse disabled',
            'limitations':['Current-universe 100-stock sample, not PIT or full-market proof.',
                           'Previously examined history, not untouched holdout.',
                           'No guarantee of improved returns; fixed rules not optimized.'],
            'promotion_allowed':False}
    out=Path(tempfile.mkdtemp(prefix='original_amv_backtest_',dir=ROOT/'reports'))
    (out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print('REPORT',out/'result.json')


if __name__=='__main__':
    main()
