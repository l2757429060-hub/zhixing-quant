"""验证 SharedIndicators 输出正确性"""
import sys
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from utils.shared_indicators import SharedIndicators
from tests.validate_indicators import DF_DESC

df = DF_DESC.head(50).copy()
result = SharedIndicators._compute(df)

ok = 0
fail = 0
for col in ['short_term_trend','bull_bear_line','K','D','J','dif','dif_raw','dea','macd','brick_value','brick_color','brick_xg','vol_ratio']:
    if col in result.columns and not result[col].isna().all():
        ok += 1
        print(f'  [OK] {col}')
    else:
        fail += 1
        print(f'  [FAIL] {col}')

# J=3K-2D
if np.allclose(result['J'].values, 3*result['K'].values-2*result['D'].values, rtol=1e-6):
    ok += 1; print('  [OK] J=3K-2D')
else:
    fail += 1; print('  [FAIL] J=3K-2D')

# MACD=(DIF-DEA)*2
if np.allclose(result['macd'].values, (result['dif']-result['dea'])*2, rtol=1e-6):
    ok += 1; print('  [OK] MACD=(DIF-DEA)*2')
else:
    fail += 1; print('  [FAIL] MACD=(DIF-DEA)*2')

# brick>=0, K/D in range
if (result['brick_value']>=0).all():
    ok += 1; print('  [OK] brick_value>=0')
else:
    fail += 1; print('  [FAIL] brick_value>=0')

if (result['K']>=0).all() and (result['K']<=100).all():
    ok += 1; print('  [OK] K in [0,100]')
else:
    fail += 1; print('  [FAIL] K in [0,100]')

print(f'\n{ok} OK, {fail} FAIL')
if fail:
    raise SystemExit(1)
