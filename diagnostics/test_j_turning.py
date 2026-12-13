"""验证 J 值拐头向上计算逻辑是否正确"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
import pandas as pd
import numpy as np

# 构造20天降序测试数据（最新在前）
dates = pd.date_range(end='2026-05-14', periods=20, freq='B')[::-1]
# J值序列：前段持续下跌 → 底部反弹 → 再次回落
j_vals = [35, 28, 22, 18, 15, 12, 8, 5, 3, 7, 12, 18, 22, 25, 20, 15, 10, 8, 6, 5]
df = pd.DataFrame({
    'date': dates,
    'close': np.linspace(10, 12, 20),
    'J': j_vals,
    'K': np.linspace(20, 45, 20),
    'D': np.linspace(25, 42, 20),
})
print('J值序列(最新→最旧):', df['J'].tolist())
print()

# === 新算法（降序直接算，shift(-1)=更旧/昨天）===
# J上升 = 今天J > 昨天J
j_up = (df['J'] > df['J'].shift(-1)).fillna(False)
j_turning_new = (
    j_up | j_up.shift(-1).fillna(False) | j_up.shift(-2).fillna(False)
)
print('j_up(今天>昨天):', j_up.astype(int).tolist())
print('3日窗口拐头(新):', j_turning_new.astype(int).tolist())

# === 旧算法（反转→升序→反回）===
j_asc = df['J'].iloc[::-1].reset_index(drop=True)
j_up_asc = j_asc > j_asc.shift(1)
j_up_desc = j_up_asc.iloc[::-1].set_axis(df.index)
j_turning_old = (
    j_up_desc | j_up_desc.shift(1).fillna(False) | j_up_desc.shift(2).fillna(False)
)
print('3日窗口拐头(旧):', j_turning_old.astype(int).tolist())
print()

# === 关键分析 ===
print('=' * 60)
print('逐行对比 (行0=最新日 2026-05-14)')
print('=' * 60)
print(f'{"行":>3} {"J":>5} {"j_up":>5} {"新3日":>6} {"旧3日":>6} {"一致":>4}')
for i in range(20):
    match = '✓' if j_turning_new.iloc[i] == j_turning_old.iloc[i] else '✗'
    print(f'{i:>3} {df["J"].iloc[i]:>5.0f} {j_up.iloc[i]:>5} {j_turning_new.iloc[i]:>6} {j_turning_old.iloc[i]:>6} {match:>4}')

print()
# 关键场景验证
print('=== 关键场景验证 ===')

# 场景1：最新日的j_turning_up应该检查最近3天
# J序列最新3天: 35→28→22，连续下降，j_up全True
# 所以最新日j_turning_new应该是True（3天内确实有j_up）
# 旧算法对于行0: j_up_desc[0] | shift(1)[0]=NaN | shift(2)[0]=NaN = j_up_desc[0]
# j_up_desc[0] = j_up_asc[-1] = 最后一行升序的j_up
# 升序最后一行是J[0→1]: 35>28 = True → j_up_asc[-1]=True
# 所以旧算法行0也是True
print(f'最新日(行0) J={df["J"].iloc[0]} 昨天J={df["J"].iloc[1]}:')
print(f'  j_up_raw = {j_up.iloc[0]} (今天J > 昨天J)')
print(f'  新算法 j_turning = {j_turning_new.iloc[0]}')
print(f'  旧算法 j_turning = {j_turning_old.iloc[0]}')
print(f'  一致: {j_turning_new.iloc[0] == j_turning_old.iloc[0]}')

# 场景2：反弹点 J=3→7
# J[8]=3, J[9]=7
# j_up[8] = 3>7 = False（反弹当天，J仍低于昨天）
# j_up[9] = 7>12 = False（反弹第2天）
# j_up[10] = 12>18 = False（反弹第3天）
# 所以行8的j_turning应该检查行8,7,6的j_up: F|T|T = T（3天前J=5>8? no...）
# j_up[7]=5>3=T, j_up[6]=8>5=T
# 行8: j_up[8]=F, j_up.shift(-1)[8]=j_up[7]=T, j_up.shift(-2)[8]=j_up[6]=T → F|T|T=T
# 这意味着行8有j_turning=True，正确！虽然反弹当天J还没上升，但前两天有上升趋势
print(f'\n反弹点(行8) J={df["J"].iloc[8]} 前值={df["J"].iloc[9]} (J仍低于前值):')
print(f'  j_up[{8}] = {j_up.iloc[8]} (J[8] > J[9] = {df["J"].iloc[8]} > {df["J"].iloc[9]})')
print(f'  j_up[{7}] = {j_up.iloc[7]} (J[7] > J[8] = {df["J"].iloc[7]} > {df["J"].iloc[8]})')
print(f'  j_up[{6}] = {j_up.iloc[6]} (J[6] > J[7] = {df["J"].iloc[6]} > {df["J"].iloc[7]})')
print(f'  新算法 j_turning = {j_turning_new.iloc[8]}')
print(f'  旧算法 j_turning = {j_turning_old.iloc[8]}')

# 场景3：底部区域 J=5 之后全无反弹
# J序列末尾: ...,6,5
# j_up[17]=8>6=T, j_up[18]=6>5=T, j_up[19]=5>?=F(末行)
print(f'\n末行(行19) J={df["J"].iloc[19]}:')
print(f'  新算法 j_turning = {j_turning_new.iloc[19]}')
print(f'  旧算法 j_turning = {j_turning_old.iloc[19]}')

# 统计差异
diff = (j_turning_new != j_turning_old).sum()
print(f'\n差异行数: {diff} / 20')
if diff > 0:
    print('差异行:')
    for i in range(20):
        if j_turning_new.iloc[i] != j_turning_old.iloc[i]:
            print(f'  行{i}: 新={j_turning_new.iloc[i]}, 旧={j_turning_old.iloc[i]}, J={df["J"].iloc[i]}')
