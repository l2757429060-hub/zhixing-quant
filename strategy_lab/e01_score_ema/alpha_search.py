"""
Alpha公式搜索 v2 — 基于 Alpha2 (Xu et al. 2024)

三项修复:
  1. 评估: Sharpe → IC(信息系数) + 3段划分(train/val/test)
  2. 维度: currency/pct/shares/dim → 生成阶段剪枝不兼容组合
  3. 数据: 利用全量历史, train=10年, val=2年, test=剩余
"""
import sys, json, random, time, math, itertools, warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.csv_manager import CSVManager
from utils.execution_policy import invalid_session_dates


# ═══════════════════════════════════════════
# 维度系统 — Alpha2 Section 4.3.1
# ═══════════════════════════════════════════

class Dim(Enum):
    CURRENCY = "currency"     # 价格维度 (open/close/high/low)
    PCT = "pct"               # 百分比 (收益率/J值/排名)
    SHARES = "shares"         # 成交量维度
    AMOUNT = "amount"         # 成交额维度
    SCALAR = "scalar"         # 常量 (1, -1)
    DIMENSIONLESS = "dim"     # 无量纲 (比率/相关性)
    UNKNOWN = "unknown"

    def compatible(self, other: "Dim") -> bool:
        """两个维度是否可以做双目运算"""
        if self == other: return True
        if self == Dim.SCALAR or other == Dim.SCALAR: return True
        if self == Dim.DIMENSIONLESS or other == Dim.DIMENSIONLESS: return True
        if self == Dim.UNKNOWN or other == Dim.UNKNOWN: return True
        return False

    def result_dim(self, other: "Dim", op: str) -> "Dim":
        """双目运算后的结果维度"""
        if op in ("add", "sub", "max", "min"):
            if self == Dim.SCALAR: return other
            if other == Dim.SCALAR: return self
            if self == other: return self
            return Dim.UNKNOWN
        if op in ("mul",):
            if self == Dim.SCALAR: return other
            if other == Dim.SCALAR: return self
            if self == other == Dim.CURRENCY: return Dim.AMOUNT  # price*price→amount
            return Dim.DIMENSIONLESS
        if op in ("div",):
            if self == other: return Dim.DIMENSIONLESS
            return Dim.DIMENSIONLESS
        if op.startswith("ts_corr"):
            return Dim.DIMENSIONLESS
        return Dim.DIMENSIONLESS


# 操作数维度映射
OPERAND_DIMS = {
    "open": Dim.CURRENCY, "close": Dim.CURRENCY,
    "high": Dim.CURRENCY, "low": Dim.CURRENCY,
    "volume": Dim.SHARES, "amount": Dim.AMOUNT,
    "1": Dim.SCALAR, "-1": Dim.SCALAR,
}
def _get_col(df, col):
    if col in ("1", "-1"):
        return np.full(len(df), float(col))
    return df[col].to_numpy(dtype=float) if col in df.columns else np.full(len(df), np.nan)
OPERANDS = {k: (lambda df, c=k: _get_col(df, c)) for k in OPERAND_DIMS}

# 单目维度变换
UNARY_DIMS = {
    "neg": Dim.UNKNOWN, "abs": Dim.UNKNOWN, "log": Dim.UNKNOWN,
    "sign": Dim.DIMENSIONLESS,
    "rank": Dim.PCT,  # 排名→百分比
    "delta": Dim.UNKNOWN, "delta5": Dim.UNKNOWN, "delta20": Dim.UNKNOWN,
    "sma5": Dim.UNKNOWN, "sma10": Dim.UNKNOWN, "sma20": Dim.UNKNOWN,
    "std5": Dim.UNKNOWN, "std20": Dim.UNKNOWN,
}


# ═══════════════════════════════════════════
# 表达式树 + 维度
# ═══════════════════════════════════════════

class AlphaNode:
    def __init__(self, op: str, arity: int, children=None, dim: Dim = Dim.UNKNOWN):
        self.op = op; self.arity = arity; self.children = children or []
        self.dim = dim

    def eval(self, df):
        if self.op in OPERANDS: return OPERANDS[self.op](df)
        for name, fn in UNARY_OPS:
            if name == self.op: return fn(self.children[0].eval(df))
        for name, fn in BINARY_OPS:
            if name == self.op:
                return fn(self.children[0].eval(df), self.children[1].eval(df))
        return np.zeros(len(df))

    def formula(self):
        if self.op in OPERANDS: return self.op
        if self.arity == 1: return f"{self.op}({self.children[0].formula()})"
        return f"{self.op}({self.children[0].formula()},{self.children[1].formula()})"

    def clone(self): return AlphaNode(self.op, self.arity, [c.clone() for c in self.children], self.dim)

    def _set_dim(self):
        """自底向上计算维度"""
        if self.op in OPERAND_DIMS:
            self.dim = OPERAND_DIMS[self.op]
        elif self.arity == 1:
            child_dim = self.children[0]._set_dim()
            self.dim = UNARY_DIMS.get(self.op, child_dim)
        else:
            ld = self.children[0]._set_dim()
            rd = self.children[1]._set_dim()
            self.dim = ld.result_dim(rd, self.op)
        return self.dim


# ═══════════════════════════════════════════
# 操作符定义
# ═══════════════════════════════════════════

def _safe_rank(x):
    """过去20根窗口内的末值排名；添加未来数据不会改写历史。"""
    return (pd.Series(x, dtype=float).rolling(20, min_periods=2)
            .rank(pct=True).to_numpy() * 2 - 1)

def _d(x,n): r=np.full_like(x,np.nan); r[n:]=x[n:]-x[:-n]; return np.nan_to_num(r,0)
def _ma(x,n): return pd.Series(x).rolling(n,min_periods=1).mean().fillna(0).values
def _std(x,n): return pd.Series(x).rolling(n,min_periods=2).std().fillna(0).values
def _corr(a,b,n):
    sa,sb=pd.Series(a),pd.Series(b)
    return sa.rolling(n,min_periods=2).corr(sb).fillna(0).values

UNARY_OPS = [
    ("neg", lambda x:-x), ("abs", lambda x:np.abs(x)),
    ("log", lambda x:np.log(np.maximum(np.abs(x),1e-8))),
    ("rank", _safe_rank), ("delta", lambda x:_d(x,1)),
    ("delta5", lambda x:_d(x,5)), ("delta20", lambda x:_d(x,20)),
    ("sma5", lambda x:_ma(x,5)), ("sma10", lambda x:_ma(x,10)),
    ("sma20", lambda x:_ma(x,20)),
    ("std5", lambda x:_std(x,5)), ("std20", lambda x:_std(x,20)),
]
BINARY_OPS = [
    ("add", lambda a,b:a+b), ("sub", lambda a,b:a-b),
    ("mul", lambda a,b:a*b), ("div", lambda a,b:a/(np.maximum(np.abs(b),1e-8))),
    ("max", lambda a,b:np.maximum(a,b)), ("min", lambda a,b:np.minimum(a,b)),
    ("ts_corr20", lambda a,b:_corr(a,b,20)),
]


# ═══════════════════════════════════════════
# 维度感知的随机生成
# ═══════════════════════════════════════════

def random_alpha_dim(max_depth=3, target_dim=None, depth=0):
    """维度感知随机生成 — 只生成维度兼容的子树"""
    # 叶节点: 随机操作数
    ops_ok = [k for k,v in OPERAND_DIMS.items()
              if target_dim is None or v.compatible(target_dim)]
    if max_depth<=1 or (random.random()<0.35 and ops_ok):
        op = random.choice(ops_ok)
        return AlphaNode(op, 0, dim=OPERAND_DIMS[op])

    if random.random()<0.55 and depth<max_depth:
        # 双目操作符
        bin_ok = BINARY_OPS  # 双目总是可用, 维度在result_dim处理
        op_name, _ = random.choice(bin_ok)
        left = random_alpha_dim(max_depth-1, depth=depth+1)
        right = random_alpha_dim(max_depth-1, depth=depth+1)
        node = AlphaNode(op_name, 2, [left, right])
        ld, rd = left.dim, right.dim
        # 维度兼容检查
        if ld.compatible(rd) or op_name in ("mul","div","ts_corr20"):
            node._set_dim()
            return node
        return random_alpha_dim(max_depth, target_dim, depth)  # 重试
    else:
        # 单目
        op_name, _ = random.choice(UNARY_OPS)
        child = random_alpha_dim(max_depth-1, depth=depth+1)
        return AlphaNode(op_name, 1, [child], dim=UNARY_DIMS.get(op_name, child.dim))


def mutate_dim(node, prob=0.3):
    if random.random()<prob: return random_alpha_dim(3)
    if node.arity==0: return node if random.random()>prob else random_alpha_dim(3)
    return AlphaNode(node.op, node.arity, [mutate_dim(c,prob) for c in node.children], node.dim)


def crossover_dim(a,b):
    child = a.clone()
    na, nb = _nodes(child), _nodes(b)
    if not na or not nb: return a.clone()
    sub = random.choice(nb).clone()
    target = random.choice(na)
    return _swap(child, target, sub)


def _nodes(n): r=[n]; [r.extend(_nodes(c)) for c in n.children]; return r
def _swap(root, target, repl):
    if root is target: return repl
    for i,c in enumerate(root.children):
        if c is target: root.children[i]=repl; return root
        _swap(c, target, repl)
    return root


# ═══════════════════════════════════════════
# IC评估 — 三段划分
# ═══════════════════════════════════════════

def evaluate_ic(alpha: AlphaNode, codes: list, start: str, end: str,
                forward_days=20, n_stocks=100, data_dir="data",
                min_cross_section=5) -> dict:
    """逐日横截面 Rank IC；标签尾端不可观测就剔除，禁止补零。

    使用截至end的历史计算因子（允许start前预热），但收益标签的结束日期
    必须在本段内。n是有效截面日期数，不是股票数；IR未年化。
    """
    if forward_days < 1 or min_cross_section < 3:
        raise ValueError("forward_days>=1 且 min_cross_section>=3")
    mgr = CSVManager(data_dir)
    sample = random.Random(42).sample(sorted(set(codes)), min(n_stocks, len(set(codes))))
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    if start_ts > end_ts:
        raise ValueError("IC区间起点晚于终点")
    panels, errors, missing_labels = [], 0, 0
    for code in sample:
        df = mgr.read_stock(code)
        if df is None or df.empty:
            errors += 1
            continue
        try:
            df = df.copy()
            df['date'] = pd.to_datetime(df['date']).dt.normalize()
            df = df[df['date'] <= end_ts].sort_values('date')
            if df['date'].duplicated().any() or invalid_session_dates(df['date']):
                errors += 1
                continue
            # 预计算面板因子需要知道当前股票代码；eval 不依赖该属性，普通表达式无影响
            df.attrs['code'] = code
            vals = np.asarray(alpha.eval(df), dtype=float)
            close = pd.to_numeric(df['close'], errors='coerce').where(lambda x: x > 0)
            fwd = close.shift(-forward_days) / close - 1
            in_window = df['date'] >= start_ts
            missing_labels += int((in_window & ~np.isfinite(fwd)).sum())
            panel = pd.DataFrame({'date': df['date'], 'value': vals, 'return': fwd})
            valid = in_window & np.isfinite(vals) & np.isfinite(fwd)
            panels.append(panel[valid])
        except (KeyError, TypeError, ValueError, FloatingPointError):
            errors += 1
    daily_ics = []
    observations = 0
    if panels:
        for _, day in pd.concat(panels, ignore_index=True).groupby('date'):
            if len(day) < min_cross_section or day['value'].nunique() < 2 or day['return'].nunique() < 2:
                continue
            ic = day['value'].rank().corr(day['return'].rank())
            if np.isfinite(ic):
                daily_ics.append(float(ic))
                observations += len(day)
    mean = float(np.mean(daily_ics)) if daily_ics else 0.0
    std = float(np.std(daily_ics, ddof=1)) if len(daily_ics) > 1 else 0.0
    return {
        'mean_ic': round(mean, 5), 'std_ic': round(std, 5),
        'ir': round(mean / std, 3) if std > 1e-12 else 0.0,
        'pos_pct': round(float(np.mean(np.asarray(daily_ics) > 0)), 3) if daily_ics else 0.0,
        'n': len(daily_ics), 'observations': observations,
        'missing_labels': missing_labels, 'data_errors': errors,
        'status': 'ok' if len(daily_ics) >= 10 else 'insufficient_data',
        'ic_definition': 'daily-cross-sectional-spearman',
    }


# ═══════════════════════════════════════════
# 遗传搜索 — 多样性 + 三段IC
# ═══════════════════════════════════════════

def genetic_search(codes, train, val, test,
                   pop=40, gen=8, elite=5, mut_prob=0.25, verbose=True,
                   data_dir='data', seed=42):
    """训练生成、验证排序冻结、测试只报告，不参与选优/方向选择。"""
    if not (pd.Timestamp(train[0]) <= pd.Timestamp(train[1]) < pd.Timestamp(val[0])
            <= pd.Timestamp(val[1]) < pd.Timestamp(test[0]) <= pd.Timestamp(test[1])):
        raise ValueError('train/val/test 必须按时间顺序严格不重叠')
    if pop < 2 or gen < 1 or not 1 <= elite <= pop:
        raise ValueError('pop>=2, gen>=1, 1<=elite<=pop')
    random.seed(seed)
    if verbose:
        print(f"Alpha Search v2: pop={pop} gen={gen} stocks={len(codes)}")
        print(f"  train={train[0][:4]}~{train[1][:4]} val={val[0][:4]}~{val[1][:4]} test={test[0][:4]}~{test[1][:4]}")

    pop_list = [random_alpha_dim(3) for _ in range(pop)]
    best_all = None; best_ic = -999

    for g in range(gen):
        scored = []
        for alpha in pop_list:
            r = evaluate_ic(alpha, codes, *train, n_stocks=60, data_dir=data_dir)
            scored.append((abs(r['mean_ic']) if r.get('status', 'ok') == 'ok' else -1, alpha, r))

        scored.sort(key=lambda x: x[0], reverse=True)

        # 多样性惩罚: 重复公式降权
        seen = set(); final = []
        for s, a, r in scored:
            f = a.formula()
            if f in seen: s *= 0.5  # 重复减半
            else: seen.add(f)
            final.append((s, a, r))
        final.sort(key=lambda x: x[0], reverse=True)

        if verbose and g%2==0:
            top = final[0]
            print(f"  Gen{g}: IC={top[2]['mean_ic']:.4f} IR={top[2]['ir']:.2f} "
                  f"unique={len(seen)} {top[1].formula()[:70]}")

        if final[0][0] > best_ic:
            best_ic = final[0][0]; best_all = final[0][1]

        elites = [f[1] for f in final[:elite]]
        new_pop = elites[:]
        while len(new_pop) < pop:
            if random.random()<0.5:
                new_pop.append(mutate_dim(random.choice(elites), mut_prob))
            else:
                a,b = random.choices(elites, k=2)
                new_pop.append(crossover_dim(a,b))
        pop_list = new_pop

    # 先完成所有训练/验证评估，冻结候选顺序后才读取测试集。
    results = []
    seen = set()
    for alpha in pop_list:
        formula = alpha.formula()
        if formula in seen:
            continue
        seen.add(formula)
        tr = evaluate_ic(alpha, codes, *train, n_stocks=120, data_dir=data_dir)
        va = evaluate_ic(alpha, codes, *val, n_stocks=120, data_dir=data_dir)
        direction = 1 if tr['mean_ic'] >= 0 else -1
        eligible = tr.get('status', 'ok') == 'ok' and va.get('status', 'ok') == 'ok'
        results.append({
            'formula': formula, 'train_ic': tr['mean_ic'], 'val_ic': va['mean_ic'],
            'train_ir': tr['ir'], 'val_ir': va['ir'], 'direction': direction,
            'selection_score': direction * va['mean_ic'] if eligible else None,
            'eligible': eligible, 'alpha': alpha,
        })
    results.sort(key=lambda r: (
        not r['eligible'], -(r['selection_score'] or 0), r['formula']))
    for rank, result in enumerate(results, 1):
        result['selection_rank'] = rank
        te = evaluate_ic(result['alpha'], codes, *test, n_stocks=120, data_dir=data_dir)
        result.update(test_ic=te['mean_ic'], test_ir=te['ir'],
                      test_status=te.get('status', 'ok'),
                      selection_basis='validation_ic_with_training_direction')
    if verbose:
        print("\\nTop 5 (frozen by validation IC; test is report-only):")
        for result in results[:5]:
            print(f"  #{result['selection_rank']} train={result['train_ic']:.3f} "
                  f"val={result['val_ic']:.3f} test={result['test_ic']:.3f} {result['formula']}")
    return results


# ═══════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--pop", type=int, default=30); p.add_argument("--gen", type=int, default=6)
    p.add_argument("--stocks", type=int, default=120); p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick: args.pop, args.gen = 20, 3

    names = json.loads(Path("data/stock_names.json").read_text(encoding="utf-8"))
    codes = sorted(names.keys())
    rng = random.Random(42); bp = defaultdict(list)
    for c in codes: bp[c[:2]].append(c)
    samples = []
    for p in ["00","30","60","68"]:
        samples.extend(rng.sample(bp[p], min(args.stocks//4, len(bp[p]))))

    # 三段划分: 利用全量数据, 仿Alpha2: 10年train, 2年val, 剩余test
    results = genetic_search(samples,
        train=("2015-01-01", "2023-12-31"),   # ~9年训练
        val=("2024-01-01", "2024-12-31"),      # 1年验证
        test=("2025-01-01", "2025-05-14"),      # 5月测试
        pop=args.pop, gen=args.gen, verbose=True)

    out = Path("data/reports/alpha_search"); out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save = [{k:str(v) if k=="alpha" else v for k,v in r.items()} for r in results]
    (out/f"alphas_{ts}.json").write_text(json.dumps(save,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"\n保存: data/reports/alpha_search/alphas_{ts}.json")
