import sys; sys.path.insert(0,'.')
from scripts.dual_write_audit import load_jsonl, audit, run_windows, lane_of, norm_task, _ts
from pathlib import Path
rows,_=load_jsonl(Path('data/logs/journal.jsonl'))
ho,_=load_jsonl(Path('data/logs/handoff.jsonl'))
res=audit(rows,handoff_rows=ho)
for p in res['pairs']:
    if p['task']=='q-171': print(p)
print('--- done rows q-171 ---')
for r in rows:
    if norm_task(r.get('task') or r.get('target'))=='q-171' and r.get('action') in ('done','progress'):
        print(r['ts'],r['action'],repr(r.get('actor')),lane_of(r),repr(r.get('task')),repr(r.get('target')))
print('--- run windows q-164/q-162 ---')
rw=run_windows(ho)
print(rw.get('q-164'),rw.get('q-162'))
