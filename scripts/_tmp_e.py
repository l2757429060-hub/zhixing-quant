import json
from collections import defaultdict
rows=[]
for l in open('data/logs/journal.jsonl',encoding='utf-8',errors='replace'):
    s=l.strip()
    if not s.startswith('{'): continue
    try: rows.append(json.loads(s))
    except Exception: pass
ids=['q-086','q-171','q-220','q-228','q-239','q-287','q-320','q-404','q-437','q-466','q-470','q-536']
for tid in ids:
    print('====',tid)
    for r in rows:
        if r.get('task')==tid or r.get('target')==tid:
            if r.get('action') in ('claim','done','failed','progress','decision','note','release','reap','hold','defer','claim_refused','task_done'):
                print('  ',r['ts'],r['action'],r['actor'],'|',str(r.get('detail'))[:90].replace('\n',' '))
