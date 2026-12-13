import json
from collections import defaultdict
R=[]
for l in open('data/logs/journal.jsonl',encoding='utf-8',errors='replace'):
    s=l.strip()
    if not s.startswith('{'): continue
    try: R.append(json.loads(s))
    except Exception: pass
for tid in ['q-466','q-470','q-536','q-239']:
    print('='*8,tid)
    for r in R:
        if (r.get('task')==tid or r.get('target')==tid) and r.get('action') in ('claim','done','failed','progress','decision','note','defer','release','reclaim','drop'):
            print(r['ts'][:19],r['action'],r['actor'],'|',str(r.get('detail'))[:180].replace('\n',' '))
