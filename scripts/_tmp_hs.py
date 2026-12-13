import json
rows=[]
for l in open('data/logs/handoff.jsonl',encoding='utf-8',errors='replace'):
    s=l.strip()
    if not s.startswith('{'): continue
    try: rows.append(json.loads(s))
    except Exception: pass
starts=[r for r in rows if r.get('event')=='start']
print('starts',len(starts),'with hint',sum(1 for r in starts if r.get('hint')))
for r in starts[-8:]: print(r['ts_start'],'pid',r['pid'],'hint',r.get('hint'))
# find runs covering 01:53 and 12:20
import datetime as dt
for target in ['2026-12-07T01:53','2026-12-07T12:20','2026-12-07T14:35']:
    print('--- around',target)
    for r in rows:
        if r.get('event')=='start' and abs((dt.datetime.fromisoformat(r['ts_start'])-dt.datetime.fromisoformat(target)).total_seconds())<600:
            print(' start',r['ts_start'],r['pid'],r.get('hint'))
        if r.get('event')=='finish' and abs((dt.datetime.fromisoformat(r['ts_start'])-dt.datetime.fromisoformat(target)).total_seconds())<600:
            print(' finish',r['ts_start'],'->',r['ts_end'],'pid',r['pid'],'rc',r.get('rc'),'commits',len(r.get('commits') or []))
