import json,re,datetime as dt
from collections import defaultdict
ROOT='.'
def rows():
    out=[]
    for l in open('data/logs/journal.jsonl',encoding='utf-8',errors='replace'):
        s=l.strip()
        if not s.startswith('{'): continue
        try: out.append(json.loads(s))
        except Exception: pass
    return out
R=rows()
def norm(raw):
    s=str(raw or '').strip()
    m=re.search(r'q[-_]?\s*(\d+)',s)
    if not m: return ''
    return 'q-%03d'%int(m.group(1))
def lane(rec):
    a=str(rec.get('actor') or '')
    n=norm(a)
    if n and ('tick' in a or a.strip().lower().startswith('q')): return n
    if a.startswith('tick') or a.startswith('q-'):
        return n
    return ''
claims=[r for r in R if r.get('action')=='claim' and norm(r.get('target'))]
for r in claims: r['_lane']=lane(r); r['_t']=dt.datetime.fromisoformat(r['ts'])
g=defaultdict(list)
for r in claims: g[norm(r['target'])].append(r)
for k,v in sorted(g.items()):
    if len({x['_lane'] for x in v})>1:
        print('==',k,[(x['ts'][11:19],x['_lane']) for x in sorted(v,key=lambda y:y['_t'])])
