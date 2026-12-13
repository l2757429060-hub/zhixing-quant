import json
d=json.load(open('ops/queue.json',encoding='utf-8'))
its=d['items']
print(type(its),len(its))
t=its[-1]
print(json.dumps(t,ensure_ascii=False,indent=1)[:2500])
print('--- keys union ---')
print(sorted({k for x in its for k in x}))
