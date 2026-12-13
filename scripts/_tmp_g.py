import subprocess,re
out=subprocess.run(['git','log','--all','--since=2026-12-06T20:00','--format=%h|%at|%s'],capture_output=True,text=True,encoding='utf-8').stdout
import datetime as dt
ids=['q-086','q-171','q-220','q-228','q-239','q-287','q-320','q-404','q-437','q-466','q-470','q-536']
for i in ids:
    hits=[l for l in out.splitlines() if re.search(r'%s(\D|$)'%re.escape(i),l.split('|',2)[2])]
    print(i,len(hits))
    for h in hits[:6]:
        sha,at,sub=h.split('|',2)
        print('   ',sha,dt.datetime.fromtimestamp(int(at)).strftime('%m-%d %H:%M:%S'),sub[:70])
