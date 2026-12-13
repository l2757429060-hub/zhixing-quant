import re
for p in ['scripts/claim_steal_audit.py','scripts/dispatch_audit.py','scripts/dead_tick_lock_audit.py','scripts/journal_torn_audit.py']:
    print('='*20,p)
    txt=open(p,encoding='utf-8',errors='replace').read()
    print(txt[:900])
    print('... lines:',txt.count(chr(10)))
