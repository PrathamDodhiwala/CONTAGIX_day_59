import json,sys,math
from urllib.request import urlopen,Request
from urllib.error import HTTPError
root=f"http://127.0.0.1:{int(sys.argv[1]) if len(sys.argv)>1 else 8059}"
def call(path,q=None):
 return json.load(urlopen(Request(root+path,data=None if q is None else json.dumps(q).encode(),headers={'Content-Type':'application/json'})))
def reject(q):
 try:call('/api/calculate',q)
 except HTTPError as e:assert e.code==400
 else:raise AssertionError('Invalid input accepted')
d=call('/api/initial');assert len(d['institutions'])==80 and len(d['edges'])==720 and len(d['scenarios'])==44
assert sum(x['values'] for x in d['replay'])==77548 and sum(x['failed'] for x in d['replay'])==0
r=call('/api/calculate',{'scenario_id':'S42'});assert len(r['entities'])==80 and len(r['assets'])==8 and r['summary']['defaults']==80
b=call('/api/calculate',{'scenario_id':'S42','capital_budget':50,'liquidity_budget':50});assert abs(sum(x['capital_injection'] for x in b['entities'])-50)<1e-6 and abs(sum(x['liquidity_support'] for x in b['entities'])-50)<1e-6
reject({'scenario_id':'invalid'});reject({'scenario_id':'S00','overrides':{'loss_shift':-1}});reject({'capital_budget':200,'liquidity_budget':100})
g=call('/api/optimise',{'scenario_id':'S42'});assert len(g['rows'])==52
a=call('/api/simulate',{'paths':1000,'seed':42});b=call('/api/simulate',{'paths':1000,'seed':42});assert a==b and abs(sum(x['probability'] for x in a['distribution'])-1)<1e-8
assert 'CONTAGIX' in urlopen(root).read().decode()
print('PASS: HTTP, initial datasets, severe scenario, intervention, input validation, 52 grid candidates, seeded Monte Carlo and HTML.')
