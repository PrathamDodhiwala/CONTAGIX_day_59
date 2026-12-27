"""Application adapter for collaborator's original financial network solver."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,math,json
from pathlib import Path
from itertools import product
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'finance/code'))
import model as M
DATA=ROOT/'finance/data'
def read(k):return pd.read_csv(DATA/(k+'.csv'))
BOOK=read('institution_master');EDGES=read('exposure_edges');SC=read('scenario_catalog');DR=read('scenario_entity_drivers');MK=read('scenario_market_drivers');AS=read('asset_master')
TABLES={k:read(k) for k in ['network_metrics','system_metrics','sector_summary','sector_matrix','community_matrix','common_holdings','stress_summary','stress_sector_detail','mc_summary','mc_entity','mc_quantiles','cascade_distribution','conditional_defaults','mc_correlation','intervention_grid','intervention_best','diversification_grid','bankruptcy_extension']}
def clean(v):
 if isinstance(v,pd.DataFrame):return clean(v.to_dict('records'))
 if isinstance(v,np.ndarray):return clean(v.tolist())
 if isinstance(v,np.generic):return clean(v.item())
 if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [clean(x) for x in v]
 if isinstance(v,float) and not math.isfinite(v):return None
 return v
def bounded(x,k,lo,hi,integer=False):
 if isinstance(x,bool):raise ValueError(k+' must be numeric')
 x=float(x)
 if not np.isfinite(x) or not lo<=x<=hi or (integer and x!=int(x)):raise ValueError(f'{k} must be between {lo} and {hi}'+(' (integer)' if integer else ''))
 return int(x) if integer else x
def params(q):
 sid=q.get('scenario_id','S00');meta=SC[SC.scenario_id==sid]
 if meta.empty:raise ValueError('Unknown scenario')
 d=DR[DR.scenario_id==sid].set_index('entity_id').loc[M.ids];m=MK[MK.scenario_id==sid].set_index('asset_id').loc[AS.asset_id];l=d.external_asset_loss.to_numpy().copy();w=d.withdrawal.to_numpy().copy();h=m.market_haircut.to_numpy().copy()
 # Additive shock shifts: reject out of domain instead of clipping silently.
 for k,v in q.get('overrides',{}).items():
  if k=='loss_shift':l+=bounded(v,k,-1,1)
  elif k=='market_shift':h+=bounded(v,k,-.9,.9)
  elif k=='withdrawal_shift':w+=bounded(v,k,-1,1)
  else:raise ValueError('Unknown shock driver '+k)
 node=q.get('entity_id')
 if node is not None:
  if node not in M.ids:raise ValueError('Unknown entity')
  if 'entity_loss' in q:l[np.where(M.ids==node)[0][0]]=bounded(q['entity_loss'],'entity_loss',0,1)
 if np.any(l<0) or np.any(l>1) or np.any(w<0) or np.any(w>1) or np.any(h<0) or np.any(h>.9):raise ValueError('Adjusted drivers exceed allowed range: loss/withdrawal 0–100%, market 0–90%.')
 return sid,meta.iloc[0].scenario,l,h,w
def summarise(o): return {k:v[0] for k,v in M.summary(o).items()}
def detail(sid,l,h,w,o,cap=None,bk=0):
 cap=np.zeros(M.N) if cap is None else cap
 return pd.DataFrame(dict(scenario_id=sid,entity_id=M.ids,sector=M.sec,nominal_liability=M.pbar,net_external_resources=M.cash+cap+M.other*(1-l)+o['price'][0]@M.hold.T,clearing_payment=o['p'][0],recovery_rate=o['recovery'][0],payment_shortfall=M.pbar-o['p'][0],internal_received=o['receipts'][0],initial_direct_loss=o['direct'][0],fire_sale_loss=o['fire'][0],internal_credit_loss=o['credit'][0],external_payment_shortfall=o['ext_short'][0],signed_equity=o['signed_equity'][0],capital_ratio=o['signed_equity'][0]/M.rwa,capital_shortfall=o['capital_shortfall'][0],liquidity_demand=o['due'][0],sale_fraction=o['q'][0],sale_proceeds=o['proceeds'][0],liquidity_gap=o['liquidity_gap'][0],default=o['default'][0].astype(int),bankruptcy_cost=o['bankruptcy_cost'][0],external_asset_loss=l,withdrawal=w))
def market(sid,h,o):
 return pd.DataFrame(dict(scenario_id=sid,asset_id=AS.asset_id,asset_class=AS.asset_class,initial_shocked_price=1-h,clearing_price=o['price'][0],sold_nominal=o['q'][0]@M.hold,fire_sale_loss=np.maximum(0,1-h-o['price'][0])*M.hold.sum(0)))
def allocation(o,rule,capbudget,liqbudget):
 rankings={'Systemic score':M.rank,'Capital shortfall':np.argsort(-o['capital_shortfall'][0]),'Liquidity shortfall':np.argsort(-o['liquidity_gap'][0]),'Uniform':np.arange(M.N)}
 if rule not in rankings:raise ValueError('Unknown allocation rule')
 n=M.N if rule=='Uniform' else 10;idx=rankings[rule][:n];cap=np.zeros(M.N);liq=np.zeros(M.N);cap[idx]=capbudget/n;liq[idx]=liqbudget/n;return cap,liq
def calculate(q):
 sid,name,l,h,w=params(q);bk=bounded(q.get('bankruptcy_cost',0),'bankruptcy_cost',0,.3)
 capbudget=bounded(q.get('capital_budget',0),'capital_budget',0,250);liqbudget=bounded(q.get('liquidity_budget',0),'liquidity_budget',0,250)
 if capbudget+liqbudget>250:raise ValueError('Combined intervention budget exceeds 250 SCU bn.')
 base=M.solve(l,h,w,bk=bk);cap,liq=allocation(base,q.get('rule','Systemic score'),capbudget,liqbudget)
 o=M.solve(l,h,w,cap,liq,record=True,bk=bk);d=detail(sid,l,h,w,o,cap,bk);d['capital_injection']=cap;d['liquidity_support']=liq
 rounds=pd.DataFrame(o['history'],columns=['round','default_count','payment_shortfall','market_loss','sold_nominal','max_delta']);rounds['scenario_id']=sid
 sector=d.groupby('sector',sort=False).agg(defaults=('default','sum'),direct_loss=('initial_direct_loss','sum'),fire_sale_loss=('fire_sale_loss','sum'),credit_loss=('internal_credit_loss','sum'),capital_shortfall=('capital_shortfall','sum'),liquidity_gap=('liquidity_gap','sum')).reset_index();sector.insert(0,'scenario_id',sid)
 return dict(scenario_id=sid,scenario=name,summary=summarise(o),entities=d,assets=market(sid,h,o),rounds=rounds,sectors=sector,baseline=summarise(base),settings=dict(bankruptcy_cost=bk,capital_budget=capbudget,liquidity_budget=liqbudget,rule=q.get('rule','Systemic score'),overrides=q.get('overrides',{}),entity_id=q.get('entity_id'),entity_loss=q.get('entity_loss')))
def simulate(q):
 n=bounded(q.get('paths',30000),'paths',1000,30000,True);seed=bounded(q.get('seed',59059),'seed',0,2**32-1,True)
 rng=np.random.default_rng(seed);loads=np.array([.75,.65,.50,.70,.60,.65]);corr=np.outer(loads,loads)+np.diag(1-loads**2)
 z=rng.standard_normal((n,6))@np.linalg.cholesky(corr).T;idio=rng.standard_normal((n,M.N));sms=[];flags=[];capital=[];liquid=[];recs=[]
 for a in range(0,n,500):
  q=z[a:a+500];u=idio[a:a+500];l=.055+.075*q[:,0,None]+.035*u
  l=l+.045*q[:,1,None]*np.isin(M.sec,[M.sectors[0],M.sectors[1],M.sectors[6]])+.07*q[:,2,None]*(M.sec==M.sectors[8])+.06*q[:,5,None]*np.isin(M.sec,[M.sectors[7],M.sectors[9]])
  l=np.clip(l,0,.95);m=np.clip(.06+.10*q[:,3,None]+.025*q[:,2,None]*np.array([1,0,0,0,0,0,0,1])+np.linspace(-.012,.012,M.M),0,.85);w=np.clip(.18+.24*q[:,4,None]+.04*u,0,1)
  o=M.solve(l,m,w);sms.append(pd.DataFrame(M.summary(o)));flags.append(o['default']);capital.append(o['capital_shortfall']);liquid.append(o['liquidity_gap']);recs.append(o['recovery'])
 f=np.concatenate(flags);mc=pd.concat(sms,ignore_index=True);loss=mc.economic_loss.to_numpy();quant=np.quantile(loss,[.95,.99])
 stats=dict(paths=n,seed=seed,systemic_crisis_probability=mc.systemic_crisis.mean(),mean_defaults=mc.defaults.mean(),mean_economic_loss=loss.mean(),var95=quant[0],es95=loss[loss>=quant[0]].mean(),var99=quant[1],es99=loss[loss>=quant[1]].mean(),mean_capital_shortfall=mc.capital_shortfall.mean(),mean_liquidity_gap=mc.liquidity_gap.mean())
 counts=f.sum(0);joint=f.astype(float).T@f.astype(float);cond=np.divide(joint,counts[:,None],out=np.full_like(joint,np.nan),where=counts[:,None]>0)
 entity=pd.DataFrame(dict(entity_id=M.ids,default_probability=f.mean(0),mean_recovery=np.concatenate(recs).mean(0),mean_capital_shortfall=np.concatenate(capital).mean(0),mean_liquidity_gap=np.concatenate(liquid).mean(0)))
 distribution=mc.groupby('defaults').size().reset_index(name='paths');distribution['probability']=distribution.paths/n
 quantiles=[dict(metric=k,percentile=p,value=float(np.quantile(mc[k],p))) for k in ['economic_loss','defaults','liquidity_gap','capital_shortfall','external_payment_shortfall'] for p in [.01,.05,.25,.50,.75,.95,.99]]
 return dict(stats=stats,entities=entity,conditional=pd.DataFrame(cond,columns=M.ids).assign(conditioning_entity=M.ids),distribution=distribution,quantiles=quantiles)
def optimise(q):
 sid,name,l,h,w=params(q);bk=bounded(q.get('bankruptcy_cost',0),'bankruptcy_cost',0,.3)
 base=M.solve(l,h,w,bk=bk);bs=summarise(base);rows=[]
 for rule in ['Systemic score','Capital shortfall','Liquidity shortfall','Uniform']:
  for c,d in product([0,50,100,200],repeat=2):
   if c+d>250:continue
   cap,liq=allocation(base,rule,c,d);sm=summarise(M.solve(l,h,w,cap,liq,bk=bk));cost=c+.05*d;avoided=bs['external_payment_shortfall']-sm['external_payment_shortfall']
   rows.append(dict(rule=rule,capital_budget=c,liquidity_budget=d,cost_proxy=cost,defaults=sm['defaults'],external_shortfall=sm['external_payment_shortfall'],economic_loss=sm['economic_loss'],capital_shortfall=sm['capital_shortfall'],liquidity_gap=sm['liquidity_gap'],avoided_external_shortfall=avoided,net_benefit=avoided-cost,feasible=int(sm['defaults']<=bs['defaults'])))
 return dict(scenario_id=sid,scenario=name,rows=rows,best=sorted([r for r in rows if r['feasible']],key=lambda x:x['net_benefit'],reverse=True)[:10])
def initial():
 val=pd.read_csv(ROOT/'finance/validation/validation_cases.csv');group=val.groupby('group').agg(cases=('case_id','size'),passed=('status',lambda s:(s=='PASS').sum())).reset_index()
 replay=pd.read_csv(ROOT/'application_validation.csv') if (ROOT/'application_validation.csv').exists() else pd.DataFrame()
 return dict(institutions=BOOK,edges=EDGES,scenarios=SC,assets=AS,**TABLES,initial=calculate({'scenario_id':'S01'}),reference_validation=group,replay=replay)
