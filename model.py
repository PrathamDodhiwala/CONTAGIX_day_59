"""CONTAGIX synthetic financial stability laboratory. All money SCU bn; fractions decimal."""
from pathlib import Path
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np,pandas as pd
from scipy.cluster.vq import kmeans2
from collections import deque
from itertools import product
P=Path(__file__).resolve().parents[1]; D=P/'data'; V=P/'validation'; D.mkdir(exist_ok=True);V.mkdir(exist_ok=True)
SEED=59001; MCSEED=59059; N=80; M=8; TOL=1e-8; MAXITER=300
rng=np.random.default_rng(SEED)
sectors=['Commercial bank','Investment bank','Insurance','Asset manager','Hedge fund','Pension fund','NBFC','Corporate borrower','Sovereign issuer','Infrastructure financier']
ids=np.array([f'CTG{i+1:03}' for i in range(N)]); sec=np.repeat(sectors,8)
prefix=['Aster','Boreal','Cinder','Dorian','Esker','Fable','Garnet','Haven']
names=[f'{prefix[i%8]} {sectors[i//8]} Research {i+1:02}' for i in range(N)]
asset_names=['Synthetic sovereign bonds','Corporate credit','Equities','Infrastructure debt','Mortgage securities','Commodities','Investment grade bonds','Emerging-market bonds']
depth=np.array([2500,1650,1200,900,1400,850,2200,950.]);impact=np.array([.35,.45,.5,.6,.45,.55,.35,.60])
def write(x,n,folder=D):
 pd.DataFrame(x).to_csv(folder/(n+'.csv'),index=False,float_format='%.12g')
def matrix(a,n,labels=ids):
 write(pd.DataFrame(a,columns=labels).assign(entity_id=labels)[['entity_id']+list(labels)],n)
# Liability orientation: row debtor -> column creditor. Guarantee/derivative only booked crystallised payable, not notional.
typ=['Interbank lending','Corporate lending','Sovereign bonds','Cross-institution investment','Derivative payable','Repo payable','Crystallised insurance guarantee','Wholesale funding']
edges=[]; L=np.zeros((N,N)); type_mats={a:np.zeros((N,N)) for a in typ}
for i in range(N):
 js={ (i+1)%N }
 weights=np.where(sec==sec[i],3.,1.);weights[i]=0
 while len(js)<9:
  j=int(rng.choice(N,p=weights/weights.sum()));js.add(j)
 for j in sorted(js):
  if sec[i]=='Sovereign issuer': k=2
  elif sec[i]=='Corporate borrower' or sec[i]=='Infrastructure financier': k=1
  elif sec[i]=='Insurance' and rng.random()<.30:k=6
  else:k=int(rng.choice([0,3,4,5,7],p=[.28,.18,.16,.17,.21]))
  val=float(rng.uniform(1.5,12)*(2.0 if i<8 or j<8 else 1))
  L[i,j]+=val;type_mats[typ[k]][i,j]+=val
  edges.append(dict(edge_id=f'E{len(edges)+1:04}',debtor_id=ids[i],creditor_id=ids[j],exposure_type=typ[k],nominal_scu_bn=val,secured_flag=int(k==5),maturity_days=int(rng.choice([30,90,180,365])),recovery_assumption='endogenous clearing'))
internal_pay=L.sum(1);internal_rec=L.sum(0)
# external securities holdings exclude internal claims; no overlap with interentity assets.
hold=rng.gamma(2.1,9.,(N,M));hold[64:72]*=.55;hold[24:48]*=1.65
cash=rng.uniform(15,55,N);other=rng.uniform(105,240,N);other[:8]*=1.7
A=cash+other+hold.sum(1)+internal_rec
eqratio=np.repeat([.10,.10,.15,.15,.13,.20,.13,.20,.18,.15],8)*rng.uniform(.8,1.2,N)
equity=A*eqratio;external_liab=A-equity-internal_pay
assert np.min(external_liab)>0
pbar=external_liab+internal_pay;Pi=L/pbar[:,None];extshare=external_liab/pbar
rwa=other*.70+hold.sum(1)*.65+internal_rec*.85
capital_floor=np.repeat([.08,.08,.10,.08,.08,.08,.08,.08,.08,.08],8)
wholesale_share=np.repeat([.38,.55,.18,.25,.55,.13,.40,.25,.20,.30],8)
master=pd.DataFrame(dict(entity_id=ids,institution=names,sector=sec,cash_scu_bn=cash,other_external_assets_scu_bn=other,common_assets_scu_bn=hold.sum(1),network_assets_scu_bn=internal_rec,total_assets_scu_bn=A,network_liabilities_scu_bn=internal_pay,external_liabilities_scu_bn=external_liab,total_liabilities_scu_bn=pbar,equity_scu_bn=equity,rwa_scu_bn=rwa,capital_floor=capital_floor,wholesale_share=wholesale_share))
# graph metrics: directed liability edges. Degree and weighted in/out; unweighted directed Brandes; weighted PageRank & eigenvector.
adj=L>0; indeg=adj.sum(0);outdeg=adj.sum(1)
bc=np.zeros(N)
for i in range(N):
 stack=[];pred=[[] for j in range(N)];sig=np.zeros(N);sig[i]=1;dist=np.full(N,-1);dist[i]=0;q=deque([i])
 while q:
  v=q.popleft();stack.append(v)
  for w in np.flatnonzero(adj[v]):
   if dist[w]<0:q.append(w);dist[w]=dist[v]+1
   if dist[w]==dist[v]+1:sig[w]+=sig[v];pred[w].append(v)
 delta=np.zeros(N)
 while stack:
  w=stack.pop()
  for v in pred[w]:delta[v]+=sig[v]/sig[w]*(1+delta[w])
  if w!=i:bc[w]+=delta[w]
bc/=((N-1)*(N-2))
pr=np.full(N,1/N);Pnorm=L/internal_pay[:,None]
for _ in range(1000):
 new=.15/N+.85*(pr@Pnorm)
 if np.max(abs(new-pr))<1e-13:pr=new;break
 pr=new
eig=np.ones(N)/np.sqrt(N)
for _ in range(1000):
 new=L.T@eig;new/=np.linalg.norm(new)
 if np.max(abs(new-eig))<1e-13:eig=new;break
 eig=new
sym=L+L.T;deg=sym.sum(1);norm=sym/np.sqrt(deg[:,None]*deg[None,:])
vals,vec=np.linalg.eigh(norm);ev=vec[:,-5:];ev/=np.maximum(np.linalg.norm(ev,axis=1,keepdims=True),1e-12)
_,community=kmeans2(ev,5,minit='++',seed=SEED,iter=50)
conc=(L/internal_pay[:,None])**2;hhi_debt=conc.sum(1);hhi_rec=((L/internal_rec[None,:])**2).sum(0)
within=np.array([L[i,community==community[i]].sum()/internal_pay[i] for i in range(N)])
def norm01(x):return (x-x.min())/max(x.max()-x.min(),1e-12)
score=100*(.25*norm01(internal_pay)+.20*norm01(internal_rec)+.20*norm01(bc)+.15*norm01(pr)+.10*norm01(eig)+.10*norm01(hhi_debt))
rank=(-score).argsort();ranks=np.empty(N,int);ranks[rank]=np.arange(1,N+1)
graph=pd.DataFrame(dict(entity_id=ids,in_degree=indeg,out_degree=outdeg,weighted_in_scu_bn=internal_rec,weighted_out_scu_bn=internal_pay,betweenness=bc,eigenvector=eig,pagerank=pr,creditor_hhi=hhi_debt,debtor_hhi=hhi_rec,community=community+1,within_community_share=within,core_flag=(ranks<=20).astype(int),systemic_score=score,rank=ranks))
# Base external markets; EN and fire-sale solve in one monotone iteration.
def solve(loss,market,withdraw,cap=None,liq=None,Lx=L,ext=external_liab,asset_other=other,record=False,bk=0.):
 loss=np.asarray(loss,dtype=float); market=np.asarray(market,dtype=float);withdraw=np.asarray(withdraw,dtype=float)
 if loss.ndim==1:loss=loss[None,:]
 if market.ndim==1:market=market[None,:]
 if withdraw.ndim==1:withdraw=withdraw[None,:]
 if not (loss.shape[1]==N and market.shape[1]==M and withdraw.shape[1]==N):raise ValueError('invalid dimensions')
 if any(np.any(~np.isfinite(x)) or np.any(x<0) or np.any(x>1) for x in [loss,market,withdraw]) or not 0<=bk<=1:raise ValueError('invalid fraction')
 if np.any(market>.90):raise ValueError('market haircut exceeds 90% price-floor bound')
 cap=np.zeros(N) if cap is None else np.asarray(cap);liq=np.zeros(N) if liq is None else np.asarray(liq)
 if np.any(cap<0) or np.any(liq<0):raise ValueError('negative intervention')
 B=len(loss);pb=Lx.sum(1)+ext;pi=np.divide(Lx,pb[:,None],out=np.zeros_like(Lx),where=pb[:,None]>0)
 cash_resources=cash+cap;ex=asset_other*(1-loss)+cash_resources
 baseprice=1-market;price=np.maximum(.10,baseprice);p=np.broadcast_to(pb,(B,N)).copy();q=np.zeros((B,N));history=[]
 initial_def=(ex+price@hold.T+Lx.sum(0)<pb-TOL).sum(1)
 # monotone recursions capped min at previous. All sales at common terminal clearing price; marked initial holdings counted once.
 for k in range(1,MAXITER+1):
  receipts=p@pi
  due=withdraw*wholesale_share*ext+.30*Lx.sum(1)
  gap=np.maximum(0,due-cash_resources-.30*receipts-liq)
  hv=price@hold.T
  qnew=np.minimum(1,np.divide(gap,hv,out=np.ones_like(gap),where=hv>0))
  qnew=np.maximum(q,qnew)
  qty=qnew@hold
  prnew=np.minimum(price,np.maximum(.10,baseprice*np.exp(-impact*qty/depth)))
  available=ex+prnew@hold.T+receipts
  # bankruptcy-cost extension destroys bk fraction of available assets only for underfunded entities
  cost=np.where(available<pb-TOL,bk*available,0)
  pnew=np.minimum(p,np.minimum(pb,np.maximum(available-cost,0)))
  delta=max(np.max(abs(pnew-p)),np.max(abs(prnew-price)),np.max(abs(qnew-q)))
  p,price,q=pnew,prnew,qnew
  if record:history.append([k,int((p[0]<pb-TOL).sum()),float((pb-p[0]).sum()),float((1-price[0])@hold.sum(0)),float((q[0]@hold).sum()),float(delta)])
  if delta<TOL:break
 else:raise RuntimeError(f'nonconvergence {delta}')
 receipts=p@pi;available=ex+price@hold.T+receipts;cost=np.where(available<pb-TOL,bk*available,0)
 # cash uses and proceeds, liquidity loan excluded from net resource (offsetting liability). Remaining gap after sale.
 due=withdraw*wholesale_share*ext+.30*Lx.sum(1)
 proceeds=q*(price@hold.T);lgap=np.maximum(0,due-cash_resources-.30*receipts-liq-proceeds)
 signed=available-cost-pb;capital=np.maximum(0,capital_floor*rwa-signed)
 direct=loss*asset_other+market@hold.T
 fire=np.maximum(0,baseprice-price)@hold.T
 gross_credit=Lx.sum(0)-receipts
 extpaid=p*(ext/pb)
 default=(p<pb-1e-6)
 rec=np.divide(p,pb,out=np.ones_like(p),where=pb>0)
 out=dict(p=p,recovery=rec,default=default,initial_def=initial_def,price=price,q=q,proceeds=proceeds,liquidity_gap=lgap,capital_shortfall=capital,signed_equity=signed,direct=direct,fire=fire,credit=gross_credit,bankruptcy_cost=cost,ext_short=ext-extpaid,available=available,receipts=receipts,due=due,iterations=k,history=history,residual=np.max(abs(p-np.minimum(pb,np.maximum(available-cost,0))),axis=1))
 return out
def summary(o):
 return dict(defaults=o['default'].sum(1),initial_defaults=o['initial_def'],secondary_defaults=o['default'].sum(1)-o['initial_def'],economic_loss=(o['direct']+o['fire']+o['bankruptcy_cost']).sum(1),direct_loss=o['direct'].sum(1),fire_sale_loss=o['fire'].sum(1),internal_credit_loss=o['credit'].sum(1),external_payment_shortfall=o['ext_short'].sum(1),liquidity_gap=o['liquidity_gap'].sum(1),capital_shortfall=o['capital_shortfall'].sum(1),systemic_crisis=(o['default'].sum(1)>=8).astype(int),iterations=np.full(len(o['default']),o['iterations']),clearing_residual=o['residual'])
# scenario drivers: loss rates per sector and asset haircut plus withdrawal. Distinct presets and sensitivity levels.
cases=[]
def case(name,loss=0,market=0,withdraw=0,sector=None,sloss=0,asset=None,aloss=0,node=None,nloss=0):
 l=np.full(N,float(loss));m=np.full(M,float(market));w=np.full(N,float(withdraw))
 if sector is not None:l[sec==sectors[sector]]=sloss
 if asset is not None:m[asset]=aloss
 if node is not None:l[node]=nloss
 cases.append((f'S{len(cases):02}',name,l,m,w))
case('Base')
case('Largest commercial bank failure',node=int(np.argmax(A[:8])),nloss=.95,withdraw=.18)
case('Major investment bank failure',node=8+int(np.argmax(A[8:16])),nloss=.95,withdraw=.20)
for i,s in enumerate(sectors):case(s+' distress',loss=.015,market=.025,withdraw=.15,sector=i,sloss=.48)
for i,a in enumerate(asset_names):case(a+' shock',loss=.025,market=.015,withdraw=.18,asset=i,aloss=.35)
for x in [.10,.25,.50,.75,1.]:case(f'Wholesale freeze {x:.0%}',withdraw=x)
for x in [.05,.10,.20,.30]:case(f'Broad asset crash {x:.0%}',market=x,withdraw=.20)
for x in [.05,.10,.20,.35]:case(f'Macro credit shock {x:.0%}',loss=x,market=.04,withdraw=.12)
case('Rate shock 200bp proxy',loss=.03,market=.09,withdraw=.15,asset=0,aloss=.15)
case('Rate shock 400bp proxy',loss=.06,market=.16,withdraw=.20,asset=0,aloss=.24)
case('Corporate default cluster',sector=7,sloss=.68,market=.08,withdraw=.30,loss=.04)
case('Sovereign-bank linkage',sector=8,sloss=.70,market=.12,asset=0,aloss=.40,withdraw=.30,loss=.05)
case('Derivative counterparty default',node=rank[0],nloss=.90,market=.10,withdraw=.22)
case('Infrastructure project cluster',sector=9,sloss=.70,market=.08,asset=3,aloss=.32,withdraw=.25)
case('Insurance claims event',sector=2,sloss=.65,market=.06,withdraw=.20)
case('Funding and market crisis',loss=.12,market=.22,withdraw=.80)
case('Combined severe crisis',loss=.25,market=.35,withdraw=.90)
case('Extreme systemic crisis',loss=.45,market=.50,withdraw=1.)
# centrality and data tables
def main():
 write(master,'institution_master');write(edges,'exposure_edges');matrix(L,'liability_matrix');matrix(L.T,'asset_matrix');matrix(adj.astype(int),'adjacency_matrix');matrix(Pi,'relative_liability_matrix')
 for k,a in type_mats.items():matrix(a,'matrix_'+typ.index(k).__str__())
 write(pd.DataFrame(hold,columns=asset_names).assign(entity_id=ids)[['entity_id']+asset_names],'common_holdings')
 write(dict(asset_id=[f'AST{i+1:02}' for i in range(M)],asset_class=asset_names,market_depth_scu_bn=depth,impact_coefficient=impact,initial_price=np.ones(M)),'asset_master')
 write(graph,'network_metrics');write([dict(nodes=N,directed_edges=int(adj.sum()),density=adj.sum()/(N*(N-1)),internal_exposure=L.sum(),external_liabilities=external_liab.sum(),aggregate_equity=equity.sum(),weighted_core_share=internal_pay[ranks<=20].sum()/L.sum())],'system_metrics')
 sector_mat=np.zeros((10,10));com_mat=np.zeros((5,5))
 for i,j in zip(*np.nonzero(L)):sector_mat[i//8,j//8]+=L[i,j];com_mat[community[i],community[j]]+=L[i,j]
 write(pd.DataFrame(sector_mat,columns=sectors).assign(debtor_sector=sectors)[['debtor_sector']+sectors],'sector_matrix')
 write(pd.DataFrame(com_mat,columns=[f'C{i+1}' for i in range(5)]).assign(community=[f'C{i+1}' for i in range(5)])[['community']+[f'C{i+1}' for i in range(5)]],'community_matrix')
 write(master.groupby('sector',sort=False).agg(entities=('entity_id','size'),assets=('total_assets_scu_bn','sum'),equity=('equity_scu_bn','sum'),cash=('cash_scu_bn','sum'),network_assets=('network_assets_scu_bn','sum'),network_liabilities=('network_liabilities_scu_bn','sum')).reset_index(),'sector_summary')
 case_meta=[];drivers=[];mkt=[];results=[];detail=[];rounds=[];prices=[];secout=[];tests=[]
 def check(group,desc,expected,actual,tol=1e-6):
  expected=float(expected);actual=float(actual);tests.append(dict(case_id=f'V{len(tests)+1:06}',group=group,description=desc,expected=expected,actual=actual,tolerance=tol,status='PASS' if abs(expected-actual)<=tol else 'FAIL'))
 for i in range(N):
  check('Balance sheet',ids[i],master.total_assets_scu_bn[i],pbar[i]+equity[i]);check('Internal assets',ids[i],sum(e['nominal_scu_bn'] for e in edges if e['creditor_id']==ids[i]),internal_rec[i]);check('Internal liabilities',ids[i],sum(e['nominal_scu_bn'] for e in edges if e['debtor_id']==ids[i]),internal_pay[i]);check('Relative weights',ids[i],1,Pi[i].sum()+extshare[i])
 check('Network conservation','Internal asset vs liability',internal_rec.sum(),internal_pay.sum());check('PageRank','sum',1,pr.sum(),1e-10);check('Graph edges','edge count',len(edges),adj.sum(),0)
 for sid,name,l,m,w in cases:
  case_meta.append(dict(scenario_id=sid,scenario=name,mean_external_asset_loss=l.mean(),mean_market_haircut=m.mean(),mean_withdrawal=w.mean()))
  for i in range(N):drivers.append(dict(scenario_id=sid,entity_id=ids[i],external_asset_loss=l[i],withdrawal=w[i]))
  for j in range(M):mkt.append(dict(scenario_id=sid,asset_id=f'AST{j+1:02}',market_haircut=m[j]))
  o=solve(l,m,w,record=True);sm=summary(o);results.append(dict(scenario_id=sid,scenario=name,**{k:v[0] for k,v in sm.items()}))
  for i in range(N):
   row=dict(scenario_id=sid,entity_id=ids[i],sector=sec[i],nominal_liability=pbar[i],net_external_resources=cash[i]+other[i]*(1-l[i])+o['price'][0]@hold[i],clearing_payment=o['p'][0,i],recovery_rate=o['recovery'][0,i],payment_shortfall=pbar[i]-o['p'][0,i],internal_received=o['receipts'][0,i],initial_direct_loss=o['direct'][0,i],fire_sale_loss=o['fire'][0,i],internal_credit_loss=o['credit'][0,i],external_payment_shortfall=o['ext_short'][0,i],signed_equity=o['signed_equity'][0,i],capital_ratio=o['signed_equity'][0,i]/rwa[i],capital_shortfall=o['capital_shortfall'][0,i],liquidity_demand=o['due'][0,i],sale_fraction=o['q'][0,i],sale_proceeds=o['proceeds'][0,i],liquidity_gap=o['liquidity_gap'][0,i],default=int(o['default'][0,i]))
   detail.append(row);check('Clearing fixed point',sid+'/'+ids[i],min(pbar[i],row['net_external_resources']+row['internal_received']),row['clearing_payment']);check('Recovery',sid+'/'+ids[i],row['clearing_payment'],row['recovery_rate']*pbar[i]);check('Creditor loss',sid+'/'+ids[i],internal_rec[i]-row['internal_received'],row['internal_credit_loss']);check('Equity bridge',sid+'/'+ids[i],equity[i]-row['initial_direct_loss']-row['fire_sale_loss']-row['internal_credit_loss'],row['signed_equity']);check('Liquidity',sid+'/'+ids[i],max(0,row['liquidity_demand']-cash[i]-.30*row['internal_received']-row['sale_proceeds']),row['liquidity_gap'])
  for h in o['history']:rounds.append(dict(zip(['round','default_count','payment_shortfall','market_loss','sold_nominal','max_delta'],h),scenario_id=sid))
  for j in range(M):prices.append(dict(scenario_id=sid,asset_id=f'AST{j+1:02}',initial_shocked_price=1-m[j],clearing_price=o['price'][0,j],sold_nominal=(o['q'][0]@hold)[j],fire_sale_loss=max(0,1-m[j]-o['price'][0,j])*hold[:,j].sum()))
  for s in sectors:
   a=sec==s;secout.append(dict(scenario_id=sid,sector=s,defaults=o['default'][0,a].sum(),direct_loss=o['direct'][0,a].sum(),fire_sale_loss=o['fire'][0,a].sum(),credit_loss=o['credit'][0,a].sum(),capital_shortfall=o['capital_shortfall'][0,a].sum(),liquidity_gap=o['liquidity_gap'][0,a].sum()))
  check('System loss identity',sid,sm['economic_loss'][0],sm['direct_loss'][0]+sm['fire_sale_loss'][0]);check('Payments conserved',sid,o['p'].sum(),o['receipts'].sum()+external_liab.sum()-o['ext_short'].sum())
 write(case_meta,'scenario_catalog');write(drivers,'scenario_entity_drivers');write(mkt,'scenario_market_drivers');write(results,'stress_summary');write(detail,'stress_entity_detail');write(rounds,'contagion_rounds');write(prices,'fire_sale_results');write(secout,'stress_sector_detail')
 # MC factor correlation from common latent loadings; positive definite. 30k paths, chunks, idiosyncratic normals.
 rng=np.random.default_rng(MCSEED);namesf=['macro','bank','sovereign','market','liquidity','corporate'];loads=np.array([.75,.65,.50,.70,.60,.65]);corr=np.outer(loads,loads)+np.diag(1-loads**2)
 write(pd.DataFrame(corr,columns=namesf).assign(factor=namesf)[['factor']+namesf],'mc_correlation')
 z=rng.standard_normal((30000,6))@np.linalg.cholesky(corr).T;idio=rng.standard_normal((30000,N))
 allsm=[];flags=[];capital=[];liquid=[];recs=[]
 for a in range(0,30000,500):
  q=z[a:a+500];u=idio[a:a+500];l=.055+.075*q[:,0,None]+.035*u
  l=l+ .045*q[:,1,None]*np.isin(sec,[sectors[0],sectors[1],sectors[6]])+.07*q[:,2,None]*(sec==sectors[8])+.06*q[:,5,None]*np.isin(sec,[sectors[7],sectors[9]])
  l=np.clip(l,0,.95);m=np.clip(.06+.10*q[:,3,None]+.025*q[:,2,None]*np.array([1,0,0,0,0,0,0,1])+np.linspace(-.012,.012,M),0,.85)
  w=np.clip(.18+.24*q[:,4,None]+.04*u,0,1)
  o=solve(l,m,w);sm=summary(o);allsm.append(pd.DataFrame(sm));flags.append(o['default']);capital.append(o['capital_shortfall']);liquid.append(o['liquidity_gap']);recs.append(o['recovery'])
 f=np.concatenate(flags);cs=np.concatenate(capital);ls=np.concatenate(liquid);rr=np.concatenate(recs);mc=pd.concat(allsm,ignore_index=True);mc.insert(0,'path_id',np.arange(1,len(mc)+1))
 for j,k in enumerate(namesf):mc[k+'_z']=z[:,j]
 write(mc,'mc_paths');write(pd.DataFrame(f.astype(int),columns=ids).assign(path_id=mc.path_id)[['path_id']+list(ids)],'mc_default_flags')
 loss=mc.economic_loss.to_numpy();quant=np.quantile(loss,[.95,.99])
 write([dict(paths=len(mc),seed=MCSEED,systemic_crisis_probability=mc.systemic_crisis.mean(),mean_defaults=mc.defaults.mean(),mean_economic_loss=loss.mean(),var95=quant[0],es95=loss[loss>=quant[0]].mean(),var99=quant[1],es99=loss[loss>=quant[1]].mean(),mean_capital_shortfall=mc.capital_shortfall.mean(),mean_liquidity_gap=mc.liquidity_gap.mean())],'mc_summary')
 write(dict(entity_id=ids,default_probability=f.mean(0),mean_recovery=rr.mean(0),mean_capital_shortfall=cs.mean(0),mean_liquidity_gap=ls.mean(0)),'mc_entity')
 count=f.sum(0);joint=f.astype(np.float64).T@f.astype(np.float64);cond=np.divide(joint,count[:,None],out=np.full_like(joint,np.nan),where=count[:,None]>0)
 write(pd.DataFrame(cond,columns=ids).assign(conditioning_entity=ids)[['conditioning_entity']+list(ids)],'conditional_defaults')
 write(mc.groupby('defaults').size().reset_index(name='paths').assign(probability=lambda x:x.paths/len(mc)),'cascade_distribution')
 for met in ['economic_loss','defaults','liquidity_gap','capital_shortfall','external_payment_shortfall']: 
  pass
 write([dict(metric=k,percentile=p,value=float(np.quantile(mc[k],p))) for k in ['economic_loss','defaults','liquidity_gap','capital_shortfall','external_payment_shortfall'] for p in [.01,.05,.25,.50,.75,.95,.99]],'mc_quantiles')
 check('MC path count','paths',30000,len(mc),0);check('MC correlation','positive definite',1,int(np.linalg.eigvalsh(corr).min()>0),0);check('MC loss decomposition','mean',loss.mean(),(mc.direct_loss+mc.fire_sale_loss).mean());check('MC default count','sum counts',f.sum(),mc.defaults.sum(),0)
 for i in range(N):check('MC conditional diagonal',ids[i],1 if count[i] else 0,cond[i,i] if count[i] else 0)
 # Intervention optimization: finite, explicit grid using same severe scenario; target ranking by systemic score or pre-intervention deficit.
 sid,name,l,m,w=cases[-2];base=solve(l,m,w);bs=summary(base);opt=[]
 rankings={'Systemic score':rank,'Capital shortfall':np.argsort(-base['capital_shortfall'][0]),'Liquidity shortfall':np.argsort(-base['liquidity_gap'][0]),'Uniform':np.arange(N)}
 for rule,ordering in rankings.items():
  for capbudget,liqbudget in product([0,50,100,200],[0,50,100,200]):
   if capbudget+liqbudget>250:continue
   n=80 if rule=='Uniform' else 10;idx=ordering[:n];cap=np.zeros(N);liq=np.zeros(N);cap[idx]=capbudget/n;liq[idx]=liqbudget/n
   o=solve(l,m,w,cap,liq);sm=summary(o);cost=capbudget+.05*liqbudget
   # losses avoided in external creditor shortfalls, not economic loss plus internal shortfalls
   avoided=bs['external_payment_shortfall'][0]-sm['external_payment_shortfall'][0];obj=avoided-cost
   opt.append(dict(rule=rule,capital_budget=capbudget,liquidity_budget=liqbudget,cost_proxy=cost,defaults=sm['defaults'][0],external_shortfall=sm['external_payment_shortfall'][0],economic_loss=sm['economic_loss'][0],capital_shortfall=sm['capital_shortfall'][0],liquidity_gap=sm['liquidity_gap'][0],avoided_external_shortfall=avoided,net_benefit=obj,feasible=int(sm['defaults'][0]<=bs['defaults'][0] and capbudget+liqbudget<=250)))
 write(opt,'intervention_grid');oo=pd.DataFrame(opt);write(oo[oo.feasible==1].sort_values('net_benefit',ascending=False).head(10),'intervention_best')
 # exposure caps: reduce concentrated individual bilateral claims, replace equally with external liabilities AND external assets to keep book equity invariant.
 div=[]
 for caprate in [.05,.10,.15,.20,.30,1.]:
  lx=np.minimum(L,caprate*internal_pay[:,None]);outred=(L-lx).sum(1);inred=(L-lx).sum(0)
  ex=external_liab+outred;oth=other+inred
  o=solve(l,m,w,Lx=lx,ext=ex,asset_other=oth);sm=summary(o)
  div.append(dict(max_original_internal_share=caprate,network_reduction=(L-lx).sum(),external_replacement=(L-lx).sum(),defaults=sm['defaults'][0],economic_loss=sm['economic_loss'][0],external_payment_shortfall=sm['external_payment_shortfall'][0],liquidity_gap=sm['liquidity_gap'][0],capital_shortfall=sm['capital_shortfall'][0],transaction_cost_proxy=.01*(L-lx).sum(),avoided_external_shortfall=bs['external_payment_shortfall'][0]-sm['external_payment_shortfall'][0]))
  check('Diversification assets','cap '+str(caprate),A.sum(),(cash+oth+hold.sum(1)+lx.sum(0)).sum());check('Diversification liability','cap '+str(caprate),pbar.sum(),(ex+lx.sum(1)).sum())
 write(div,'diversification_grid')
 bcost=[]
 for rate in [0,.05,.10,.20]:
  o=solve(l,m,w,bk=rate);sm=summary(o);bcost.append(dict(bankruptcy_cost_rate=rate,bankruptcy_cost=o['bankruptcy_cost'].sum(),**{k:v[0] for k,v in sm.items()}))
 write(bcost,'bankruptcy_extension')
 for name,inputs in [('negative loss',(-np.ones(N),np.zeros(M),np.zeros(N))),('haircut >1',(np.zeros(N),np.full(M,1.1),np.zeros(N))),('withdrawal >1',(np.zeros(N),np.zeros(M),np.full(N,1.1)))]:
  try:solve(*inputs);result=0
  except ValueError:result=1
  check('Invalid inputs',name,1,result,0)
 # independent 2-node EN analytic toy: bank0 owes 100 internal+external, bank1 receives half, clearing 40 & 20.
 def en_toy(L,e,ext):
  pb=L.sum(1)+ext;pi=np.divide(L,pb[:,None],out=np.zeros_like(L),where=pb[:,None]>0);p=pb.copy()
  for _ in range(1000):
   t=np.minimum(pb,np.maximum(0,e+p@pi))
   if np.max(abs(t-p))<1e-12:return t
   p=t
  raise RuntimeError
 x=en_toy(np.array([[0.,50.],[0.,0.]]),np.array([40.,0.]),np.array([50.,50.]))
 check('Analytical toy','debtor clearing',40,x[0]);check('Analytical toy','creditor clearing',20,x[1])
 vv=pd.DataFrame(tests);write(vv,'validation_cases',V)
 print('TESTS',vv.status.value_counts().to_dict());print('STRESS',pd.DataFrame(results).tail(3).to_string(index=False));print('MC',pd.read_csv(D/'mc_summary.csv').to_string(index=False));print('BEST',oo.sort_values('net_benefit',ascending=False).head(1).to_string(index=False))
 assert (vv.status=='PASS').all()
if __name__=='__main__':main()
