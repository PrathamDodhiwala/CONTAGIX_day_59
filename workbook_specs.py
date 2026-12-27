from pathlib import Path
import pandas as pd,numpy as np,json
P=Path(__file__).resolve().parents[1];D=P/'data';V=P/'validation'
read=lambda a:pd.read_csv(D/(a+'.csv'))
def col(n):
 s=''
 while n:n,r=divmod(n-1,26);s=chr(65+r)+s
 return s
spec=[]
def add(name,headers,rows,raw=False):
 def clean(v):
  if pd.isna(v):return None
  if isinstance(v,np.generic):return v.item()
  return v
 spec.append(dict(name=name,headers=list(headers),rows=[[clean(v) for v in r] for r in rows],raw=raw))
def tab(name,fn,df=None): 
 if df is None:df=read(fn)
 add(name,df.columns,df.itertuples(index=False,name=None),True)
N=80;cases=read('scenario_catalog');ids=read('institution_master').entity_id.tolist()
last=col(5+24)
add('Dashboard',['Metric / control','Selected result','Definition'],[
 ['Scenario index',1,'1–44; scenario_catalog order'],['Scenario name',"=INDEX('Scenario Catalog'!$C$6:$C$49,C6)",'Live clearing conditional on stored terminal prices'],
 ['Institutions',"=COUNTA('Institution Master'!B6:B85)",'Synthetic entities'],['Exposure edges',"=COUNTA('Exposure Edges'!B6:B725)",'Directed debtor to creditor'],
 ['Defaults',"=SUM('Live Financials'!M6:M85)",'Payment shortfall > 0.000001 SCU bn'],['Economic loss',"=SUM('Live Financials'!S6:S85)",'Direct + incremental market loss, SCU bn'],['Internal credit loss',"=SUM('Live Financials'!H6:H85)",'Gross transmission; not additional system loss'],['External payment shortfall',"=SUM('Live Financials'!G6:G85)",'SCU bn'],['Capital shortfall',"=SUM('Live Financials'!K6:K85)",'Illustrative fixed RWA, SCU bn'],['Liquidity gap',"=SUM('Live Financials'!O6:O85)",'After modelled sales, SCU bn'],['MC crisis probability',"='MC Summary'!D6",'Stored snapshot, 8+ defaults'],['MC ES99',"='MC Summary'!J6",'Stored snapshot; economic loss SCU bn'],['Model scope','Synthetic research','Not regulatory compliance or actual policy advice']])
add('Live Balance',['Entity','Cash','Other external','Common assets','Internal assets','Total assets','Internal liabilities','External liabilities','Total liabilities','Equity','RWA','Capital floor','Wholesale share','Residual'],[
 [f"='Institution Master'!B{r}",f"='Institution Master'!E{r}",f"='Institution Master'!F{r}",f"=SUM('Common Holdings'!C{r}:J{r})",f"=SUM('Asset Matrix'!C{r}:CD{r})",f'=SUM(C{r}:F{r})',f"=SUM('Liability Matrix'!C{r}:CD{r})",f"='Institution Master'!K{r}",f'=SUM(H{r}:I{r})',f'=G{r}-J{r}',f"='Institution Master'!N{r}",f"='Institution Master'!O{r}",f"='Institution Master'!P{r}",f"=K{r}-'Institution Master'!M{r}"] for r in range(6,86)])
add('Active Drivers',['Entity','External asset loss','Withdrawal'],[[f"='Live Balance'!B{r}",f"=INDEX('Entity Drivers'!$D$6:$D${5+len(cases)*N},(Dashboard!$C$6-1)*80+{r-5})",f"=INDEX('Entity Drivers'!$E$6:$E${5+len(cases)*N},(Dashboard!$C$6-1)*80+{r-5})"] for r in range(6,86)])
add('Active Market',['Measure']+read('asset_master').asset_id.tolist(),[
 ['Original haircut']+[f"=INDEX('Market Drivers'!$D$6:$D${5+len(cases)*8},(Dashboard!$C$6-1)*8+{j+1})" for j in range(8)],
 ['Terminal price (Python)']+[f"=INDEX('Fire Sale Snapshots'!$E$6:$E${5+len(cases)*8},(Dashboard!$C$6-1)*8+{j+1})" for j in range(8)]])
rr=[]
for i,r in enumerate(range(6,86)):
 row=[f"='Live Balance'!B{r}",f"='Live Balance'!J{r}",f"='Live Balance'!C{r}+'Live Balance'!D{r}*(1-'Active Drivers'!C{r})+SUMPRODUCT('Common Holdings'!C{r}:J{r},'Active Market'!$C$7:$J$7)",f'=C{r}']
 for t in range(1,25):
  prev=col(5+t-1); ac=col(i+3)
  row.append(f"=MIN(C{r},MAX(0,D{r}+SUMPRODUCT('Relative Obligations'!{ac}$6:{ac}$85,{prev}$6:{prev}$85)))")
 rr.append(row)
add('Live Clearing',['Entity','Nominal obligations','External available','Round 0']+[f'Round {t}' for t in range(1,25)],rr)
rr=[]
for i,r in enumerate(range(6,86)):
 ac=col(i+3)
 rr.append([f"='Live Balance'!B{r}",f"='Live Clearing'!{last}{r}",f"=IFERROR(C{r}/'Live Balance'!J{r},1)",f"=SUMPRODUCT('Relative Obligations'!{ac}$6:{ac}$85,'Live Clearing'!${last}$6:${last}$85)",f"='Live Balance'!J{r}-C{r}",f"=F{r}*'Live Balance'!I{r}/'Live Balance'!J{r}",f"='Live Balance'!F{r}-E{r}",f"='Live Clearing'!D{r}+E{r}-'Live Balance'!J{r}",f"=IFERROR(I{r}/'Live Balance'!L{r},\"n.a.\")",f"=MAX(0,'Live Balance'!L{r}*'Live Balance'!M{r}-I{r})",0,f'=IF(F{r}>0.000001,1,0)',f"='Live Balance'!D{r}*'Active Drivers'!C{r}+SUMPRODUCT('Common Holdings'!C{r}:J{r},'Active Market'!$C$6:$J$6)",f"=MAX(0,R{r}-'Live Balance'!C{r}-0.30*E{r}-Q{r})",f"=MIN(1,MAX(0,R{r}-'Live Balance'!C{r}-0.30*E{r})/SUMPRODUCT('Common Holdings'!C{r}:J{r},'Active Market'!$C$7:$J$7))",f"=P{r}*SUMPRODUCT('Common Holdings'!C{r}:J{r},'Active Market'!$C$7:$J$7)",f"='Active Drivers'!D{r}*'Live Balance'!N{r}*'Live Balance'!I{r}+0.30*'Live Balance'!H{r}",f"=N{r}+T{r}",f"='Live Balance'!E{r}-SUMPRODUCT('Common Holdings'!C{r}:J{r},'Active Market'!$C$7:$J$7)-SUMPRODUCT('Common Holdings'!C{r}:J{r},'Active Market'!$C$6:$J$6)"])
# M default; prior inserted L zero removed? header L is reserved for asset coverage formula.
for j,row in enumerate(rr):
 r=j+6;row[10]=f"=IFERROR(('Live Clearing'!D{r}+E{r})/'Live Balance'!J{r},\"n.a.\")"
add('Live Financials',['Entity','Payment','Recovery rate','Internal received','Payment shortfall','External shortfall','Internal credit loss','Signed equity','Capital ratio','Capital shortfall','Asset coverage','Default flag','Direct loss','Liquidity gap','Sale fraction','Sale proceeds','Liquidity demand','Economic loss','Fire sale loss'],rr)
add('Live Checks',['Entity','Balance residual','Clearing residual','Equity residual','Payment bounds','Status'],[
 [f"='Live Balance'!B{r}",f"='Live Balance'!O{r}",f"='Live Financials'!C{r}-MIN('Live Balance'!J{r},'Live Clearing'!D{r}+'Live Financials'!E{r})",f"='Live Financials'!I{r}-('Live Balance'!K{r}-'Live Financials'!N{r}-'Live Financials'!T{r}-'Live Financials'!H{r})",f"=IF(AND('Live Financials'!C{r}>=0,'Live Financials'!C{r}<='Live Balance'!J{r}+0.000001),0,1)",f'=IF(MAX(ABS(C{r}),ABS(D{r}),ABS(E{r}),F{r})<0.000001,"PASS","FAIL")'] for r in range(6,86)])
# Distinct source and snapshot schedules. Large path-level files in CSV.
mapping=[('Institution Master','institution_master'),('Exposure Edges','exposure_edges'),('Liability Matrix','liability_matrix'),('Asset Matrix','asset_matrix'),('Adjacency Matrix','adjacency_matrix'),('Relative Obligations','relative_liability_matrix'),('Common Holdings','common_holdings'),('Asset Master','asset_master'),('Network Metrics','network_metrics'),('System Metrics','system_metrics'),('Sector Matrix','sector_matrix'),('Community Matrix','community_matrix'),('Sector Summary','sector_summary'),('Scenario Catalog','scenario_catalog'),('Entity Drivers','scenario_entity_drivers'),('Market Drivers','scenario_market_drivers'),('Stress Summary','stress_summary'),('Contagion Rounds','contagion_rounds'),('Fire Sale Snapshots','fire_sale_results'),('Stress Sector Detail','stress_sector_detail'),('MC Correlation','mc_correlation'),('MC Summary','mc_summary'),('MC Entity','mc_entity'),('Conditional Defaults','conditional_defaults'),('Cascade Distribution','cascade_distribution'),('MC Quantiles','mc_quantiles'),('Intervention Grid','intervention_grid'),('Intervention Best','intervention_best'),('Diversification Grid','diversification_grid'),('Bankruptcy Extension','bankruptcy_extension')]
for n,f in mapping:tab(n,f)
for i,n in enumerate(['Interbank Claims','Corporate Claims','Sovereign Claims','Investment Claims','Derivative Claims','Repo Claims','Guarantee Claims','Wholesale Claims']):tab(n,'matrix_'+str(i))
tab('Stress Severe Detail','',read('stress_entity_detail').query("scenario_id=='S42'"))
tab('Stress Funding Detail','',read('stress_entity_detail').query("scenario_id=='S41'"))
tab('MC Sample','',read('mc_paths').head(150))
add('Score Weights',['Metric','Weight','Definition'],[['Nominal debt strength',.25,'min-max'],['Nominal creditor strength',.2,'min-max'],['Directed betweenness',.2,'min-max'],['Weighted PageRank',.15,'min-max'],['Weighted eigenvector',.10,'min-max'],['Creditor HHI',.10,'min-max']])
add('START.HERE',['Topic','Instructions'],[['Scope','80 fictional entities, SCU bn, single stress horizon.'],['Live case','Dashboard C6: integer 1–44. Active Market reads stored terminal prices for the selected case.'],['Live clearing','24 non-circular rounds, conditional on stored price; residual checked. Do not edit raw network without rerunning Python.'],['Snapshots','Blue data precomputed Python. Changing selector does not rerun graph, fire-sale or stochastic outputs.'],['Full detail','See stress_entity_detail, mc_paths and mc_default_flags CSV for full datasets.'],['Loss definition','Direct + incremental market and bankruptcy costs. Internal credit losses are transfers, not summed into economic loss.'],['Validation','See validation workbook and full validation_cases.csv.']])
assert 45<=len(spec)<=55,len(spec)
(P/'code/workbook_spec.json').write_text(json.dumps(spec,allow_nan=False))
v=pd.read_csv(V/'validation_cases.csv');s=pd.concat([a.sample(min(len(a),max(20,int(2200*len(a)/len(v)))),random_state=59) for _,a in v.groupby('group')])
(P/'code/validation_spec.json').write_text(json.dumps(s.iloc[:,:6].values.tolist()))
print('sheets',len(spec),'validation sample',len(s),'last payment',last)
