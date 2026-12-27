"""Read-only audit of distributed workbook caches and CSV outputs."""
from pathlib import Path
import pandas as pd,numpy as np,openpyxl,json,re
from collections import Counter
root=Path(__file__).resolve().parents[1]
d=root/'data';v=root/'validation'
def read(n):return pd.read_csv(d/(n+'.csv'))
w=openpyxl.load_workbook(root/'model/CONTAGIX_Financial_Model.xlsx',read_only=True,data_only=True)
f=openpyxl.load_workbook(root/'model/CONTAGIX_Financial_Model.xlsx',read_only=True,data_only=False)
assert len(w.sheetnames)==50
formula_count=sum(c.data_type=='f' for s in f for row in s for c in row)
err=[(s.title,c.coordinate,c.value) for s in w for row in s for c in row if c.data_type=='e'];assert not err,err
assert all(row[5]=='PASS' for row in w['Live Checks'].iter_rows(min_row=6,max_row=85,min_col=2,max_col=7,values_only=True))
a=read('stress_entity_detail').query("scenario_id=='S00'").set_index('entity_id')
cols={1:'clearing_payment',2:'recovery_rate',3:'internal_received',4:'payment_shortfall',5:'external_payment_shortfall',6:'internal_credit_loss',7:'signed_equity',8:'capital_ratio',9:'capital_shortfall',11:'default',12:'initial_direct_loss',13:'liquidity_gap',14:'sale_fraction',15:'sale_proceeds',16:'liquidity_demand',18:'fire_sale_loss'}
diffs=[]
for row in w['Live Financials'].iter_rows(min_row=6,max_row=85,min_col=2,max_col=20,values_only=True):
 for i,k in cols.items():diffs.append(abs(float(row[i])-float(a.loc[row[0],k])))
assert max(diffs)<1e-6,max(diffs)
p=read('stress_summary');mc=read('mc_paths');t=pd.read_csv(v/'validation_cases.csv')
assert len(read('institution_master'))==80 and len(read('exposure_edges'))==720 and len(p)==44 and len(mc)==30000
assert len(t)==18112 and t.status.eq('PASS').all()
assert (abs(t.actual-t.expected)<=t.tolerance+1e-10).all()
vwb=openpyxl.load_workbook(v/'CONTAGIX_Validation.xlsx',read_only=True,data_only=True)
assert not [(s.title,c.coordinate) for s in vwb for row in s for c in row if c.data_type=='e']
print('50 worksheets; '+str(formula_count)+' formula cells; no cached error cells.')
print('80 live balance/clearing/reconciliation rows PASS; '+str(len(diffs))+' cached financial output comparisons vs base CSV; max absolute difference '+str(max(diffs)))
print('80 institutions, 720 edges, 44 scenarios, 30,000 MC paths; 18,112 CSV validation cases PASS.')
print('Validation workbook summary:',list(vwb['Summary'].iter_rows(min_row=6,max_row=8,min_col=2,max_col=3,values_only=True)))
