"""Conditional paired stratified patient bootstrap; no fitting or external threshold tuning."""
from pathlib import Path
import numpy as np,pandas as pd,json
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'results/external_corrected_original_pyg'; out=ROOT/'results/external_paired_uncertainty';out.mkdir(parents=True,exist_ok=True)
r=pd.read_csv(src/'predictions.csv'); th=pd.read_csv(src/'source_thresholds.csv'); B=10000; rng=np.random.default_rng(20261207)
models=['GCN (Ours)','Logistic Regression','Random Forest']; targets=[.8,.85,.9]; pts=np.arange(1,11)/20
assert not r.duplicated(['cohort','model','seed','patient_index']).any()
assert r.groupby(['cohort','patient_index']).true.nunique().eq(1).all()
assert r.groupby(['cohort','model','patient_index']).seed.nunique().eq(5).all()
q=r.merge(th,on=['seed','model'],validate='many_to_one'); assert len(q)==len(r)
for t in targets: assert np.array_equal(q[f'decision_target_{t}'],(q.prob>=q[f'target_{t}']).astype(int))
assert np.array_equal(q.decision,(q.prob>=q.f1_threshold).astype(int))
rows=[]; op=[]; nb=[]; risk=[]; patients=[]
def interval(a):return np.quantile(a,[.025,.975])
def add(cohort,kind,target,metric,comp,v,boot):
 lo,hi=interval(boot);rows.append(dict(cohort=cohort,analysis=kind,target=target,metric=metric,comparator=comp,delta=v,ci_low=lo,ci_high=hi,pointwise_excludes_zero=bool(lo>0 or hi<0)))
for c,g in r.groupby('cohort'):
 y=g.groupby('patient_index').true.first().sort_index().to_numpy(); n=len(y); pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0); p=len(pos)/n
 ip=rng.choice(pos,(B,len(pos)),replace=True);ineg=rng.choice(neg,(B,len(neg)),replace=True)
 probs={}; decisions={}
 for m in models:
  z=g[g.model==m]; a=z.pivot(index='patient_index',columns='seed',values='prob').sort_index(); probs[m]=a.mean(axis=1).to_numpy(); assert len(a)==n
  # Empirical seed spread, not a calibrated individual risk confidence interval.
  spread=np.quantile(a.to_numpy(),.975,axis=1)-np.quantile(a.to_numpy(),.025,axis=1)
  risk.append(dict(cohort=c,model=m,n=n,mean_seed_range_width=spread.mean(),median_seed_range_width=np.median(spread)))
  for t in targets:
   d=z.pivot(index='patient_index',columns='seed',values=f'decision_target_{t}').sort_index().to_numpy(); decisions[m,t]=(d.sum(axis=1)>=3).astype(int)
  for i,idx in enumerate(a.index): patients.append(dict(cohort=c,model=m,patient_index=idx,true=y[i],prob=probs[m][i],**{f'decision_target_{t}':decisions[m,t][i] for t in targets}))
 for t in targets:
  est={}; boots={}
  for m in models:
   d=decisions[m,t]; est[m]=[d[pos].mean(),1-d[neg].mean()]; boots[m]=[d[ip].mean(1),1-d[ineg].mean(1)]
   for j,metric in enumerate(['sensitivity','specificity']):
    lo,hi=interval(boots[m][j]); op.append(dict(cohort=c,model=m,source_target=t,metric=metric,value=est[m][j],ci_low=lo,ci_high=hi,n_positive=len(pos),n_negative=len(neg)))
  for m in models[1:]:
   for j,metric in enumerate(['sensitivity','specificity']):add(c,'source_target',t,metric,m,est[models[0]][j]-est[m][j],boots[models[0]][j]-boots[m][j])
 for t in pts:
  w=t/(1-t); est={};boots={}
  for m in models:
   d=probs[m]>=t;est[m]=p*d[pos].mean()-(1-p)*w*d[neg].mean();boots[m]=p*d[ip].mean(1)-(1-p)*w*d[ineg].mean(1)
   lo,hi=interval(boots[m]);nb.append(dict(cohort=c,model=m,threshold=t,net_benefit=est[m],ci_low=lo,ci_high=hi,treat_all=p-(1-p)*w,treat_none=0))
  for m in models[1:]:add(c,'decision_curve',t,'net_benefit',m,est[models[0]]-est[m],boots[models[0]]-boots[m])
  add(c,'decision_curve',t,'net_benefit','treat_all',est[models[0]]-(p-(1-p)*w),boots[models[0]]-(p-(1-p)*w))
for name,data in [('paired_differences',rows),('operating_points',op),('decision_curve_intervals',nb),('seed_spread',risk),('ensemble_predictions',patients)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
(out/'metadata.json').write_text(json.dumps(dict(replicates=B,random_seed=20261207,method='paired stratified patient percentile bootstrap; prevalence fixed; conditional on five fitted models',operating_rule='majority of five source-selected binary decisions',decision_curve_rule='mean five probabilities',intervals='pointwise 95%, no multiplicity adjustment',limitations='does not propagate training or source threshold uncertainty; seed spread not individual confidence interval'),indent=2))
print(pd.DataFrame(rows).groupby(['analysis','metric','comparator']).pointwise_excludes_zero.agg(['sum','count']))
print(pd.DataFrame(op).query('source_target==0.85').pivot(index=['cohort','model'],columns='metric',values='value').round(4))
print(pd.DataFrame(rows).query('pointwise_excludes_zero and comparator != "treat_all"').groupby(['analysis','metric']).delta.agg(['count','min','max']))
