"""Recompute external metrics from Cleveland-only preprocessing. Run from root.
Default original PyG; --baselines-only requires no PyG.
Outputs isolated from historical results. Source target thresholds per seed.
"""
import argparse, os, sys, json, platform
from pathlib import Path
import importlib.metadata as md
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef, brier_score_loss
p=argparse.ArgumentParser(); p.add_argument('--baselines-only',action='store_true'); a=p.parse_args()
os.environ.pop('RDT_DENSE_BACKEND',None)
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); os.chdir(Path(__file__).resolve().parents[1])
if not a.baselines_only:
    import torch; torch.set_num_threads(1)
    import pipeline as P
    from run_external import patch_pipeline_features
    from run_external_stats import delong_roc_test
F=['age','sex','cp','trestbps','restecg','thalach','exang','oldpeak']; C=['sex','cp','restecg','exang']; N=[x for x in F if x not in C]
RAW=['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','num']; files={'Hungarian':'hungarian','Switzerland':'switzerland','VA Long Beach':'va'}; seeds=[42,7,123,2024,5]; targets=[.80,.85,.90]
backend='baselines_only' if a.baselines_only else 'original_pyg'; out=Path('results/external_corrected_'+backend); out.mkdir(parents=True,exist_ok=True)
def load(n):
    d=pd.read_csv(f'data_external/processed.{n}.data',names=RAW,na_values='?'); d.loc[d.trestbps==0,'trestbps']=np.nan; d=d.loc[d[F].notna().all(axis=1)]; return d[F].copy(),(d.num>0).astype(int)
def threshold(v,y):
    return max(np.arange(.10,.70+1e-9,.01),key=lambda t:f1_score(y,v>=t,zero_division=0))
def target_threshold(v,y,t):
    # Highest threshold meeting the development sensitivity target.
    return float(max(x for x in np.unique(np.r_[0.,v]) if np.mean(v[np.asarray(y)==1]>=x)>=t))
def metrics(y,d,p):
    y=np.asarray(y); d=np.asarray(d); return dict(Accuracy=accuracy_score(y,d),Precision=precision_score(y,d,zero_division=0),Recall=recall_score(y,d),F1=f1_score(y,d,zero_division=0),AUC=roc_auc_score(y,p),MCC=matthews_corrcoef(y,d),Specificity=np.mean(d[y==0]==0))
def ece(y,p):
    y=np.asarray(y); p=np.asarray(p); idx=np.maximum(0,np.ceil(p*10).astype(int)-1); return sum(np.mean(idx==i)*abs(np.mean(y[idx==i])-np.mean(p[idx==i])) for i in range(10) if np.any(idx==i))
def nb(y,p,t):
    y=np.asarray(y); d=p>=t; return np.mean(d&(y==1))-np.mean(d&(y==0))*t/(1-t)
X,y=load('cleveland'); ext={k:load(v) for k,v in files.items()}; records=[]; rows=[]; valrows=[]; splits=[]; checks=[]
if not a.baselines_only: patch_pipeline_features(F,C)
for seed in seeds:
    tr,va=train_test_split(np.arange(len(X)),test_size=.15,stratify=y,random_state=seed); xt=X.iloc[tr].copy(); xv=X.iloc[va].copy(); yt=y.iloc[tr]; yv=y.iloc[va]; assert not set(tr)&set(va)
    for part,ix in [('train',tr),('validation',va)]: splits.extend(dict(seed=seed,partition=part,patient_index=int(X.index[i])) for i in ix)
    mm=MinMaxScaler().fit(xt[N]); xt[N]=mm.transform(xt[N]); xv[N]=mm.transform(xv[N]); ss=StandardScaler().fit(xt[F]); bt=ss.transform(xt[F]); bv=ss.transform(xv[F]); rawss=StandardScaler().fit(X.iloc[tr][F]); assert np.allclose(bt,rawss.transform(X.iloc[tr][F]),atol=1e-9)
    models={'Logistic Regression':LogisticRegression(max_iter=1000,class_weight='balanced',random_state=seed),'Random Forest':RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=seed,n_jobs=1)}
    for m in models.values(): m.fit(bt,yt)
    val={k:m.predict_proba(bv)[:,1] for k,m in models.items()}
    if not a.baselines_only:
        candidates=[]
        for tau in [.05,.10,.15,.20,.30]:
            ei,_=P.build_edge_index(xt,topology='corr_mst',threshold=tau,seed=seed); P.set_seed(seed); g=P.train_model(P.GCN(P.GCNConfig()),P.make_graphs(xt,yt,ei),P.make_graphs(xv,yv,ei),P.TrainConfig()); vp,_=P.predict_probs(g,P.make_graphs(xv,yv,ei)); th=threshold(vp,yv); candidates.append((f1_score(yv,vp>=th),roc_auc_score(yv,vp),-tau,g,ei,vp))
        _,_,neg_tau,g,ei,vp=max(candidates,key=lambda z:z[:3]); val['GCN (Ours)']=vp
    for model,v in val.items():
        th=threshold(v,yv); ts={t:target_threshold(v,yv,t) for t in targets}; valrows.append(dict(seed=seed,model=model,tau=-neg_tau if model=='GCN (Ours)' else None,f1_threshold=th,**{f'target_{t}':x for t,x in ts.items()}))
        for cohort,(xe,ye) in ext.items():
            xs=xe.copy(); xs[N]=mm.transform(xs[N]); be=ss.transform(xs[F]); assert np.allclose(be,rawss.transform(xe[F]),atol=1e-8)
            if model=='GCN (Ours)': prob,_=P.predict_probs(g,P.make_graphs(xs,ye,ei)); old=None
            else: prob=models[model].predict_proba(be)[:,1]; old=models[model].predict_proba(ss.transform(xe[F]))[:,1]
            for i,(index,label,pr) in enumerate(zip(xe.index,ye,prob)): records.append(dict(seed=seed,cohort=cohort,model=model,patient_index=int(index),true=int(label),prob=float(pr),old_bug_prob=float(old[i]) if old is not None else None,threshold=th,decision=int(pr>=th),**{f'decision_target_{t}':int(pr>=x) for t,x in ts.items()}))
            rows.append(dict(seed=seed,cohort=cohort,model=model,mode='corrected',**metrics(ye,prob>=th,prob),Brier=brier_score_loss(ye,prob),ECE=ece(ye,prob)))
            if old is not None: rows.append(dict(seed=seed,cohort=cohort,model=model,mode='old_bug_diagnostic',**metrics(ye,old>=th,old),Brier=brier_score_loss(ye,old),ECE=ece(ye,old)))
    print('completed seed',seed,flush=True)
    checks.append(dict(seed=seed,train_validation_disjoint=True,scaling_equivalent_to_raw_standardization=True))
r=pd.DataFrame(records); m=pd.DataFrame(rows); r.to_csv(out/'predictions.csv',index=False); m.to_csv(out/'per_seed_metrics.csv',index=False); pd.DataFrame(valrows).to_csv(out/'source_thresholds.csv',index=False); pd.DataFrame(splits).to_csv(out/'source_splits.csv',index=False); pd.DataFrame(checks).to_csv(out/'checks.csv',index=False)
summary=m.groupby(['cohort','model','mode']).agg({k:['mean','std'] for k in ['Accuracy','Precision','Recall','F1','AUC','MCC','Specificity','Brier','ECE']}); summary.columns=['_'.join(x) for x in summary.columns]; summary.to_csv(out/'summary.csv'); print(summary[['AUC_mean','Recall_mean','Specificity_mean','Brier_mean']].to_string())
ens=[]; dca=[]; operating=[]; paired=[]; rng=np.random.default_rng(42)
for cohort,cr in r.groupby('cohort'):
    ps=cr.pivot(index='patient_index',columns=['model','seed'],values='prob'); assert not ps.isna().any().any(); yy=cr.groupby('patient_index').true.first().loc[ps.index].to_numpy(); models=list(cr.model.unique()); probs={k:ps[k].mean(axis=1).to_numpy() for k in models}
    for k,pr in probs.items():
        ens.append(dict(cohort=cohort,model=k,n=len(yy),AUC=roc_auc_score(yy,pr),Brier=brier_score_loss(yy,pr),ECE=ece(yy,pr)))
        for t in np.arange(.05,.51,.05): dca.append(dict(cohort=cohort,model=k,threshold=round(t,2),net_benefit=nb(yy,pr,t),treat_all=nb(yy,np.ones_like(pr),t),treat_none=0))
    for (k,seed),z in cr.groupby(['model','seed']):
        for t in targets: operating.append(dict(cohort=cohort,model=k,seed=seed,source_target=t,**metrics(z.true,z[f'decision_target_{t}'],z.prob)))
    if 'GCN (Ours)' in probs:
        pos=np.flatnonzero(yy==1); neg=np.flatnonzero(yy==0)
        for k in models:
            if k=='GCN (Ours)': continue
            ag,ab,pv=delong_roc_test(yy,probs['GCN (Ours)'],probs[k]); dif=[]
            for b in range(2000):
                ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]; dif.append(roc_auc_score(yy[ix],probs['GCN (Ours)'][ix])-roc_auc_score(yy[ix],probs[k][ix]))
            lo,hi=np.quantile(dif,[.025,.975]); paired.append(dict(cohort=cohort,comparator=k,AUC_GCN=ag,AUC_baseline=ab,delta=ag-ab,delong_p=pv,bootstrap_low=lo,bootstrap_high=hi))
for name,items in [('ensemble_calibration',ens),('decision_curve',dca),('source_target_metrics',operating),('paired_auc',paired)]:
    if items: pd.DataFrame(items).to_csv(out/(name+'.csv'),index=False)
(out/'metadata.json').write_text(json.dumps(dict(backend=backend,python=platform.python_version(),seeds=seeds,versions={k:md.version(k) for k in ['numpy','pandas','scikit-learn']},preprocessing='Cleveland train MinMax on continuous then StandardScaler for all baseline columns; same transformations for validation and external',source_target='per-seed thresholds from Cleveland validation; external achieved sensitivity may differ',GCN_selection='Cleveland validation F1 then AUC then smallest tau' if not a.baselines_only else 'not run',bootstrap='conditional paired stratified patient bootstrap on ensemble predictions; pointwise intervals'),indent=2))
