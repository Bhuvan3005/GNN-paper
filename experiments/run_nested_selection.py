"""Run from repository root. Default: original PyG; RDT_DENSE_BACKEND=1: alternative dense implementation."""
import os,sys,json,platform,importlib.metadata as md
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.preprocessing import MinMaxScaler,StandardScaler
from sklearn.metrics import f1_score,roc_auc_score
from scipy.stats import t as tdist,binomtest
from statsmodels.stats.multitest import multipletests
from pipeline import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
torch.set_num_threads(1)
SEEDS=[42,7,123]; GRID=[.05,.10,.15,.20,.30]; OUT=Path('results/nested_dense' if os.getenv('RDT_DENSE_BACKEND')=='1' else 'results/nested_pyg'); OUT.mkdir(parents=True,exist_ok=True)
X,y=load_data(); keys=['Accuracy','Precision','Recall','F1','ROC-AUC','MCC','Specificity']; rows=[]; candidates=[]; preds=[]; splits=[]
def flush():
    for name,data in [('fold_metrics',rows),('candidate_validation',candidates),('oof_predictions',preds),('split_membership',splits)]: pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False)
def score(name,seed,fold,idx,prob,thr,tau=None):
    true=y.iloc[idx].to_numpy(); decision=(prob>=thr).astype(int); rows.append(dict(model=name,seed=seed,fold=fold,tau=tau,threshold=thr,**metrics_from(true,decision,prob)))
    preds.extend(dict(model=name,seed=seed,fold=fold,patient_index=int(i),true=int(t),prob=float(p),decision=int(d),threshold=thr,tau=tau) for i,t,p,d in zip(idx,true,prob,decision))
def partitions(seed):
    for fold,(outer,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)):
        tr,val=train_test_split(outer,test_size=.15,stratify=y.iloc[outer],random_state=seed)
        assert not (set(tr)&set(val) or set(tr)&set(test) or set(val)&set(test))
        yield fold,tr,val,test
if (OUT/'fold_metrics.csv').exists():
    rows=pd.read_csv(OUT/'fold_metrics.csv').to_dict('records'); candidates=pd.read_csv(OUT/'candidate_validation.csv').to_dict('records'); preds=pd.read_csv(OUT/'oof_predictions.csv').to_dict('records'); splits=pd.read_csv(OUT/'split_membership.csv').to_dict('records')
for seed in SEEDS:
    for fold,tr,val,test in partitions(seed):
        if any(r['model']=='Nested RDT-GCN' and r['seed']==seed and r['fold']==fold for r in rows): continue
        for part,idx in [('train',tr),('validation',val),('test',test)]: splits.extend(dict(seed=seed,fold=fold,partition=part,patient_index=int(i)) for i in idx)
        xt=X.iloc[tr].copy(); xv=X.iloc[val].copy(); sc=MinMaxScaler(); xt[NUMERIC_COLS]=sc.fit_transform(xt[NUMERIC_COLS]); xv[NUMERIC_COLS]=sc.transform(xv[NUMERIC_COLS]); trained={}
        for tau in GRID:
            ei,_=build_edge_index(xt,'corr_mst',tau,seed+fold); gtr=make_graphs(xt,y.iloc[tr],ei); gv=make_graphs(xv,y.iloc[val],ei)
            set_seed(seed+fold); model=train_model(GCN(GCNConfig()),gtr,gv,TrainConfig()); vp,vt=predict_probs(model,gv); thr=best_threshold(vp,vt); f=f1_score(vt,vp>=thr,zero_division=0); auc=roc_auc_score(vt,vp)
            trained[tau]=(model,ei,thr,f,auc); candidates.append(dict(seed=seed,fold=fold,tau=tau,validation_F1=f,validation_AUC=auc,decision_threshold=thr,edges=ei.shape[1]//2))
        selected=max(GRID,key=lambda t:(trained[t][3],trained[t][4],-t))
        xe=X.iloc[test].copy(); xe[NUMERIC_COLS]=sc.transform(xe[NUMERIC_COLS])
        for name,tau in [('Nested RDT-GCN',selected),('Fixed tau=0.15 (diagnostic)',.15)]:
            model,ei,thr,_,_=trained[tau]; p,_=predict_probs(model,make_graphs(xe,y.iloc[test],ei)); score(name,seed,fold,test,p,thr,tau)
        print(f'seed={seed} fold={fold} selected={selected:.2f} F1={rows[-2]["F1"]:.4f} AUC={rows[-2]["ROC-AUC"]:.4f}',flush=True); flush()
factories={
'Logistic Regression':lambda:LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42),
'Random Forest':lambda:RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=1),
'Gradient Boosting':lambda:GradientBoostingClassifier(n_estimators=200,random_state=42),
'MLP':lambda:MLPClassifier(hidden_layer_sizes=(64,32),max_iter=500,random_state=42),
'XGBoost':lambda:XGBClassifier(n_estimators=200,max_depth=3,learning_rate=.1,subsample=.8,colsample_bytree=.8,eval_metric='logloss',random_state=42,n_jobs=1,verbosity=0),
'LightGBM':lambda:LGBMClassifier(n_estimators=200,max_depth=-1,num_leaves=15,learning_rate=.1,subsample=.8,colsample_bytree=.8,random_state=42,n_jobs=1,verbosity=-1,min_child_samples=5)}
for name,fac in factories.items():
    for seed in SEEDS:
        for fold,tr,val,test in partitions(seed):
            if any(r["model"]==name and r["seed"]==seed and r["fold"]==fold for r in rows): continue
            sc=StandardScaler(); xt=sc.fit_transform(X.iloc[tr]); xv=sc.transform(X.iloc[val]); clf=fac(); clf.fit(xt,y.iloc[tr]); thr=best_threshold(clf.predict_proba(xv)[:,1],y.iloc[val]); prob=clf.predict_proba(sc.transform(X.iloc[test]))[:,1]; score(name,seed,fold,test,prob,thr)
    print('Baseline complete:',name,flush=True); flush()
f=pd.DataFrame(rows); p=pd.DataFrame(preds); summary=f.groupby('model',sort=False)[keys].agg(['mean',lambda x:x.std(ddof=0)]); summary.columns=[f'{a}_{"mean" if b=="mean" else "std"}' for a,b in summary.columns]; summary.to_csv(OUT/'summary.csv')
pooled=[]; mc=[]; stats=[]
for (name,seed),g in p.groupby(['model','seed']):
    assert len(g)==len(X) and g.patient_index.nunique()==len(X)
    pooled.append(dict(model=name,seed=seed,**metrics_from(g.true,g.decision,g.prob)))
for name in factories:
    a=f[f.model=='Nested RDT-GCN'].set_index(['seed','fold']); b=f[f.model==name].set_index(['seed','fold'])
    for metric in keys:
        d=(a[metric]-b[metric]).to_numpy(); n=len(d); sd=d.std(ddof=1); se=sd*np.sqrt(1/n+.25); mu=d.mean(); t=mu/se if se else (0 if mu==0 else np.sign(mu)*np.inf); pv=2*tdist.sf(abs(t),n-1); q=tdist.ppf(.975,n-1); stats.append(dict(comparator=name,metric=metric,mean_diff=mu,corrected_se=se,t=t,df=n-1,p=pv,ci_low=mu-q*se,ci_high=mu+q*se))
    for seed in SEEDS:
        a=p[(p.model=='Nested RDT-GCN')&(p.seed==seed)].set_index('patient_index').sort_index(); b=p[(p.model==name)&(p.seed==seed)].set_index('patient_index').sort_index(); assert a.index.equals(b.index) and np.array_equal(a.true,b.true); ac=a.decision==a.true; bc=b.decision==b.true; n01=int((~ac&bc).sum()); n10=int((ac&~bc).sum()); pv=binomtest(n01,n01+n10,.5).pvalue if n01+n10 else 1.; mc.append(dict(comparator=name,seed=seed,nested_wrong_baseline_right=n01,nested_right_baseline_wrong=n10,p=pv))
s=pd.DataFrame(stats); s['holm_p_per_metric']=s.groupby('metric').p.transform(lambda x:multipletests(x,method='holm')[1]); s['holm_p_all_42']=multipletests(s.p,method='holm')[1]; s.to_csv(OUT/'corrected_tests.csv',index=False)
m=pd.DataFrame(mc); m['holm_p_per_seed']=m.groupby('seed').p.transform(lambda x:multipletests(x,method='holm')[1]); m.to_csv(OUT/'mcnemar_secondary.csv',index=False); pd.DataFrame(pooled).to_csv(OUT/'pooled_metrics.csv',index=False)
meta={'backend':'dense_equation_fallback' if os.getenv('RDT_DENSE_BACKEND')=='1' else 'original_pyg','python':platform.python_version(),'versions':{x:md.version(x) for x in ['torch','numpy','pandas','scikit-learn','scipy','networkx','statsmodels','xgboost','lightgbm']},'grid':GRID,'seeds':SEEDS,'selection_rule':'inner F1, then AUC, then smallest tau','correction':'approximate Nadeau-Bengio ratio 0.25 based on outer partitions','mcnemar':'secondary exact binomial per seed; no training-overlap correction','loss':'unweighted BCEWithLogitsLoss (as implemented in supplied pipeline)','fixed_tau':'diagnostic only, previously selected on outer results'}
(OUT/'metadata.json').write_text(json.dumps(meta,indent=2)); print(summary.to_string(),flush=True)
