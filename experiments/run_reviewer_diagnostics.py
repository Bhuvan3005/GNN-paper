"""NEW diagnostic reruns for missing historical artifacts, not exact historical reproductions.
Fixed tau=.15; matched inner splits and initialization. Save all fold results and mappings.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from scipy.stats import t as tdist,binomtest
from statsmodels.stats.multitest import multipletests
from pipeline import load_data,run_gcn_cv,GCNConfig,TrainConfig
from conv_variants import ConvConfig,run_conv_cv,count_params
from run_external_stats import delong_roc_test

OUT=Path('results/new_reviewer_diagnostics'); OUT.mkdir(parents=True,exist_ok=True)
SEEDS=[42,7,123]; METRICS=['F1','ROC-AUC','MCC']

def cv(X,y,topology='corr_mst',tau=.15,operator=None):
    rows=[];probs=[]
    for seed in SEEDS:
        if operator is None:
            _,f,p,d,t=run_gcn_cv(X,y,GCNConfig(),TrainConfig(),topology=topology,threshold=tau,seed=seed,return_oof=True)
        else:
            _,f,p,d,t=run_conv_cv(X,y,ConvConfig(conv=operator),TrainConfig(),seed=seed,return_oof=True)
        rows.extend(dict(seed=seed,fold=i,**r) for i,r in enumerate(f))
        probs.extend(dict(seed=seed,patient_index=i,true=int(a),prob=float(b),decision=int(c)) for i,(a,b,c) in enumerate(zip(t,p,d)))
    return pd.DataFrame(rows),pd.DataFrame(probs)

def corrected(a,b,label,metrics=METRICS):
    a = a.set_index(['seed', 'fold'], verify_integrity=True).sort_index()
    b = b.set_index(['seed', 'fold'], verify_integrity=True).sort_index()
    if not a.index.equals(b.index):
        raise ValueError('Paired comparisons require matching seed and fold keys')
    rows=[]
    for metric in metrics:
        d=a[metric]-b[metric];n=len(d);mu=d.mean();se=d.std(ddof=1)*np.sqrt(1/n+.25);t=mu/se if se else (0 if mu==0 else np.sign(mu)*np.inf);q=tdist.ppf(.975,n-1)
        rows.append(dict(comparison=label,metric=metric,mean_diff=mu,corrected_se=se,t=t,df=n-1,p=2*tdist.sf(abs(t),n-1),ci_low=mu-q*se,ci_high=mu+q*se))
    return rows

def save_tests(rows,name):
    d=pd.DataFrame(rows);d['holm_p']=multipletests(d.p,method='holm')[1];d.to_csv(OUT/name,index=False)

def main():
    torch.set_num_threads(1);X,y=load_data();cache={};preds={}
    for topo,tau in [('corr_mst',.15),('corr_only',.15),('corr_only',.20),('corr_mst',.20),('knn2',.15),('knn3',.15),('knn4',.15),('mixed_mst',.15),('mixed_only',.15),('none',.15),('random',.15),('fully_connected',.15)]:
        name=f'{topo}:{tau:.2f}';print('new diagnostic',name,flush=True);cache[name],preds[name]=cv(X,y,topo,tau)
    pd.concat([z.assign(configuration=k) for k,z in cache.items()]).to_csv(OUT/'topology_fold_metrics.csv',index=False)
    pd.concat([z.assign(configuration=k) for k,z in preds.items()]).to_csv(OUT/'topology_predictions.csv',index=False)
    base=cache['corr_mst:0.15']; corr=cache['corr_only:0.15']; m=base.merge(corr,on=['seed','fold'],suffixes=('_mst','_corr'));m.to_csv(OUT/'matched_mst_metrics.csv',index=False)
    for name,anchor,comparators in [('tau','corr_only:0.15',['corr_mst:0.15','corr_only:0.20','corr_mst:0.20']),('knn','corr_mst:0.15',['corr_only:0.15','knn2:0.15','knn3:0.15','knn4:0.15']),('mixed','corr_mst:0.15',['mixed_mst:0.15','mixed_only:0.15']),('topology','corr_mst:0.15',['none:0.15','random:0.15','fully_connected:0.15'])]:
        save_tests([r for c in comparators for r in corrected(cache[anchor],cache[c],anchor+' vs '+c)],f'{name}_corrected_tests.csv')
    # New operator-level inference with paired fold scores and one seed-averaged vector per method.
    opfold={};opp={};oprows=[]
    for name in ['gcn','gat','sage','gin']:
        print('new operator',name,flush=True);opfold[name],opp[name]=cv(X,y,operator=name)
        opfold[name]['operator']=name;opp[name]['operator']=name
        oprows.append(dict(operator=name,params=count_params(ConvConfig(conv=name)),**{m:opfold[name][m].mean() for m in METRICS}))
    pd.concat(opfold.values()).to_csv(OUT/'operator_fold_metrics.csv',index=False);pd.concat(opp.values()).to_csv(OUT/'operator_predictions.csv',index=False);pd.DataFrame(oprows).to_csv(OUT/'operator_summary.csv',index=False)
    save_tests([r for op in ['gat','sage','gin'] for r in corrected(opfold['gcn'],opfold[op],f'gcn vs {op}')],'operator_corrected_tests.csv')
    rows=[]
    for op in ['gat','sage','gin']:
        a=opp['gcn'].groupby('patient_index').agg(true=('true','first'),prob=('prob','mean'));b=opp[op].groupby('patient_index').agg(true=('true','first'),prob=('prob','mean'));assert a.index.equals(b.index) and np.array_equal(a.true,b.true)
        ag,ab,p=delong_roc_test(a.true.to_numpy(),a.prob.to_numpy(),b.prob.to_numpy());ac=(a.prob>=.5)==a.true;bc=(b.prob>=.5)==b.true;x=int((~ac&bc).sum());y1=int((ac&~bc).sum());rows.append(dict(comparator=op,delta_auc=ag-ab,delong_p=p,b=x,c=y1,mcnemar_p=binomtest(x,x+y1).pvalue if x+y1 else 1.))
    z=pd.DataFrame(rows)
    for k in ['delong_p','mcnemar_p']:z[k+'_holm']=multipletests(z[k],method='holm')[1]
    z.to_csv(OUT/'operator_secondary_prediction_tests.csv',index=False)
    run_recoding(X, y, base)

def run_recoding(X, y, base):
    # Fresh deterministic recoding maps, not the unavailable original five draws.
    rng=np.random.default_rng(20261211);mappings=[];folds=[];ps=[];stats=[]
    for arm,cols in [('four_codes',['cp','restecg','slope','thal']),('three_nominal',['cp','restecg','thal'])]:
        group=[]
        for j in range(1,6):
            x=X.copy()
            for col in cols:
                levels=np.sort(X[col].unique());perm=rng.permutation(levels);mapping=dict(zip(levels,perm));x[col]=x[col].map(mapping)
                mappings.extend(dict(arm=arm,permutation=j,feature=col,original=float(u),new=float(v)) for u,v in mapping.items())
            print('new recoding',arm,j,flush=True);a,b=cv(x,y);group.append(a);folds.append(a.assign(arm=arm,permutation=j));ps.append(b.assign(arm=arm,permutation=j))
        mean=pd.concat(group).groupby(['seed','fold'],as_index=False)[METRICS].mean();stats.extend(corrected(base,mean,arm,['F1']))
    pd.DataFrame(mappings).to_csv(OUT/'recoding_maps.csv',index=False);pd.concat(folds).to_csv(OUT/'recoding_fold_metrics.csv',index=False);pd.concat(ps).to_csv(OUT/'recoding_predictions.csv',index=False);save_tests(stats,'recoding_corrected_tests.csv')
    (OUT/'metadata.json').write_text(json.dumps(dict(status='NEW_DIAGNOSTICS_NOT_EXACT_HISTORICAL',tau=.15,seeds=SEEDS,permutation_rng=20261211,notes='Fixed tau diagnostic; no claim of independent nested validation or exact reproduction of historical values.'),indent=2))
if __name__=='__main__':main()
