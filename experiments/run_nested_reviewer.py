"""New reviewer experiments, using exactly the primary outer/inner partitions.
Not a reproduction of missing historical results. Run after run_nested_selection.py.
"""
from pathlib import Path
import sys, json, time, platform, argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from scipy.stats import t as tdist
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from pipeline import (load_data, FEATURES, NUMERIC_COLS, CATEGORICAL_COLS, Data,
                      GCN, GCNConfig, TrainConfig, build_edge_index, make_graphs,
                      train_model, set_seed, best_threshold, predict_probs, metrics_from)

GRID=[.05,.10,.15,.20,.30]; SEEDS=[42,7,123]
METRICS=['Accuracy','Precision','Recall','F1','ROC-AUC','MCC','Specificity']
ROOT=Path(__file__).resolve().parents[1]

class NodeEncoder:
    """13 nodes, one continuous channel and feature-specific categorical channels.
    Vocabulary fitted on training rows only, with an explicit unseen-level channel.
    """
    def __init__(self, train):
        self.channels={}; self.levels={}; self.width=1
        for f in CATEGORICAL_COLS:
            levels=sorted(train[f].unique().tolist()); self.levels[f]=levels
            self.channels[f]={v:self.width+i for i,v in enumerate(levels)}
            self.width+=len(levels)+1
    def transform(self,X):
        a=np.zeros((len(X),len(FEATURES),self.width),dtype=np.float32)
        for j,f in enumerate(FEATURES):
            if f in NUMERIC_COLS:a[:,j,0]=X[f].to_numpy()
            else:
                m=self.channels[f]; unknown=min(m.values())+len(m)
                a[np.arange(len(X)),j,[m.get(v,unknown) for v in X[f]]]=1
        return a
    def graphs(self,X,y,ei):
        return [Data(x=torch.tensor(a),edge_index=ei,y=torch.tensor([float(b)],dtype=torch.float32)) for a,b in zip(self.transform(X),y)]


def corrected(a,b,label,metrics=METRICS):
    a=a.set_index(['seed','fold']).sort_index();b=b.set_index(['seed','fold']).sort_index()
    if not a.index.is_unique or not a.index.equals(b.index) or len(a)!=15:raise ValueError('expected 15 paired folds')
    rows=[]
    for m in metrics:
        d=(a[m]-b[m]).to_numpy(); n=len(d); mu=d.mean(); se=d.std(ddof=1)*np.sqrt(1/n+.25)
        t=mu/se if se else (0. if mu==0 else np.copysign(np.inf,mu)); q=tdist.ppf(.975,n-1)
        rows.append(dict(comparison=label,metric=m,mean_diff=mu,corrected_se=se,t=t,df=n-1,p=2*tdist.sf(abs(t),n-1),ci_low=mu-q*se,ci_high=mu+q*se))
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('suite',choices=['mst','operators','inductive','recoding','encoding']);args=ap.parse_args()
    import os
    if os.getenv('RDT_DENSE_BACKEND')=='1':raise RuntimeError('Reviewer suite requires original PyG backend')
    torch.set_num_threads(1)
    X,y=load_data(str(ROOT/'Heart_disease_cleveland_new.csv'))
    src=ROOT/'results/nested_pyg'; splits=pd.read_csv(src/'split_membership.csv')
    original=pd.read_csv(src/'fold_metrics.csv'); base=original[original.model=='Nested RDT-GCN'].copy()
    base_pred=pd.read_csv(src/'oof_predictions.csv',float_precision='round_trip');base_pred=base_pred[base_pred.model=='Nested RDT-GCN']
    out=ROOT/'results'/('reviewer_nested_'+args.suite);out.mkdir(parents=True,exist_ok=True)
    rows=[]; predictions=[]; candidates=[]; timings=[]; mst=[]; edges=[]; maps=[]; param=[];checks=[]
    # Global seeded bijections use the known category vocabulary of the supplied dataset.
    # No outcomes, selection or fitted preprocessing are used to draw the permutations.
    recoded={};rng=np.random.default_rng(20261211)
    if args.suite=='recoding':
        for arm,cols in [('four_codes',['cp','restecg','slope','thal']),('three_nominal',['cp','restecg','thal'])]:
            for j in range(1,6):
                z=X.copy(); name=f'{arm}_{j}'
                for c in cols:
                    lv=np.sort(X[c].unique()); mp=dict(zip(lv,rng.permutation(lv)));z[c]=z[c].map(mp)
                    maps.extend(dict(model=name,feature=c,old=float(a),new=float(b)) for a,b in mp.items())
                recoded[name]=z
        pd.DataFrame(maps).to_csv(out/'recoding_maps.csv',index=False)
    def flush():
        for n,r in [('fold_metrics',rows),('oof_predictions',predictions),('candidate_validation',candidates),('patient_timings',timings),('matched_mst',mst),('ordered_edges',edges),('parameter_counts',param),('checks',checks)]:
            if r:pd.DataFrame(r).to_csv(out/(n+'.csv'),index=False)
    for (seed,fold),s in splits.groupby(['seed','fold'],sort=False):
        seed,fold=int(seed),int(fold)
        tr,va,te=[s.loc[s.partition==p,'patient_index'].to_numpy(dtype=int) for p in ['train','validation','test']]
        assert len(set(tr)|set(va)|set(te))==len(X)==len(tr)+len(va)+len(te)
        yt,yv,ye=[y.iloc[i] for i in [tr,va,te]]
        expected=base[(base.seed==seed)&(base.fold==fold)].iloc[0]
        selected_tau=float(expected.tau)
        def fit_candidates(name,Z=X,topology='corr_mst',operator='gcn',encoding='scalar',grid=GRID):
            raw=[Z.iloc[i].copy() for i in [tr,va,te]]; scaler=MinMaxScaler().fit(raw[0][NUMERIC_COLS])
            def scale(z):
                z=z.copy();z[NUMERIC_COLS]=scaler.transform(z[NUMERIC_COLS]);return z
            a,b,c=[scale(z) for z in raw]; enc=NodeEncoder(a) if encoding=='onehot' else None
            graph=enc.graphs if enc else make_graphs
            trained={}
            for tau in grid:
                ei,_=build_edge_index(a,topology,tau,seed+fold)
                set_seed(seed+fold)
                if operator=='gcn':model=GCN(GCNConfig(),in_channels=enc.width if enc else 1)
                else:
                    from conv_variants import ConvGNN,ConvConfig
                    model=ConvGNN(ConvConfig(conv=operator))
                model=train_model(model,graph(a,yt,ei),graph(b,yv,ei),TrainConfig())
                p,t=predict_probs(model,graph(b,yv,ei)); threshold=best_threshold(p,t)
                f=f1_score(t,p>=threshold,zero_division=0);auc=roc_auc_score(t,p)
                trained[tau]=(model,ei,threshold,f,auc)
                candidates.append(dict(model=name,seed=seed,fold=fold,tau=tau,validation_F1=f,validation_AUC=auc,threshold=threshold,edges=ei.shape[1]//2))
            best=max(grid,key=lambda t:(trained[t][3],trained[t][4],-t))
            def evaluate(tau,label):
                model,ei,thr,_,_=trained[tau]
                def fn(z):return predict_probs(model,graph(scale(z),pd.Series(np.zeros(len(z))),ei))[0]
                p=fn(raw[2]);d=(p>=thr).astype(int)
                record(label,p,thr,tau)
                param.append(dict(model=label,seed=seed,fold=fold,parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
                return p,thr,ei,fn
            return best,evaluate,raw
        def record(name,p,thr,tau=None,k=None):
            d=(p>=thr).astype(int);rows.append(dict(model=name,seed=seed,fold=fold,tau=tau,k=k,threshold=thr,**metrics_from(ye,d,p)))
            predictions.extend(dict(model=name,seed=seed,fold=fold,patient_index=int(i),true=int(t),prob=float(v),decision=int(w),threshold=float(thr),tau=tau,k=k) for i,t,v,w in zip(te,ye,p,d))
        if args.suite=='mst':
            # Match the ordered edge list and initialization; fixed tau directly addresses original concern.
            # Also test both independently nested arms, and the primary-selected tau in both arms.
            a,ev1,_=fit_candidates('Corr+MST'); b,ev2,_=fit_candidates('Corr-only',topology='corr_only')
            for comparison,t1,t2 in [('fixed_015',.15,.15),('common_primary_tau',selected_tau,selected_tau),('independently_nested',a,b)]:
                p1,h1,e1,_=ev1(t1,'Corr+MST/'+comparison);p2,h2,e2,_=ev2(t2,'Corr-only/'+comparison)
                same=torch.equal(e1,e2); same_set=set(map(tuple,e1.T.tolist()))==set(map(tuple,e2.T.tolist()))
                mst.append(dict(seed=seed,fold=fold,comparison=comparison,tau_mst=t1,tau_corr=t2,edges_mst=e1.shape[1]//2,edges_corr=e2.shape[1]//2,ordered_equal=same,edge_set_equal=same_set,max_probability_difference=float(np.max(np.abs(p1-p2))),identical_decisions=bool(np.array_equal(p1>=h1,p2>=h2)),threshold_mst=h1,threshold_corr=h2))
                for arm,ei in [('Corr+MST',e1),('Corr-only',e2)]:
                    edges.extend(dict(seed=seed,fold=fold,comparison=comparison,arm=arm,order=k,source=i,target=j,weight=1) for k,(i,j) in enumerate(ei.T.tolist()))
        elif args.suite=='operators':
            for op in ['gcn','gat','sage','gin']:
                t,ev,_=fit_candidates(op,operator=op);ev(t,op)
        elif args.suite=='recoding':
            for name,Z in recoded.items():
                t,ev,_=fit_candidates(name,Z);ev(t,name)
        elif args.suite=='encoding':
            # Factorial comparison: scalar vs one-hot on the same association rule;
            # mixed-type association eliminates the separate code-order graph dependency.
            for topo in ['corr_mst','mixed_mst']:
                for enc in ['scalar','onehot']:
                    name=topo+'/'+enc;t,ev,_=fit_candidates(name,topology=topo,encoding=enc);ev(t,name)
        elif args.suite=='inductive':
            t,ev,raw=fit_candidates('Nested RDT-GCN');p,h,ei,gp=ev(t,'Nested RDT-GCN')
            bp=base_pred[(base_pred.seed==seed)&(base_pred.fold==fold)].set_index('patient_index').loc[te]
            checks.append(dict(seed=seed,fold=fold,check='nested rerun vs primary',same_tau=t==selected_tau,max_probability_difference=float(np.max(np.abs(p-bp.prob.to_numpy())))))
            sc=StandardScaler().fit(raw[0]);A,B,C=[sc.transform(z) for z in raw]
            # Select k on the same inner validation, then use the locked estimator and threshold.
            nb_candidates=[]
            for k in [5,10,15,20]:
                ref=NearestNeighbors(n_neighbors=k,algorithm='brute').fit(A)
                def feat(z,ref=ref):return np.concatenate([z,A[ref.kneighbors(z,return_distance=False)].mean(axis=1)],axis=1)
                own=np.concatenate([A,A[ref.kneighbors(return_distance=False)].mean(axis=1)],axis=1)
                clf=MLPClassifier(hidden_layer_sizes=(32,),max_iter=500,random_state=seed+fold).fit(own,yt)
                v=clf.predict_proba(feat(B))[:,1];thr=best_threshold(v,yv);f=f1_score(yv,v>=thr,zero_division=0);auc=roc_auc_score(yv,v)
                candidates.append(dict(model='Inductive mean-neighborhood',seed=seed,fold=fold,k=k,validation_F1=f,validation_AUC=auc,threshold=thr))
                nb_candidates.append((f,auc,-k,clf,feat,thr))
            _,_,negk,clf,feat,thr=max(nb_candidates,key=lambda z:z[:3]); nb=lambda z:clf.predict_proba(feat(sc.transform(z)))[:,1]
            funcs={'Nested RDT-GCN':(gp,h),'Inductive mean-neighborhood':(nb,thr)}
            for name,clf2 in [('Logistic Regression',LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)),('Random Forest',RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=1))]:
                clf2.fit(A,yt)
                def fn(z,clf2=clf2):return clf2.predict_proba(sc.transform(z))[:,1]
                funcs[name]=(fn,best_threshold(fn(raw[1]),yv))
            for name,(fn,thr) in funcs.items():
                batch=fn(raw[2]);
                if name!='Nested RDT-GCN':record(name,batch,thr,k=-negk if name=='Inductive mean-neighborhood' else None)
                # Timings include raw-row preprocessing and construction; same test rows, 5 warmups, 3 repeats.
                for _ in range(5):fn(raw[2].iloc[[0]])
                for j,i in enumerate(te):
                    sample=raw[2].iloc[[j]]
                    for repeat in range(3):
                        st=time.perf_counter_ns();v=float(fn(sample)[0]);ms=(time.perf_counter_ns()-st)/1e6
                        timings.append(dict(model=name,seed=seed,fold=fold,patient_index=int(i),repeat=repeat,latency_ms=ms,single_probability=v,batch_probability=float(batch[j]),absolute_difference=abs(v-batch[j])))
        flush();print(args.suite,seed,fold,'complete',flush=True)
    f=pd.DataFrame(rows);pr=pd.DataFrame(predictions);assert not pr.duplicated(['model','seed','patient_index']).any();assert f.groupby('model').size().eq(15).all()
    summary=f.groupby('model')[METRICS].agg(['mean',lambda z:z.std(ddof=0)]);summary.columns=[f'{a}_{"mean" if b=="mean" else "std"}' for a,b in summary.columns];summary.to_csv(out/'summary.csv')
    groups={m:g for m,g in f.groupby('model')};tests=[]
    if args.suite=='mst':
        for c in ['fixed_015','common_primary_tau','independently_nested']:tests+=corrected(groups['Corr+MST/'+c],groups['Corr-only/'+c],c)
    elif args.suite=='operators':
        for op in ['gat','sage','gin']:tests+=corrected(groups['gcn'],groups[op],'gcn - '+op)
    elif args.suite=='recoding':
        for arm in ['four_codes','three_nominal']:
            avg=f[f.model.str.startswith(arm)].groupby(['seed','fold'],as_index=False)[METRICS].mean();tests+=corrected(base,avg,'original - '+arm)
            avg.to_csv(out/(arm+'_per_fold_mean.csv'),index=False)
    elif args.suite=='encoding':
        for topo in ['corr_mst','mixed_mst']:tests+=corrected(groups[topo+'/onehot'],groups[topo+'/scalar'],topo+' onehot - scalar')
        tests+=corrected(groups['mixed_mst/onehot'],groups['corr_mst/onehot'],'onehot mixed - Pearson')
    elif args.suite=='inductive':
        for name in ['Inductive mean-neighborhood','Logistic Regression','Random Forest']:tests+=corrected(groups['Nested RDT-GCN'],groups[name],'nested GCN - '+name)
        t=pd.DataFrame(timings);t.groupby('model').latency_ms.agg(mean='mean',median='median',p95=lambda x:np.percentile(x,95)).to_csv(out/'latency_summary.csv')
        t.groupby('model').absolute_difference.max().to_csv(out/'single_batch_consistency.csv')
    if args.suite=='mst':
        audit=pd.DataFrame(mst); identical=audit[audit.ordered_equal]
        checks.append(dict(check='identical ordered graphs have identical probabilities and decisions',passed=bool((identical.max_probability_difference<=1e-7).all() and identical.identical_decisions.all()),n_identical=len(identical)))
        flush()
    tests=pd.DataFrame(tests);tests['holm_p']=multipletests(tests.p,method='holm')[1];tests.to_csv(out/'corrected_tests.csv',index=False)
    (out/'metadata.json').write_text(json.dumps(dict(status='NEW_EVIDENCE_NOT_HISTORICAL_REPRODUCTION',suite=args.suite,grid=GRID,seeds=SEEDS,selection='inner validation F1, AUC, smaller tau or k',inference='approximate corrected resampled t-test; Holm across all suite contrasts and seven metrics',recoding='five predetermined bijections per arm; per-fold average across draws; shared training/test partition; not independent draws',encoding='13 nodes; feature-specific training vocabulary one-hot and unknown channel; separate mixed association',inductive='mean of frozen training neighbors plus own features into MLP; k independently selected; excludes self in training; not historical architecture',latency='CPU wall-clock raw-row to probability, 5 warmups, three repeats per row, all held-out folds; machine-specific',platform=platform.platform(),torch_threads=torch.get_num_threads()),indent=2))
    print(summary.to_string(),flush=True)
if __name__=='__main__':main()
