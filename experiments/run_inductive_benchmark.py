"""Fresh frozen-reference mean-neighborhood comparator and matched CPU timings.
This is a new explicitly specified comparator, NOT recovery of historical Table 4/S39 code.
"""
from pathlib import Path
import sys,json,time,platform
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from sklearn.preprocessing import MinMaxScaler,StandardScaler
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from pipeline import (load_data,NUMERIC_COLS,GCN,GCNConfig,TrainConfig,build_edge_index,make_graphs,train_model,set_seed,best_threshold,predict_probs,metrics_from)

OUT=Path('results/new_inductive_benchmark');OUT.mkdir(parents=True,exist_ok=True)

def main():
    torch.set_num_threads(1); X,y=load_data(); rows=[];records=[];times=[]; K=15
    for seed in [42,7,123]:
        for fold,(outer,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)):
            tr,va=train_test_split(outer,test_size=.15,stratify=y.iloc[outer],random_state=seed)
            raw=[X.iloc[i].copy() for i in [tr,va,test]];yt,yv,ye=[y.iloc[i] for i in [tr,va,test]]
            sc=StandardScaler().fit(raw[0]);A,B,C=[sc.transform(x) for x in raw]
            nn=NearestNeighbors(n_neighbors=K+1,algorithm='brute').fit(A)
            # Training queries exclude their own record; held-out queries access the training reference only.
            ids=nn.kneighbors(A,return_distance=False); neigh=np.array([a[a!=i][:K] for i,a in enumerate(ids)])
            def enrich(Z,idx=None):
                if idx is None:idx=nn.kneighbors(Z,n_neighbors=K,return_distance=False)
                return np.concatenate([Z,A[idx].mean(axis=1)],axis=1)
            nb=MLPClassifier(hidden_layer_sizes=(32,),max_iter=500,random_state=seed+fold).fit(enrich(A,neigh),yt)
            lr=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42).fit(A,yt)
            rf=RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=1).fit(A,yt)
            mm=MinMaxScaler().fit(raw[0][NUMERIC_COLS]); scaled=[]
            def minmax(Z):
                v=Z.copy();v[NUMERIC_COLS]=mm.transform(v[NUMERIC_COLS]);return v
            scaled=[minmax(x) for x in raw];ei,_=build_edge_index(scaled[0],'corr_mst',.15,seed+fold)
            set_seed(seed+fold);gcn=train_model(GCN(GCNConfig()),make_graphs(scaled[0],yt,ei),make_graphs(scaled[1],yv,ei),TrainConfig())
            def gp(Z):
                return predict_probs(gcn,make_graphs(minmax(Z),pd.Series(np.zeros(len(Z)),index=Z.index),ei))[0]
            funcs={'Inductive mean-neighborhood (new)':lambda Z:nb.predict_proba(enrich(sc.transform(Z)))[:,1], 'RDT-GCN (fixed tau)':gp,'Logistic Regression':lambda Z:lr.predict_proba(sc.transform(Z))[:,1],'Random Forest':lambda Z:rf.predict_proba(sc.transform(Z))[:,1]}
            for name,fn in funcs.items():
                th=best_threshold(fn(raw[1]),yv);p=fn(raw[2]);d=(p>=th).astype(int);rows.append(dict(model=name,seed=seed,fold=fold,threshold=th,**metrics_from(ye,d,p)))
                records.extend(dict(model=name,seed=seed,fold=fold,patient_index=int(i),true=int(a),prob=float(b),decision=int(c)) for i,a,b,c in zip(test,ye,p,d))
                if seed==42 and fold==0:
                    # All four methods: same 61 held-out records, 5 warmups, identical timing boundary.
                    for _ in range(5):fn(raw[2].iloc[[0]])
                    for j,i in enumerate(test):
                        q=raw[2].iloc[[j]];start=time.perf_counter_ns();single=float(fn(q)[0]);ms=(time.perf_counter_ns()-start)/1e6
                        times.append(dict(model=name,patient_index=int(i),latency_ms=ms,single_probability=single,batch_probability=float(p[j]),absolute_difference=abs(single-p[j])))
            print('completed new comparator',seed,fold,flush=True)
    f=pd.DataFrame(rows);f.to_csv(OUT/'fold_metrics.csv',index=False);pd.DataFrame(records).to_csv(OUT/'oof_predictions.csv',index=False)
    cols=['Accuracy','F1','ROC-AUC','MCC'];s=f.groupby('model')[cols].agg(['mean',lambda x:x.std(ddof=0)]);s.columns=[f'{a}_{"mean" if b=="mean" else "std"}' for a,b in s.columns];s.to_csv(OUT/'summary.csv')
    t=pd.DataFrame(times);t.to_csv(OUT/'patient_timings.csv',index=False);t.groupby('model').latency_ms.agg(mean='mean',median='median',p95=lambda x:np.percentile(x,95)).to_csv(OUT/'latency_summary.csv')
    (OUT/'metadata.json').write_text(json.dumps(dict(status='NEW_COMPARATOR_NOT_EXACT_HISTORICAL',k=K,model='MLP on own standardized values and mean of frozen training-neighbor standardized values',training_queries='self excluded',source_only=True,graph_model='fixed tau .15 diagnostic',timing='seed 42 fold 0; raw-row preprocessing and prediction included; five warmups; CPU',platform=platform.platform(),torch_threads=torch.get_num_threads()),indent=2))
if __name__=='__main__':main()
