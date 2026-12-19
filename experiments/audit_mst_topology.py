"""Reconstruct S49 and binary ordered edge lists from saved inner-training splits.
No training or test outcomes are used; canonical full-data graph is descriptive only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
NUMERIC = ['age','trestbps','chol','thalach','oldpeak']

def main():
    X = pd.read_csv(ROOT/'Heart_disease_cleveland_new.csv')[FEATURES]
    splits = pd.read_csv(ROOT/'results/nested_pyg/split_membership.csv')
    out = ROOT/'results/mst_audit'; out.mkdir(parents=True,exist_ok=True)
    rows, ordered, sweep = [], [], []
    def graph_pair(frame, tau):
        frame = frame.copy()
        frame[NUMERIC] = MinMaxScaler().fit_transform(frame[NUMERIC])
        corr = frame.corr().to_numpy()
        base = nx.Graph(); base.add_nodes_from(range(len(FEATURES)))
        complete = nx.Graph()
        for i in range(len(FEATURES)):
            for j in range(i+1,len(FEATURES)):
                complete.add_edge(i,j,weight=1-abs(corr[i,j]))
                if abs(corr[i,j])>=tau: base.add_edge(i,j)
        aug=base.copy()
        for u,v in nx.minimum_spanning_tree(complete).edges():
            if not aug.has_edge(u,v): aug.add_edge(u,v)
        return base,aug,corr
    def directed(g):
        e=list(g.edges()); return e+[(v,u) for u,v in e]
    groups=[('full','full',X)]
    for (seed,fold), g in splits.groupby(['seed','fold']):
        assert g.patient_index.nunique()==len(X) and len(g)==len(X)
        tr=g.loc[g.partition=='train','patient_index'].to_numpy()
        groups.append((seed,fold,X.iloc[tr]))
    for seed,fold,frame in groups:
        for tau in [.05,.10,.15,.20,.25,.30,.40]:
            a,b,corr=graph_pair(frame,tau)
            row=dict(seed=seed,fold=fold,n_train=len(frame),corr_edges=a.number_of_edges(),corr_mst_edges=b.number_of_edges(),corr_components=nx.number_connected_components(a),mst_components=nx.number_connected_components(b),added_edges=b.number_of_edges()-a.number_of_edges(),ordered_edges_equal=directed(a)==directed(b))
            sweep.append(dict(tau=tau,**row))
            if tau!=.15: continue
            if seed!='full': rows.append(row)
            for arm,graph in [('Corr-only',a),('Corr+MST',b)]:
                for k,(u,v) in enumerate(directed(graph)):
                    ordered.append(dict(seed=seed,fold=fold,arm=arm,order=k,source=u,target=v,source_feature=FEATURES[u],target_feature=FEATURES[v],message_weight=1,abs_pearson=abs(corr[u,v])))
    assert len(rows)==15
    pd.DataFrame(rows).to_csv(out/'MST_fold_audit.csv',index=False)
    pd.DataFrame(ordered).to_csv(out/'MST_ordered_edge_audit.csv',index=False)
    pd.DataFrame(sweep).to_csv(out/'MST_threshold_sweep.csv',index=False)
    y=pd.read_csv(ROOT/'Heart_disease_cleveland_new.csv')['target']
    X.corrwith(y).rename('point_biserial_correlation').rename_axis('feature').reset_index().to_csv(out/'target_associations.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__': main()
