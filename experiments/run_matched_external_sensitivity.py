"""Retrospective equal-sensitivity ROC analysis, NOT source-locked deployment.
Interpolated ROC at exactly the same sensitivity for all models; randomized
boundary ties yield that operating point in expectation. Also report the
attainable deterministic operating point and achieved sensitivity.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
MODELS=['GCN (Ours)','Logistic Regression','Random Forest']
TARGETS=[.80,.85,.90]
B=10000

def matched(y,p,target):
    y=np.asarray(y);p=np.asarray(p)
    npos=int((y==1).sum());nneg=int((y==0).sum())
    if not (0<target<=1 and npos and nneg and np.isfinite(p).all()):raise ValueError('invalid target, scores, or class counts')
    order=np.argsort(-p,kind='stable');s=p[order];v=y[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:])+1,len(s)]
    tp=np.cumsum(v==1)[ends-1];fp=np.cumsum(v==0)[ends-1]
    needed=target*npos;j=int(np.searchsorted(tp,needed,side='left'))
    a=int(tp[j-1]) if j else 0;b=int(fp[j-1]) if j else 0
    frac=(needed-a)/(int(tp[j])-a)
    fpr=(b+frac*(int(fp[j])-b))/nneg
    return dict(sensitivity=target,specificity=1-fpr,boundary_score=float(s[ends[j]-1]),boundary_inclusion_probability=float(frac),deterministic_sensitivity=float(tp[j]/npos),deterministic_specificity=float(1-fp[j]/nneg),n_positive=npos,n_negative=nneg)

def main():
    src=ROOT/'results/external_corrected_original_pyg/predictions.csv'
    df=pd.read_csv(src,float_precision='round_trip')
    assert not df.duplicated(['cohort','model','seed','patient_index']).any()
    assert df.groupby(['cohort','patient_index']).true.nunique().eq(1).all()
    assert df.groupby(['cohort','model','patient_index']).seed.nunique().eq(5).all()
    out=ROOT/'results/reviewer_matched_external_sensitivity';out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261211);rows=[];pairs=[]
    for cohort,g in df.groupby('cohort'):
        labels=g.groupby('patient_index').true.first().sort_index();y=labels.to_numpy()
        probs={}
        for m in MODELS:
            z=g[g.model==m].pivot(index='patient_index',columns='seed',values='prob').sort_index()
            assert z.index.equals(labels.index) and z.shape[1]==5 and not z.isna().any().any()
            probs[m]=z.mean(axis=1).to_numpy()
        pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
        inds=np.concatenate([rng.choice(pos,(B,len(pos)),replace=True),rng.choice(neg,(B,len(neg)),replace=True)],axis=1)
        for target in TARGETS:
            observed={m:matched(y,p,target) for m,p in probs.items()}
            boot={m:np.array([matched(y[i],p[i],target)['specificity'] for i in inds]) for m,p in probs.items()}
            for m,v in observed.items():
                lo,hi=np.quantile(boot[m],[.025,.975]);rows.append(dict(cohort=cohort,model=m,target=target,**v,ci_low=lo,ci_high=hi))
            for m in MODELS[1:]:
                delta=observed[MODELS[0]]['specificity']-observed[m]['specificity'];lo,hi=np.quantile(boot[MODELS[0]]-boot[m],[.025,.975]);pairs.append(dict(cohort=cohort,target=target,comparator=m,delta_specificity=delta,ci_low=lo,ci_high=hi,pointwise_excludes_zero=bool(lo>0 or hi<0)))
        print(cohort,'complete',flush=True)
    pd.DataFrame(rows).to_csv(out/'matched_operating_points.csv',index=False);pd.DataFrame(pairs).to_csv(out/'paired_specificity.csv',index=False)
    (out/'metadata.json').write_text(json.dumps(dict(status='RETROSPECTIVE_EXTERNAL_ROC_ANALYSIS_NOT_DEPLOYMENT',method='ROC interpolation across boundary score ties; exact expected sensitivity, not necessarily attainable by a deterministic threshold',source_model='five-seed averaged probabilities; no retraining',bootstrap='10000 paired stratified patient resamples; recompute boundary in every replicate',rng_seed=20261211,intervals='pointwise 95% percentile, not multiplicity-adjusted',limitation='external labels define these operating points; NOT Cleveland-only threshold selection. Keep existing source-locked operating-point results as the transport evaluation.'),indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
