"""Compare rerun result tables with immutable reference summaries and paper cells.
Never copies reference values into generated results. A missing result is not a pass.
"""
from __future__ import annotations
import argparse, csv, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, binomtest, t as tdist
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef, brier_score_loss
from statsmodels.stats.multitest import multipletests

ROOT=Path(__file__).resolve().parents[1]
KEYS={
 'nested_pyg/candidate_validation.csv':['seed','fold','tau'],
 'nested_pyg/corrected_tests.csv':['comparator','metric'],
 'nested_pyg/fold_metrics.csv':['model','seed','fold'],
 'nested_pyg/mcnemar_secondary.csv':['comparator','seed'],
 'nested_pyg/pooled_metrics.csv':['model','seed'],
 'nested_pyg/summary.csv':['model'],
 'external_corrected_original_pyg/checks.csv':['seed'],
 'external_corrected_original_pyg/decision_curve.csv':['cohort','model','threshold'],
 'external_corrected_original_pyg/ensemble_calibration.csv':['cohort','model'],
 'external_corrected_original_pyg/paired_auc.csv':['cohort','comparator'],
 'external_corrected_original_pyg/per_seed_metrics.csv':['seed','cohort','model','mode'],
 'external_corrected_original_pyg/source_target_metrics.csv':['cohort','model','seed','source_target'],
 'external_corrected_original_pyg/source_thresholds.csv':['seed','model'],
 'external_corrected_original_pyg/summary.csv':['cohort','model','mode'],
 'external_paired_uncertainty/decision_curve_intervals.csv':['cohort','model','threshold'],
 'external_paired_uncertainty/operating_points.csv':['cohort','model','source_target','metric'],
 'external_paired_uncertainty/paired_differences.csv':['cohort','analysis','target','metric','comparator'],
 'external_paired_uncertainty/seed_spread.csv':['cohort','model'],
 'xai_corrected/candidate_validation.csv':['tau'],
 'xai_corrected/table_xai_agreement.csv':['Method pair'],
 'xai_corrected/table_xai_metrics.csv':['Metric'],
 'mst_audit/MST_fold_audit.csv':['seed','fold'],
}
METRICS=['Accuracy','Precision','Recall','F1','ROC-AUC','MCC','Specificity']

def read(p): return pd.read_csv(p,float_precision='round_trip')
def metric(y,d,p):
    y,d,p=np.asarray(y),np.asarray(d),np.asarray(p)
    assert len(y)==len(d)==len(p) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    assert set(y)=={0,1} and set(d).issubset({0,1})
    return dict(zip(METRICS,[accuracy_score(y,d),precision_score(y,d,zero_division=0),recall_score(y,d),f1_score(y,d,zero_division=0),roc_auc_score(y,p),matthews_corrcoef(y,d),np.mean(d[y==0]==0)]))
def ece(y,p):
    y,p=np.asarray(y),np.asarray(p); i=np.maximum(0,np.ceil(p*10).astype(int)-1)
    return sum(np.mean(i==j)*abs(np.mean(y[i==j])-np.mean(p[i==j])) for j in range(10) if np.any(i==j))
def norm(x):
    if pd.isna(x): return '<NA>'
    if isinstance(x,(int,float,np.number)) and not isinstance(x,(bool,np.bool_)): return f'{x:.12g}'
    return str(x).strip()

def compare_frame(expected,actual,keys,name,output,tol=5e-5):
    """Compare cells by semantic keys, including missing/duplicate rows and columns."""
    if not all(k in expected and k in actual for k in keys):
        output.append(dict(table=name,key='',column='',expected='',actual='',delta='',status='MISSING_KEY')); return
    def index(df):
        d={}
        for row in df.to_dict('records'):
            k=tuple(norm(row[c]) for c in keys)
            if k in d: raise ValueError(f'{name}: duplicate key {k}')
            d[k]=row
        return d
    try: a,b=index(expected),index(actual)
    except ValueError as exc:
        output.append(dict(table=name,key='',column='',expected='',actual=str(exc),delta='',status='DUPLICATE_KEY'));return
    for k in sorted(set(a)|set(b)):
        s=' | '.join(k)
        if k not in a or k not in b:
            output.append(dict(table=name,key=s,column='',expected='present' if k in a else '',actual='present' if k in b else '',delta='',status='MISSING_ROW' if k not in b else 'EXTRA_ROW'));continue
        for c,v in a[k].items():
            if c in keys:continue
            if c not in b[k]:
                output.append(dict(table=name,key=s,column=c,expected=v,actual='',delta='',status='MISSING_COLUMN'));continue
            w=b[k][c]; delta=''
            if pd.isna(v) and pd.isna(w): ok=True
            elif isinstance(v,(int,float,np.number)) and not isinstance(v,(bool,np.bool_)) and isinstance(w,(int,float,np.number)) and not isinstance(w,(bool,np.bool_)):
                delta=float(w)-float(v); ok=math.isclose(float(v),float(w),rel_tol=0,abs_tol=tol)
            else:ok=norm(v)==norm(w)
            output.append(dict(table=name,key=s,column=c,expected=v,actual=w,delta=delta,status='MATCH' if ok else 'DIFF'))

def audit_raw(res:Path):
    """Independent checks from saved OOF predictions, external predictions and attribution rows."""
    checks=[]; derived={}
    def check(name,fn):
        try: fn(); checks.append({'check':name,'status':'PASS','detail':''})
        except FileNotFoundError as e:checks.append({'check':name,'status':'MISSING','detail':str(e)})
        except Exception as e:checks.append({'check':name,'status':'FAIL','detail':f'{type(e).__name__}: {e}'})
    def internal():
        d=res/'nested_pyg'; p=read(d/'oof_predictions.csv'); f=read(d/'fold_metrics.csv'); sp=read(d/'split_membership.csv'); c=read(d/'candidate_validation.csv')
        assert len(p)==7272 and len(f)==120 and len(c)==75 and len(sp)==4545
        assert not p.duplicated(['model','seed','patient_index']).any()
        assert np.array_equal(p.decision.to_numpy(),(p.prob>=p.threshold).astype(int).to_numpy())
        for (seed,fold),g in sp.groupby(['seed','fold']):
            assert len(g)==303 and g.patient_index.nunique()==303 and set(g.partition)=={'train','validation','test'}
            test=set(g.loc[g.partition=='test','patient_index'])
            for _,z in p[(p.seed==seed)&(p.fold==fold)].groupby('model'): assert set(z.patient_index)==test
        for (seed,fold),g in c.groupby(['seed','fold']):
            best=g.sort_values(['validation_F1','validation_AUC','tau'],ascending=[False,False,True]).iloc[0]
            r=f[(f.model=='Nested RDT-GCN')&(f.seed==seed)&(f.fold==fold)].iloc[0]
            assert abs(r.tau-best.tau)<1e-10 and abs(r.threshold-best.decision_threshold)<1e-10
        rows=[]; pooled=[]
        for (m,s,k),g in p.groupby(['model','seed','fold']):rows.append(dict(model=m,seed=s,fold=k,**metric(g.true,g.decision,g.prob)))
        for (m,s),g in p.groupby(['model','seed']):
            assert len(g)==303;pooled.append(dict(model=m,seed=s,**metric(g.true,g.decision,g.prob)))
        z=pd.DataFrame(rows); z2=z.merge(f,on=['model','seed','fold'],suffixes=('_new','_old'),validate='one_to_one')
        for k in METRICS: assert np.allclose(z2[k+'_new'],z2[k+'_old'],atol=1e-8,rtol=0),k
        sm=z.groupby('model')[METRICS].agg(['mean',lambda x:x.std(ddof=0)]);sm.columns=[f'{a}_{"mean" if b=="mean" else "std"}' for a,b in sm.columns];sm=sm.reset_index()
        derived['nested_pyg/summary.csv']=sm; derived['nested_pyg/pooled_metrics.csv']=pd.DataFrame(pooled)
        a=z[z.model=='Nested RDT-GCN'].set_index(['seed','fold']); stats=[]; mc=[]
        for m in sorted(set(z.model)-{'Nested RDT-GCN','Fixed tau=0.15 (diagnostic)'}):
            b=z[z.model==m].set_index(['seed','fold'])
            for k in METRICS:
                dif=a[k]-b[k]; n=len(dif); mu=dif.mean(); se=dif.std(ddof=1)*np.sqrt(1/n+.25); t=mu/se if se else (0 if mu==0 else np.sign(mu)*np.inf); q=tdist.ppf(.975,n-1)
                stats.append(dict(comparator=m,metric=k,mean_diff=mu,corrected_se=se,t=t,df=n-1,p=2*tdist.sf(abs(t),n-1),ci_low=mu-q*se,ci_high=mu+q*se))
            for s in (42,7,123):
                aa=p[(p.model=='Nested RDT-GCN')&(p.seed==s)].set_index('patient_index').sort_index();bb=p[(p.model==m)&(p.seed==s)].set_index('patient_index').sort_index();assert aa.index.equals(bb.index) and np.array_equal(aa.true,bb.true)
                ac=aa.decision==aa.true;bc=bb.decision==bb.true; x=int((~ac&bc).sum());y=int((ac&~bc).sum());mc.append(dict(comparator=m,seed=s,nested_wrong_baseline_right=x,nested_right_baseline_wrong=y,p=binomtest(x,x+y).pvalue if x+y else 1.))
        s=pd.DataFrame(stats);s['holm_p_per_metric']=s.groupby('metric').p.transform(lambda v:multipletests(v,method='holm')[1]);s['holm_p_all_42']=multipletests(s.p,method='holm')[1];derived['nested_pyg/corrected_tests.csv']=s
        m=pd.DataFrame(mc);m['holm_p_per_seed']=m.groupby('seed').p.transform(lambda v:multipletests(v,method='holm')[1]);derived['nested_pyg/mcnemar_secondary.csv']=m
    def external():
        d=res/'external_corrected_original_pyg';p=read(d/'predictions.csv');th=read(d/'source_thresholds.csv');sp=read(d/'source_splits.csv'); assert len(p)==8220 and len(th)==15 and len(sp)==1515
        assert not p.duplicated(['cohort','model','seed','patient_index']).any()
        for s,g in sp.groupby('seed'):assert len(g)==303 and g.patient_index.nunique()==303 and set(g.partition)=={'train','validation'}
        e=[]; ops=[]; dc=[]; spread=[]
        # Reproduce the saved stage's column ordering and pandas reduction exactly.
        wide={c:g.pivot(index='patient_index',columns=['model','seed'],values='prob') for c,g in p.groupby('cohort')}
        # The archived bootstrap stage uses pandas' default CSV parser (not round_trip).
        # Preserve that convention for paper reproduction; report precision sensitivity separately.
        boot_p=pd.read_csv(d/'predictions.csv')
        for (c,m),g in p.groupby(['cohort','model']):
            q=g.pivot(index='patient_index',columns='seed',values='prob').sort_index();assert q.shape[1]==5 and not q.isna().any().any()
            y=g.groupby('patient_index').true.first().loc[q.index].to_numpy(); assert g.groupby('patient_index').true.nunique().max()==1
            pr=wide[c][m].mean(axis=1).to_numpy();e.append(dict(cohort=c,model=m,n=len(y),AUC=roc_auc_score(y,pr),Brier=brier_score_loss(y,pr),ECE=ece(y,pr)))
            for target in (.8,.85,.9):
                for seed,z in g.groupby('seed'):
                    r=th[(th.seed==seed)&(th.model==m)].iloc[0]; assert np.array_equal((z.prob>=r[f'target_{target}']).astype(int),z[f'decision_target_{target}'])
                vote=g.pivot(index='patient_index',columns='seed',values=f'decision_target_{target}').loc[q.index].sum(axis=1).to_numpy()>=3
                for met,v in [('sensitivity',vote[y==1].mean()),('specificity',1-vote[y==0].mean())]:ops.append(dict(cohort=c,model=m,source_target=target,metric=met,value=v))
            b=boot_p[(boot_p.cohort==c)&(boot_p.model==m)].pivot(index='patient_index',columns='seed',values='prob').sort_index().mean(axis=1).to_numpy()
            for t in np.arange(1,11)/20:
                w=t/(1-t);pred=b>=t;dc.append(dict(cohort=c,model=m,threshold=t,net_benefit=np.mean(pred&(y==1))-w*np.mean(pred&(y==0)),treat_all=np.mean(y==1)-w*np.mean(y==0),treat_none=0))
            r=np.quantile(q.to_numpy(),.975,axis=1)-np.quantile(q.to_numpy(),.025,axis=1);spread.append(dict(cohort=c,model=m,n=len(y),mean_seed_range_width=r.mean(),median_seed_range_width=np.median(r)))
        derived['external_corrected_original_pyg/ensemble_calibration.csv']=pd.DataFrame(e);derived['external_paired_uncertainty/seed_spread.csv']=pd.DataFrame(spread)
        # Compare point estimates only; original bootstrap scripts regenerate intervals.
        for name,rows,keys in [('operating_points',ops,['cohort','model','source_target','metric']),('decision_curve_intervals',dc,['cohort','model','threshold'])]:
            a=pd.DataFrame(rows); b=read(res/'external_paired_uncertainty'/f'{name}.csv'); temp=[]; compare_frame(a,b,keys,name,temp,tol=1e-8);assert all(x['status']=='MATCH' for x in temp),f'{name}: point estimates differ'
    def xai():
        d=res/'xai_corrected';p=read(d/'patient_metrics.csv'); sp=read(d/'split_membership.csv'); assert len(p)==138 and p.patient_index.nunique()==46 and not p.duplicated(['patient_index','method']).any();assert sp.patient_index.nunique()==303 and set(p.patient_index)==set(sp.loc[sp.partition=='test','patient_index'])
        names=['GNNExplainer','Integrated Gradients','Saliency']; mm=read(d/'table_xai_metrics.csv').Metric.tolist()
        a=p.groupby('method')[mm].mean().T[names].round(4);a.index.name='Metric';derived['xai_corrected/table_xai_metrics.csv']=a.reset_index()
        cols=[c for c in p if c.startswith('attribution_')]; pairs=[]
        for i,m in enumerate(names):
            a=p[p.method==m].sort_values('patient_index')[cols].to_numpy()
            for n in names[i+1:]:
                b=p[p.method==n].sort_values('patient_index')[cols].to_numpy();j=[];r=[]
                for u,v in zip(a,b):
                    x=set(np.argsort(u)[-5:]);y=set(np.argsort(v)[-5:]);j.append(len(x&y)/len(x|y));r.append(spearmanr(u,v).correlation)
                pairs.append({'Method pair':f'{m} vs {n}','Top-k Jaccard':round(float(np.mean(j)),4),'Spearman rank corr':round(float(np.nanmean(r)),4)})
        derived['xai_corrected/table_xai_agreement.csv']=pd.DataFrame(pairs)
    for n,fn in [('internal prediction/split/selection integrity',internal),('external prediction and operating-point integrity',external),('XAI patient and attribution integrity',xai)]:check(n,fn)
    for name,a in derived.items():
        def fn(a=a,name=name):
            rows=[];compare_frame(a,read(res/name),KEYS[name],name,rows,tol=1e-8); assert all(r['status']=='MATCH' for r in rows),f'{sum(r["status"]!="MATCH" for r in rows)} derived cells differ'
        check('independent recomputation '+name,fn)
    return checks

def write_rows(path,rows,cols=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows and cols is None: return
    pd.DataFrame(rows,columns=cols).to_csv(path,index=False)

def audit(results,report,historical=None,tol=5e-5):
    results,report=Path(results),Path(report);report.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,keys in KEYS.items():
        a=ROOT/'reference/current'/name;b=results/name
        if not b.is_file():rows.append(dict(table=name,key='',column='',expected='file present',actual='',delta='',status='MISSING_FILE'));continue
        compare_frame(read(a),read(b),keys,name,rows,tol)
    write_rows(report/'current_cell_comparison.csv',rows)
    checks=audit_raw(results);write_rows(report/'integrity_checks.csv',checks)
    # Explicit manuscript transcription, independent of archived aggregate snapshots.
    paper=[]
    expected=read(ROOT/'reference/paper_cells.csv')
    for r in expected.to_dict('records'):
        f=results/r['file']; st='MISSING_FILE';v=None;delta=None
        if f.is_file():
            z=read(f); sel=json.loads(r['selector']);
            for k,val in sel.items():z=z[z[k].map(norm)==norm(val)]
            if len(z)==1 and r['column'] in z:
                v=float(z.iloc[0][r['column']]);delta=v-r['expected'];st='MATCH' if abs(delta)<=.5*10**(-int(r['decimals']))+1e-10 else 'DIFF'
            else:st='MISSING_OR_DUPLICATE_CELL'
        paper.append(dict(**r,actual=v,delta=delta,status=st))
    write_rows(report/'paper_value_comparison.csv',paper)
    old=[]
    if historical:
        for a in sorted((ROOT/'reference/historical').glob('*.csv')):
            b=Path(historical)/a.name
            if not b.is_file():old.append(dict(table=a.name,key='',column='',expected='file present',actual='',delta='',status='MISSING_FILE'));continue
            # Historical snapshots often predate the last revision: compare descriptive cells only, not evidence of exact paper reproduction.
            aa,bb=read(a),read(b); nkey=1
            while nkey<len(aa.columns) and aa.duplicated(list(aa.columns[:nkey])).any():nkey+=1
            compare_frame(aa,bb,list(aa.columns[:nkey]),a.name,old,tol)
        write_rows(report/'historical_snapshot_comparison.csv',old)
    cov=read(ROOT/'reference/paper_coverage.csv');cov.to_csv(report/'paper_coverage.csv',index=False)
    headlines=[]
    try:
        pa=read(results/'external_corrected_original_pyg/paired_auc.csv')
        h=multipletests(pa.delong_p,method='holm')[1]
        for (c,m),v in zip(zip(pa.cohort,pa.comparator),h): headlines.append(dict(metric=f'Holm external AUC: {c} / {m}',expected=1.,actual=v,status='MATCH' if abs(v-1.)<.0005 else 'DIFF'))
        d=read(results/'external_paired_uncertainty/decision_curve_intervals.csv');d=d[d.model=='GCN (Ours)']
        for c,expected_n in [('Hungarian',9),('Switzerland',0),('VA Long Beach',1)]:
            g=d[d.cohort==c];n=int((g.net_benefit>g.treat_all).sum());headlines.append(dict(metric=f'{c}: thresholds above treat-all',expected=expected_n,actual=n,status='MATCH' if n==expected_n else 'DIFF'))
        p=read(results/'external_paired_uncertainty/paired_differences.csv')
        for name,exp in [('source_target',(4,6,26)),('decision_curve',(2,23,35))]:
            g=p[(p.analysis==name)&(p.comparator!='treat_all')]; vals=[int((g.ci_low>0).sum()),int((g.ci_high<0).sum()),int(((g.ci_low<=0)&(g.ci_high>=0)).sum())]
            for k,e,v in zip(['GCN favoured','baseline favoured','includes zero'],exp,vals):headlines.append(dict(metric=f'{name}: {k}',expected=e,actual=v,status='MATCH' if e==v else 'DIFF'))
        f=read(results/'nested_pyg/fold_metrics.csv'); f=f[f.model=='Nested RDT-GCN']
        for tau,expected_n in zip([.05,.10,.15,.20,.30],[2,4,5,2,2]):
            n=int(np.isclose(f.tau,tau).sum());headlines.append(dict(metric=f'Nested tau={tau}',expected=expected_n,actual=n,status='MATCH' if n==expected_n else 'DIFF'))
    except (FileNotFoundError,ValueError,KeyError) as e:headlines.append(dict(metric='headline checks unavailable',expected='',actual=str(e),status='MISSING_FILE'))
    write_rows(report/'headline_checks.csv',headlines)
    counts=lambda rr:dict(pd.Series([r['status'] for r in rr],dtype='str').value_counts())
    status=dict(current_cells=counts(rows),paper_cells=counts(paper),headlines=counts(headlines),integrity=counts(checks),historical_snapshot_cells=counts(old))
    (report/'summary.json').write_text(json.dumps(status,indent=2,default=int)+'\n')
    lines=['# RDT-GCN rerun report','', 'Reference: previously supplied corrected output snapshots and explicit printed manuscript cells. Differences are reported, not replaced.','']
    for title,vals in status.items():lines.extend([f'## {title}', '', *[f'- {k}: {v}' for k,v in vals.items()], ''])
    lines+=['## Interpretation','- MATCH means within the stated numerical tolerance; not independent clinical validation.','- Historical snapshot comparisons are exploratory; older snapshots may not equal the revised paper.','- See paper_coverage.csv for every retained table and the analyses that lack exact generating artifacts.','- Do not claim full reproduction unless the actual missing artifacts have been resolved and all relevant results checked.']
    (report/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(status,indent=2,default=int))
    return 0 if all(r['status']=='MATCH' for r in rows+paper+headlines) and all(r['status']=='PASS' for r in checks) else 1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--report',type=Path,default=ROOT/'reports/audit');p.add_argument('--historical-results',type=Path);p.add_argument('--tolerance',type=float,default=5e-5);a=p.parse_args();raise SystemExit(audit(a.results,a.report,a.historical_results,a.tolerance))
