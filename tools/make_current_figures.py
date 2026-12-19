"""Regenerate current ROC/PR, achieved operating points, calibration and decision curves."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score

def make(results,out):
    r,out=Path(results),Path(out);out.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(r/'nested_pyg/oof_predictions.csv',float_precision='round_trip');p=p[(p.seed==42)&(~p.model.str.contains('diagnostic'))]
    f,ax=plt.subplots(1,2,figsize=(12,5))
    for m,g in p.groupby('model'):
        a,b,_=roc_curve(g.true,g.prob);ax[0].plot(a,b,label=f'{m} ({roc_auc_score(g.true,g.prob):.3f})');pr,re,_=precision_recall_curve(g.true,g.prob);ax[1].plot(re,pr,label=m)
    ax[0].plot([0,1],[0,1],'k--',alpha=.4);ax[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Seed-42 ROC');ax[1].set(xlabel='Recall',ylabel='Precision',title='Seed-42 precision–recall')
    for a in ax:a.legend(fontsize=7);a.grid(alpha=.2)
    f.tight_layout();f.savefig(out/'main_fig4_roc_pr.png',dpi=180);plt.close(f)
    op=pd.read_csv(r/'external_paired_uncertainty/operating_points.csv');f,axes=plt.subplots(1,3,figsize=(13,4))
    for a,(c,g) in zip(axes,op.groupby('cohort')):
        for m,z in g.groupby('model'):
            w=z.pivot(index='source_target',columns='metric',values='value').sort_index();a.plot(w.sensitivity,w.specificity,'o-',label=m)
            for t,row in w.iterrows():a.annotate(str(t),(row.sensitivity,row.specificity),fontsize=7)
        a.set(xlabel='Achieved sensitivity',ylabel='Achieved specificity',title=c,xlim=(0,1.05),ylim=(0,1.05));a.grid(alpha=.2)
    axes[-1].legend(fontsize=7);f.tight_layout();f.savefig(out/'main_fig5_operating_points.png',dpi=180);plt.close(f)
    e=pd.read_csv(r/'external_corrected_original_pyg/ensemble_calibration.csv');f,axes=plt.subplots(1,2,figsize=(11,5))
    for a,k in zip(axes,['AUC','Brier']): e.pivot(index='cohort',columns='model',values=k).plot.bar(ax=a,rot=0);a.set(ylabel=k,title=k,ylim=(0,1 if k=='AUC' else .5));a.legend(fontsize=7)
    f.tight_layout();f.savefig(out/'main_fig6_external.png',dpi=180);plt.close(f)
    nb=pd.read_csv(r/'external_paired_uncertainty/decision_curve_intervals.csv');f,axes=plt.subplots(1,3,figsize=(14,4))
    for a,(c,g) in zip(axes,nb.groupby('cohort')):
        for m,z in g.groupby('model'):a.plot(z.threshold,z.net_benefit,label=m)
        z=g.drop_duplicates('threshold').sort_values('threshold');a.plot(z.threshold,z.treat_all,'k--',label='Treat all');a.axhline(0,color='gray',ls=':',label='Treat none');a.set(xlabel='Threshold',ylabel='Net benefit',title=c);a.grid(alpha=.2)
    axes[-1].legend(fontsize=7);f.tight_layout();f.savefig(out/'supp_figS11_decision_curves.png',dpi=180);plt.close(f)
    import shutil
    shutil.copy2(r/'xai_corrected/xai_deletion_insertion.png',out/'supp_figS12_deletion_insertion.png')
