#!/usr/bin/env python3
"""Fresh, isolated paper reproduction. Never use historical outputs as current inputs."""
from __future__ import annotations
import argparse, datetime, hashlib, importlib.metadata, json, os, platform, shutil, subprocess, sys, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PRIMARY=[('nested','run_nested_selection.py',[]),('mst','audit_mst_topology.py',['nested']),('external','audit_external_preprocessing.py',[]),('uncertainty','external_paired_uncertainty.py',['external']),('explanation','run_xai_corrected.py',[])]
REVIEWER=[
 ("reviewer_mst","run_nested_reviewer.py",["nested"],["mst"]),
 ("reviewer_operators","run_nested_reviewer.py",["nested"],["operators"]),
 ("reviewer_inductive_latency","run_nested_reviewer.py",["nested"],["inductive"]),
 ("reviewer_recoding","run_nested_reviewer.py",["nested"],["recoding"]),
 ("reviewer_encoding","run_nested_reviewer.py",["nested"],["encoding"]),
 ("reviewer_matched_external","run_matched_external_sensitivity.py",["external"],[]),
]
HISTORICAL=[
 ('dataset','run_dataset_summary.py',[]),('graphstats','run_graphstats.py',[]),('main_fixed','run_main.py',[]),('ablation','run_ablation.py',[]),('sensitivity','run_sensitivity.py',[]),('mst_fixed','run_mst_activation_test.py',[]),('knn','run_knn_topology.py',[]),('mixed','run_mixed_association.py',[]),('rank','probe_representation.py',[]),('identity','run_node_identity.py',[]),('identity_sweep','run_node_identity_sweep.py',[]),('topology','run_topology_significance.py',[]),('operator_original','run_conv_comparison.py',[]),('patient','run_patient_comparison.py',[]),('external_fixed','run_external.py',[]),('patient_external','run_patient_external.py',['external_fixed','patient']),('mst_transport','run_mst_transport.py',[]),('mst_trend','run_mst_trend.py',['mst_transport']),('mst_external_activation','check_mst_activation_ext.py',[]),('deployment_original','run_deployment.py',[]),('reviewer_diagnostics','run_reviewer_diagnostics.py',[]),('new_inductive','run_inductive_benchmark.py',[]),
]
EXTRAS=[('external_stats_fixed','run_external_stats.py',[]),('external_bootstrap_fixed','run_external_bootstrap.py',[]),('pooled_robustness','check_pooled_robustness.py',[]),('node_identity_external','run_node_identity_external.py',[]),('graph_gap','run_graph_gap_bootstrap.py',[]),('learnable','run_learnable_graph.py',[]),('learnable_stats','run_learnable_stats.py',[]),('synthetic_data','make_synthetic.py',[]),('synthetic','run_synthetic_claims.py',['synthetic_data']),('xai_original','run_xai.py',[])]
PACKAGES=['torch','torch-geometric','captum','numpy','pandas','scipy','scikit-learn','statsmodels','networkx','xgboost','lightgbm','matplotlib','seaborn']

def preflight():
    hashes=json.loads((ROOT/'reference/data_sha256.json').read_text()); bad=[]
    for name,expected in hashes.items():
        p=ROOT/name
        if not p.is_file():bad.append('missing input: '+name)
        elif hashlib.sha256(p.read_bytes()).hexdigest()!=expected:bad.append('input SHA256 mismatch: '+name)
    versions={}
    for name in PACKAGES:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:bad.append('missing dependency: '+name)
    if not bad:
        p=subprocess.run([sys.executable,'-c','import torch, torch_geometric, captum, numpy, pandas, scipy, sklearn, statsmodels, networkx, xgboost, lightgbm, matplotlib, seaborn; from torch_geometric.nn import GCNConv; from torch_geometric.explain import GNNExplainer; print(torch.__version__,torch_geometric.__version__)'],capture_output=True,text=True)
        if p.returncode:bad.append('import test failed:\n'+p.stderr)
    print(json.dumps({'python':platform.python_version(),'versions':versions,'issues':bad},indent=2))
    return versions,bad

def populate(dst):
    dst.mkdir(parents=True,exist_ok=False)
    for name in ['pipeline.py','patient_graph.py','conv_variants.py','dense_gcn_backend.py','_fastauc.py','Heart_disease_cleveland_new.csv']:
        shutil.copy2(ROOT/name,dst/name)
    for name in ['experiments','data_external']:
        shutil.copytree(ROOT/name,dst/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (dst/'results').mkdir();(dst/'figures').mkdir()

def run_stage(stage,work,logs,records,env):
    name,script,deps,*rest=stage; args=rest[0] if rest else []
    if any(records.get(d,{}).get('status')!='PASS' for d in deps):
        records[name]={'status':'BLOCKED','script':script,'dependencies':deps};return
    log=logs/(name+'.log');start=datetime.datetime.now(datetime.timezone.utc)
    print(f'\n=== {name}: {script} ===',flush=True)
    try:
        with log.open('w',encoding='utf8') as out:
            p=subprocess.Popen([sys.executable,'-u',str(work/'experiments'/script),*args],cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
            for line in p.stdout:
                out.write(line);out.flush()
                encoding = sys.stdout.encoding or 'utf8'
                print(line.encode(encoding, errors='backslashreplace').decode(encoding), end='', flush=True)
            code=p.wait()
    except Exception as e:
        code=1;log.write_text(str(e))
    records[name]={'status':'PASS' if code==0 else 'FAIL','returncode':code,'script':script,'args':args,'seconds':(datetime.datetime.now(datetime.timezone.utc)-start).total_seconds(),'log':str(log)}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--scope',choices=['all','primary','reviewer'],default='all');ap.add_argument('--extras',action='store_true',help='also run older exploratory scripts not needed by the current paper');ap.add_argument('--check-only',action='store_true');ap.add_argument('--plan',action='store_true');ap.add_argument('--run-id',help='new folder name (existing runs are never overwritten)');a=ap.parse_args()
    old=HISTORICAL+(EXTRAS if a.extras else []) if a.scope=='all' else []
    reviewer=REVIEWER if a.scope in ('all','reviewer') else []
    if a.plan:
        for title,stages in [('CURRENT',PRIMARY),('NEW NESTED REVIEWER TESTS',reviewer),('HISTORICAL/NEW DIAGNOSTICS',old)]:
            print(title);[print(' ',s[0],s[1], *(s[3] if len(s)>3 else []), 'after '+','.join(s[2]) if s[2] else '') for s in stages]
        return 0
    versions,bad=preflight()
    if bad:return 2
    if a.check_only:return 0
    run_id=a.run_id or datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if not run_id.replace('-','').replace('_','').isalnum():ap.error('run-id must be alphanumeric with optional hyphens or underscores')
    run=ROOT/'runs'/run_id;run.mkdir(parents=True,exist_ok=False);logs=run/'logs';logs.mkdir();primary=run/'primary';populate(primary)
    env=os.environ.copy();env.pop('RDT_DENSE_BACKEND',None);env.update({'PYTHONHASHSEED':'0','PYTHONUTF8':'1','MPLBACKEND':'Agg','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
    # Preserve reference code behaviour; threads and software versions may affect exact results.
    (run/'environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),packages=versions,scope=a.scope,extras=a.extras,inputs=json.loads((ROOT/'reference/data_sha256.json').read_text()),source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*ROOT.glob('*.py'),*(ROOT/'experiments').glob('*.py'),*(ROOT/'tools').glob('*.py')]}),indent=2))
    records={}
    def save(): (run/'stage_status.json').write_text(json.dumps(records,indent=2))
    for st in PRIMARY:run_stage(st,primary,logs,records,env);save()
    for st in reviewer:run_stage(st,primary,logs,records,env);save()
    hist=None
    if old:
        hist=run/'historical';populate(hist)
        for st in old:run_stage(st,hist,logs,records,env);save()
    from tools.audit_results import audit
    code=audit(primary/'results',run/'report',hist/'results' if hist else None)
    if reviewer:
        from tools.reviewer_report import make_report
        try:make_report(primary/'results',run/'report',records)
        except Exception as e:records['reviewer_report']={'status':'FAIL','detail':str(e)};save();code=1
    from tools.make_current_figures import make
    try:make(primary/'results',run/'report'/'figures')
    except Exception as e:records['figures']={'status':'FAIL','detail':str(e)};save();code=1
    print('\nReport:',run/'report'/'REPORT.md','\nRun status:',run/'stage_status.json')
    # Preserve the entire run locally; one small export for return/upload, no model checkpoints.
    with zipfile.ZipFile(run/'return_for_review.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in ['environment.json','stage_status.json']:
            z.write(run/name,name)
        for folder in [run/'report',run/'logs',primary/'results',*([hist/'results'] if hist else [])]:
            for f in sorted(folder.rglob('*')):
                if f.is_file() and f.suffix.lower() in {'.csv','.json','.md','.log','.png','.npz','.txt'}:
                    z.write(f,f.relative_to(run))
    print('Return archive:',run/'return_for_review.zip')
    return 1 if code or any(r['status']!='PASS' for r in records.values()) else 0
if __name__=='__main__':raise SystemExit(main())
