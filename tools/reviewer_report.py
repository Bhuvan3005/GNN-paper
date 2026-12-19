"""Summarize newly generated reviewer tests; never substitute for old paper cells."""
from pathlib import Path
import pandas as pd

ITEMS=[('1','Matched Corr-only / Corr+MST','reviewer_mst','reviewer_nested_mst',['matched_mst.csv','corrected_tests.csv','ordered_edges.csv']),('3','Nested convolution operator contrasts','reviewer_operators','reviewer_nested_operators',['summary.csv','corrected_tests.csv']),('4','Nested inductive comparator','reviewer_inductive_latency','reviewer_nested_inductive',['summary.csv','corrected_tests.csv']),('4','Nested single-patient CPU timing','reviewer_inductive_latency','reviewer_nested_inductive',['latency_summary.csv','single_batch_consistency.csv']),('6','Nested categorical-code permutations','reviewer_recoding','reviewer_nested_recoding',['recoding_maps.csv','corrected_tests.csv']),('6','One-hot / scalar encoding comparison','reviewer_encoding','reviewer_nested_encoding',['summary.csv','corrected_tests.csv']),('5','Retrospective equal-sensitivity ROC comparison','reviewer_matched_external','reviewer_matched_external_sensitivity',['matched_operating_points.csv','paired_specificity.csv'])]

def make_report(results,report,records):
    results,report=Path(results),Path(report);report.mkdir(exist_ok=True,parents=True)
    rows=[]
    for concern,experiment,stage,folder,files in ITEMS:
        missing=[n for n in files if not (results/folder/n).is_file()]
        status=records.get(stage,{}).get('status','NOT_RUN');status='INCOMPLETE' if status=='PASS' and missing else status
        rows.append(dict(concern=concern,experiment=experiment,stage=stage,status=status,output_directory=folder,expected_files='; '.join(files),missing='; '.join(missing)))
    frame=pd.DataFrame(rows);frame.to_csv(report/'reviewer_test_status.csv',index=False)
    text=['# New reviewer experiments','These are newly specified analyses, not exact reproductions of missing historical artifacts. Do not replace paper values automatically.','', '| Concern | Experiment | Status |','|---|---|---|']
    text += [f'| {r["concern"]} | {r["experiment"]} | {r["status"]} |' for r in rows]
    text+=['','The equal-sensitivity ROC test uses external outcomes retrospectively. It is not a source-locked clinical operating point. Exact expected sensitivity is obtained using interpolation across ties. The existing Cleveland-selected operating-point comparison remains separate.','', 'A successful stage indicates execution and output availability, not proof of reviewer satisfaction. Inspect the corrected tests, fold predictions, split membership and timing records.']
    (report/'REVIEWER_TESTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    if any(r['status']!='PASS' for r in rows):raise RuntimeError('One or more reviewer stages incomplete; see reviewer_test_status.csv')
