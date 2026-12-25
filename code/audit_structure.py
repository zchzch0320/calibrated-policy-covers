"""Verify final data, numerical certificates, and timing."""
import csv
import re
import hashlib
import json
from pathlib import Path
import numpy as np
from acmg_experiments.mixture_baselines import frequency_weights,empirical_objective

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/current'
OUTPUT=ROOT/'derived/current'
OUTPUT.mkdir(parents=True,exist_ok=True)


def rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def main():
    result=dict(status='complete',lp_certificates=0,accounted_rows=0,
                pce_empirical_threshold={m:dict(passed=0,total=0) for m in ['lp','greedy','event_max','event_subset','equal']})
    for family in ['public','pce','unknown']:
        grouped={}
        for r in rows(DATA/family/'all_results.csv'):
            group=(int(r['H'] if family=='pce' else r['M']),int(r['seed']))
            grouped.setdefault(group,[]).append(r)
            if family!='unknown':
                assert 0<=float(r['output_completion_seconds'])<=float(r['fit_seconds'])
        for path in sorted((DATA/family).glob('case_*.json')):
            record=json.loads(path.read_text());cal=record['calibration']
            if family!='unknown':
                for stage in cal['calibration_stages']:
                    if 'frequencies' not in stage:continue
                    d=np.asarray(stage['frequencies']);w=np.asarray(stage['weights'])
                    assert np.allclose(d[::2]+d[1::2],1)
                    assert np.isclose(w.sum(),1) and np.min(w)>=-1e-12
                    slack=stage['t']*d.max(axis=1)-d@w-2*cal['calibration_beta']
                    assert np.max(slack)<1e-7
                    assert stage['t']>=7/(10*cal['effective_size'])-1e-7
                    result['lp_certificates']+=1
                    if family=='pce':
                        for method,counts in result['pce_empirical_threshold'].items():
                            candidate=w if method=='lp' else frequency_weights(d,method,cal['calibration_beta'])
                            score=empirical_objective(d,candidate,cal['calibration_beta'])
                            counts['passed']+=int(score>=7/(10*cal['effective_size'])-1e-7)
                            counts['total']+=1
            dimension,seed=map(int,re.findall(r'(?:[HM]|seed)(\d+)',path.stem))
            for r in grouped[dimension,seed]:
                method=r['method'];overhead=0.
                if family=='public':
                    overhead=cal['calibration_seconds'] if method=='lp' else 0.
                elif family=='pce':
                    if method!='uniform_actions':overhead+=record['pce']['pce_seconds']
                    if method not in ['equal','uniform_actions']:
                        overhead+=cal['calibration_collection_seconds']+record['diagnostics'][method]['optimization_seconds']
                elif method in record['methods']:
                    overhead=cal['collection_seconds']+record['methods'][method]['optimization_seconds']
                assert abs(float(r['total_seconds'])-float(r['fit_seconds'])-overhead)<1e-7
                assert int(r['total_episodes'])==int(r['fit_episodes'])+int(r['calibration_episodes'])+int(r.get('provider_episodes',0))
                result['accounted_rows']+=1
    assert result['accounted_rows']==2016
    manifest=json.loads((DATA/'paper_input_sha256.json').read_text())
    for name,digest in manifest.items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest
    result['raw_files_hash_verified']=len(manifest)
    (OUTPUT/'audit_complete_cost.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
