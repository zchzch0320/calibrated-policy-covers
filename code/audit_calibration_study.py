"""Audit full budget grids, shared buffers, and optional exact fitting replay."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from acmg_experiments.calibration_study import StudyGame,TaskView,fit_histograms,fitted_state
from acmg_experiments.coupled_lock import coupled_lock,TerminalCoordinateDecoder


def audit(root,replay=False):
    root=Path(root); protocol=json.loads((root/'protocol.json').read_text())
    total=0; numerical=0; fallbacks=0; provider_fallbacks=0; replayed=0; files={}
    for phase,expected_per_seed in [('scan',88),('reuse',42)]:
        completion=json.loads((root/phase/'completion.json').read_text())
        assert not completion['failures'], completion['failures']
        assert completion['source_hash']==protocol['source_hash']
        rows=list(csv.DictReader((root/phase/'all_results.csv').open(encoding='utf-8')))
        assert len(rows)==expected_per_seed*len(protocol['seeds'])
        keys=[tuple(r[k] for k in ['H','seed','method','n_cal','n_reference','allocation','task']) for r in rows]
        assert len(set(keys))==len(keys)
        for seed in protocol['seeds']:
            H=protocol['H']; key=f'H{H}_seed{seed}'
            cache=json.loads((root/'cache'/(key+'.json')).read_text())
            case=json.loads((root/phase/(key+'.json')).read_text())
            assert len(case['rows'])==expected_per_seed
            assert cache['source_hash']==case['source_hash']==protocol['source_hash']
            pc=int(cache['pce']['pce_episodes']); m=cache['calibration_members']
            with np.load(root/'cache'/(key+'.npz')) as raw:
                for name in raw.files: assert raw[name].shape[0]==max(protocol['calibration_counts'])
            buffers={}
            for vkey,detail in case['details'].items():
                path=root/phase/detail['histogram_file']
                with np.load(path) as archive:
                    arrays={name:archive[name] for name in archive.files}
                previous=None
                for name in sorted(arrays,key=lambda x:int(x[1:])):
                    array=arrays[name]; n=int(name[1:]); assert np.all(array>=0)
                    assert array.shape[0]==H-1 and np.all(array.sum(axis=(1,2,3))==n)
                    if previous is not None: assert np.all(array>=previous)
                    previous=array
                    buffers[vkey,n]=hashlib.sha256(array.tobytes()).hexdigest()
                if replay:
                    p=cache['p']; env=StudyGame(coupled_lock(H,seed),p,seed%p)
                    ds=[TerminalCoordinateDecoder(i,p,H,str(i)) for i in range(p)]
                    np.random.default_rng(seed+7700).shuffle(ds)
                    for name,stored in detail['diagnostics'].items():
                        n,task=name.split('_',1)
                        policies,_=fit_histograms(TaskView(env,task),ds,arrays['n'+n])
                        for actual,wanted in zip(fitted_state(policies),stored['predictors']):
                            assert actual['coordinate']==wanted['coordinate'],(vkey,name)
                            assert np.allclose(actual['heads'],wanted['heads'],atol=1e-8,rtol=1e-8),(vkey,name)
                        replayed+=1
            by_setting={}
            for r in case['rows']:
                cap=pc+64*m+2*(H-1)*r['n_reference']; assert r['budget']==cap
                provider=0 if r['method']=='uniform_actions' else pc
                calibration=r['n_cal']*m
                assert r['provider_episodes']==provider and r['calibration_episodes']==calibration
                if r['allocation']=='total_budget': n=(cap-provider-calibration)//(H-1)
                else: n=(cap-pc-128*m)//(H-1)
                assert r['n_fit_per_stage']==n and r['fit_episodes']==(H-1)*n
                assert r['total_episodes']==provider+calibration+(H-1)*n
                assert r['unused_episodes']==cap-r['total_episodes']>=0
                if r['allocation']=='total_budget': assert r['unused_episodes']<H-1
                assert abs(r['br_residual_sum']-r['br_plus_residual']-r['br_minus_residual'])<1e-10
                assert r['true_gap']<=r['certificate']+1e-8
                assert abs(r['total_seconds']-r['overhead_seconds']-r['collection_seconds']-r['all_task_fitting_seconds'])<1e-6
                vkey=f"{key}_{r['method']}_n{r['n_cal']}"
                assert r['buffer_sha256']==buffers[vkey,n]
                assert all(np.isfinite(r[k]) for k in ['true_gap','certificate','coverage_ratio','total_seconds'])
                k=(r['method'],r['n_cal'],r['n_reference'],r['allocation'])
                by_setting.setdefault(k,[]).append(r)
                numerical+=r['threshold_failures']; fallbacks+=r['status']!='ok'
                provider_fallbacks+=r['provider_fallback_stages']>0
            if phase=='reuse':
                for group in by_setting.values():
                    assert sorted(r['task'] for r in group)==sorted(protocol['tasks'])
                    assert len(set(r['buffer_sha256'] for r in group))==1
                    assert len(set(r['total_episodes'] for r in group))==1
                    assert len(set(r['total_seconds'] for r in group))==1
                    assert abs(sum(r['task_fitting_seconds'] for r in group)-group[0]['all_task_fitting_seconds'])<1e-7
        total+=len(rows)
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name not in ['audit.json','paper_summary.json','input_sha256.json']:
            files[path.relative_to(root).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(passed=True,rows=total,source_hash=protocol['source_hash'],replayed_fits=replayed,
                row_stage_numerical_threshold_failures=numerical,optimizer_fallback_rows=fallbacks,
                provider_fallback_rows=provider_fallbacks,input_sha256=files)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--replay',action='store_true')
    a=parser.parse_args(); result=audit(a.input,a.replay)
    Path(a.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'},indent=2))
