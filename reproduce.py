"""Verify the archived inputs and reproduce the base experiments."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise SystemExit("Validation needs assertions. Run Python without -O or PYTHONOPTIMIZE.")

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
sys.dont_write_bytecode=True

def equivalent(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)) and not isinstance(a,bool):return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)
    return a==b

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    from validate_artifact import main as validate
    report=validate()
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join([str(ROOT/'code'),env.get('PYTHONPATH','')])
    env['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:env[key]='1'
    def run(*arguments):
        print('Running: python '+' '.join(arguments),flush=True)
        subprocess.run([sys.executable,*arguments],cwd=ROOT,env=env,check=True)
    if not args.check_only:
        run('-m','pytest','-q','-p','no:cacheprovider','code/tests')
        for script in ['audit_structure.py','export_structure.py',
                       'export_fitting.py','export_recurrent.py']:
            run('code/'+script)
        run('code/audit_calibration_study.py','--input','results/calibration/formal',
            '--output','derived/calibration_audit.json','--replay')
        run('code/export_calibration_study.py','--input','results/calibration/formal',
            '--figures','derived/figures','--output','derived/calibration')
        expected=json.loads((ROOT/'reference/calibration_summary.json').read_text())
        observed=json.loads((ROOT/'derived/calibration/paper_summary.json').read_text())
        assert equivalent(expected,observed),'Calibration summary differs'
        replay=json.loads((ROOT/'derived/calibration_audit.json').read_text())
        assert replay['replayed_fits']==960 and replay['passed']
        report['calibration_replayed_fits']=replay['replayed_fits']
        for group in ['current','fitting_routes']:
            observed=json.loads((ROOT/'derived'/group/'paper_summary.json').read_text())
            expected=json.loads((ROOT/'results'/group/'paper_summary.json').read_text())
            assert equivalent(expected,observed),'Summary differs: '+group
        tables=['structure_public_all.tex','structure_unknown_all.tex','structure_pce_all.tex',
                'mixture_library_table.tex','mixture_pce_table.tex','mixture_mechanism_table.tex',
                'calibration_scan_all.tex','calibration_reuse_all.tex']
        for name in tables:
            expected=(ROOT/'reference/figures'/name).read_text(encoding='utf-8').strip()
            observed=(ROOT/'derived/figures'/name).read_text(encoding='utf-8').strip()
            assert expected==observed,'Reference table differs: '+name
        report.update(implementation_tests='passed',regenerated_summaries_match=True,reference_tables_match=tables)
    report['python']=sys.version.split()[0]
    report['packages']={name:importlib.metadata.version(name) for name in
                       ['numpy','scipy','pandas','matplotlib','seaborn','PyYAML','tqdm','pytest']}
    report['mode']='data-only' if args.check_only else 'full-verification'
    (ROOT/'derived/validation_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('BASE REPRODUCTION CHECKS PASSED')

if __name__=='__main__':main()
