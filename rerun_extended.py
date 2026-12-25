"""Run extended synthetic experiments in a separate working directory."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('group',choices=['smoke','tests','shared','lanes','holdout','paired'])
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.workers<1:p.error('Specify at least one worker')
    out=(args.output or ROOT/'derived'/'runs'/args.group).resolve()
    if out.exists() and any(out.iterdir()):
        p.error('Choose a new --output directory to preserve previous results')
    out.parent.mkdir(exist_ok=True,parents=True)
    shutil.copytree(ROOT/'extended',out,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    core=out/'games'
    mix=out/'noisy_mix_followup'
    pair=out/'noisy_floor_pair'
    env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:env[k]='1'
    env['PYTHONPATH']=os.pathsep.join([str(core),str(mix),env.get('PYTHONPATH','')])
    workers=str(args.workers)
    def run(*argv):
        cmd=[sys.executable,*map(str,argv)]
        print(' '.join(cmd),flush=True)
        subprocess.run(cmd,cwd=core,check=True,env=env)
    if args.group=='tests':
        run('-m','pytest','-q','-p','no:cacheprovider','tests')
    elif args.group=='smoke':
        run(pair/'run_pair.py','--smoke')
    elif args.group=='shared':
        run('run_shared_tasks.py','--mode','formal','--workers',workers,'--output','shared')
        run('summarize_shared_tasks.py','shared')
        for mode in ('audit','followup'):
            run('mechanism_study.py','--source','shared','--output',mode,'--mode',mode,'--workers',workers)
        run('summarize_mechanism_followup.py','followup','--output','summary')
    elif args.group=='lanes':
        path=core/'outputs'/'formal'
        run('noisy_bottleneck_study.py','--mode','formal','--seed-start','20000','--seeds','32',
            '--output',path,'--workers',workers)
        run('summarize_noisy_bottleneck.py',path,'--output',core/'summary')
        run(mix/'run_mix.py','original','--workers',workers)
        run(mix/'summarize_mix.py',mix/'original')
        run(mix/'audit_lanes.py',path,mix/'lane_counts.csv')
    elif args.group=='holdout':
        run(mix/'run_mix.py','holdout','--workers',workers)
        run(mix/'summarize_mix.py',mix/'holdout')
    elif args.group=='paired':
        run(pair/'run_pair.py',workers)
        run(pair/'export_pairs.py',pair/'results',pair)
        run(pair/'replay_mechanism.py',pair/'results',pair/'replay_mechanism.json','--fresh')
        run(pair/'summarize_mechanism.py')
    print('Completed',args.group,'in',out)

if __name__=='__main__':
    main()
