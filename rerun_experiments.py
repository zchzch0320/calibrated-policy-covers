"""Portable launch commands; recorded results are never overwritten."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=['current','fitting-routes','recurrent-reward','smoke','calibration'],required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.workers<1:parser.error('--workers must be positive')
    dest=Path('derived/reruns')/args.group
    if (ROOT/dest).exists() and any((ROOT/dest).iterdir()):
        parser.error('Output is not empty; choose a fresh artifact copy or move the existing rerun directory.')
    (ROOT/dest).mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:env[key]='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    workers=['--workers',str(args.workers)]
    def run(script,tail):
        cmd=[sys.executable,'code/'+script]+list(map(str,tail))
        print('Running: python '+' '.join(cmd[1:]),flush=True)
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    if args.group=='calibration':
        for phase in ['scan','reuse']:
            run('run_calibration_study.py',['--output',dest,'--phase',phase]+workers)
    elif args.group in ['current','smoke']:
        for kind in (['public','pce'] if args.group=='current' else ['public']):
            run('run_structure_baselines.py',['--kind',kind,'--output',dest/kind]+workers+([] if args.group=='current' else ['--seeds','1']))
        run('run_unknown_library.py',['--output',dest/'unknown','--seeds','16' if args.group=='current' else '1']+workers)
    elif args.group=='fitting-routes':
        run('run_fitting.py',['--output',dest/'main','--horizons','6','10','--seeds','8','--sizes','1024','4096','16384']+workers)
        run('run_library_mixture.py',['--output',dest/'library']+workers)
        run('run_mixture_controls.py',['--output',dest/'controls','--recurrent-results','results/recurrent_reward/all_results.csv'])
    elif args.group=='recurrent-reward':
        run('run_recurrent.py',['--output',dest,'--horizons','3','5','--seeds','12','--sizes','64','256','1024']+workers)

if __name__=='__main__':main()
