"""Check recorded data independently of training and regenerate no raw inputs."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def require(condition,message):
    if not condition:raise AssertionError(message)

def rows(path):
    with path.open(newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))

def check_checksums():
    manifest=ROOT/'CHECKSUMS.sha256'
    require(manifest.is_file(),'Missing CHECKSUMS.sha256')
    count=0
    for line in manifest.read_text(encoding='utf-8').splitlines():
        digest,name=line.split('  ',1)
        path=ROOT/name
        require(path.is_file(),'Missing reference file: '+name)
        require(hashlib.sha256(path.read_bytes()).hexdigest()==digest,'Checksum mismatch: '+name)
        count+=1
    return count

def main():
    report={'status':'PASS','reference_files_verified':check_checksums(),'current':{},'controls':{}}
    base=ROOT/'results/current'
    for name,expected,seeds,dimension in [('public',720,16,'M'),('unknown',1008,16,'M'),('pce',288,8,'H')]:
        data=rows(base/name/'all_results.csv')
        require(len(data)==expected,'Unexpected count: '+name)
        allocation='n_reference' if dimension=='H' else 'budget'
        keys={(r[dimension],r['seed'],r[allocation],r['method']) for r in data}
        require(len(keys)==len(data),'Duplicate configuration: '+name)
        groups={}
        for r in data:
            groups.setdefault((r[dimension],r[allocation],r['method']),set()).add(int(r['seed']))
            total=int(r['total_episodes']); cap=int(r['budget'])
            require(total==int(r['fit_episodes'])+int(r['calibration_episodes'])+int(r.get('provider_episodes',0)),'Episode accounting failed')
            require(0<=cap-total<(int(r['H'])-1 if dimension=='H' else 1),'Budget remainder failed')
            require(float(r['true_gap'])>=-1e-10,'Negative Nash gap')
        require(all(x==set(range(seeds)) for x in groups.values()),'Seed grid incomplete')
        report['current'][name]={'rows':len(data),'groups':len(groups),'seeds_per_group':seeds}
    require(sum(x['groups'] for x in report['current'].values())==144,'Expected 144 current groups')
    for name,subdirs in [('current',['public','unknown','pce']),('fitting_routes',['main','library','controls'])]:
        base=ROOT/'results'/name
        manifest=json.loads((base/'paper_input_sha256.json').read_text())
        expected={p.relative_to(base).as_posix() for sub in subdirs for p in (base/sub).glob('*') if p.is_file()}
        require(set(manifest)==expected,'Incomplete raw input hash manifest: '+name)
        for filename,digest in manifest.items():
            require(hashlib.sha256((base/filename).read_bytes()).hexdigest()==digest,'Raw input changed: '+filename)
    base=ROOT/'results/fitting_routes'
    require(len(rows(base/'main/all_results.csv'))==288,'Fitting-route PCE rows')
    require(len(rows(base/'library/all_results.csv'))==432,'Fitting-route library rows')
    controls=json.loads((base/'controls/summary.json').read_text())
    require(len(controls['reward'])==12 and sum(map(len,controls['mechanism']))==24,'Control rows')
    report['controls']['fitting_routes']=756
    recurrent=rows(ROOT/'results/recurrent_reward/all_results.csv')
    require(len(recurrent)==432,'Recurrent-reward rows')
    report['controls']['recurrent_reward']=432
    from audit_calibration_study import audit
    from run_calibration_study import source_hash
    calibration=ROOT/'results/calibration/formal'
    original=json.loads((calibration/'audit.json').read_text())
    for name,digest in original['input_sha256'].items():
        require(hashlib.sha256((calibration/name).read_bytes()).hexdigest()==digest,'Calibration input changed: '+name)
    checked=audit(calibration,replay=False)
    hashes=json.loads((ROOT/'source_versions.json').read_text())['calibration']
    require(checked['source_hash']==hashes['recorded'] and source_hash()==hashes['distributed'],'Calibration source versions')
    report['calibration']={k:v for k,v in checked.items() if k!='input_sha256'}
    out=ROOT/'derived';out.mkdir(exist_ok=True)
    (out/'data_validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('DATA VALIDATION PASS: 2,016 entrance/prior-PCE records; 1,040 calibration/reuse records; 756 fitting-route records; 432 recurrent-reward records.')
    return report

if __name__=='__main__':main()
