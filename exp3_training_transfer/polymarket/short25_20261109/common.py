"""Provenance for exploratory original/replay training trajectories."""
from pathlib import Path
import json,sys,hashlib
HERE=Path(__file__).resolve().parent
POLY=HERE.parent
ORIGINAL=POLY/'reproduction_20261106'
DESIGN=POLY/'fixed_history/artifacts/frozen_incremental_20261106'
FINAL=POLY/'fixed_history/artifacts/incremental_results_20261106'
sys.path.insert(0,str(POLY/'fixed_history'))
import incremental as ext

def check_sources():
    m=ext.read(HERE/'manifest.json')
    for path,digest in m['source_hashes'].items():
        if ext.study.sha(path)!=digest:raise ValueError('Frozen source changed: '+path)
    return m

def resolve(snapshot):
    item=ext.read(snapshot);key=item['model_key'];system=item['system']
    _,design=ext.load(DESIGN);spec=design['roster'][key]
    if item['base_manifest_sha256']!=spec['base']['sha256']:raise ValueError('Base identity mismatch')
    if system=='base':return item,None
    folder=Path(item['path']);root=Path(item['training_root'])
    if not folder.resolve().is_relative_to(root.resolve()):raise ValueError('Checkpoint outside training run')
    if item['lineage']=='original':
        job=spec['training_jobs'][str(item['seed'])]
        expected=ORIGINAL/'reports'/f"full_{key}_seed{item['seed']}_j{job}"
    else:
        ledger=ext.read(HERE/'submission.json')
        job=next(j['job_id'] for j in ledger['training'] if j['model_key']==key and j['seed']==item['seed'])
        expected=HERE/'reports'/f"full_{key}_seed{item['seed']}_j{job}"
    if root!=expected or str(item['training_job'])!=str(job):raise ValueError('Unregistered training run')
    if ext.study.sha(root/'base_manifest.json')!=spec['base']['sha256']:raise ValueError('Training base changed')
    if ext.study.sha(root/'dataset_manifest.json')!=ext.study.sha(POLY/'data/exp3b_registered/manifest.json'):raise ValueError('Training data changed')
    for name,digest in item['files_sha256'].items():
        if ext.study.sha(folder/name)!=digest:raise ValueError('Checkpoint changed: '+name)
    if ext.read(folder/'adapter_config.json')['r']!=32:raise ValueError('Wrong adapter rank')
    return item,dict(path=str(folder),sha256=item['files_sha256']['adapter_model.safetensors'],seed=item['seed'],training_job=job,trajectory_step=item['step'],lineage=item['lineage'],snapshot_manifest=ext.artifact(snapshot))
