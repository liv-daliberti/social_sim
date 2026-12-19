"""Inventory original weights, extract raw development curves, and freeze the grid."""
from pathlib import Path
import json,csv,hashlib
import common
from register import register

def main():
    _,design=common.ext.load(common.DESIGN)
    ledger=common.ext.read(common.ORIGINAL/'manifests/submission.json');items=[];inventory=[];dev=[];dependencies={}
    for model,spec in design['roster'].items():
        items.append(str(register(model,None,None,None,0,'original')))
        for seed in [42,43,44]:
            job=spec['training_jobs'][str(seed)];root=common.ORIGINAL/'reports'/f'full_{model}_seed{seed}_j{job}'
            pre=common.ext.read(root/'preflight.json')
            for rel,digest in pre['runtime_source_sha256'].items():
                path=common.POLY.parents[1]/rel
                if common.ext.study.sha(path)!=digest:raise ValueError('Runtime differs from original: '+str(path))
                dependencies[str(path)]=digest
            steps={int(f.parent.name.split('_')[-1]):common.ext.study.sha(f) for f in root.glob('debug_*/saved_models/step_*/adapter_model.safetensors')}
            assert set(steps)=={250,300,301},steps
            assert steps[300]==steps[301]
            inventory.append(dict(model_key=model,seed=seed,job_id=job,retained_weight_hashes=steps,duplicate_300_301=True))
            for step in [250,301]:items.append(str(register(model,seed,job,root,step,'original')))
            for f in sorted(root.glob('debug_*/eval_results/*.json'),key=lambda p:int(p.stem)):
                records=common.ext.read(f)
                assert len(records)==512
                scores=[r['scores'][0] if isinstance(r['scores'],list) and len(r['scores'])==1 else r['scores'] for r in records]
                loss=sum(1-float(score) for score in scores)/len(records)
                dev.append(dict(model_key=model,seed=seed,step=int(f.stem),development_loss=loss,n=512,source=str(f),sha256=common.ext.study.sha(f)))
    common.ext.study.write_new(common.HERE/'original_items.json',items)
    common.ext.study.write_new(common.HERE/'checkpoint_inventory.json',inventory)
    common.ext.study.write_new(common.HERE/'development_curve.json',dev)
    with (common.HERE/'development_curve.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dev[0]));writer.writeheader();writer.writerows(dev)
    protocol='''# Training trajectory diagnostic — November 9, 2026

Exploratory follow-up motivated by completed fixed-history results. This tests whether evidence responsiveness changes over training, alongside development and historical-market forecast accuracy. It does not establish a mechanism by itself.

All three model families (Qwen3-4B, Qwen3-8B, Llama-3.1-8B), all seeds 42/43/44. Existing original checkpoints: 250 and 301; step300 is byte-identical to301 in all runs. Early original weights were rotated out by max_save_num=3. Raw 512-question development predictions remain available at 25-round intervals.

Replay the same frozen schedule, base snapshots, seeds, archived trainer sources, reward, optimizer, and training hyperparameters on A100 node302 after all Qwen3-32B training completes. Change only save frequency to25, retention to32, output paths, and isolated temporary directories. Replays are a separate lineage, not recovered original trajectories; nondeterminism may prevent exact matching. Retain all saved checkpoints permanently. Final replay checkpoints are evaluated too, to assess whether they reproduce the previous behavior.

Evaluate the fixed grid 25,50,100,150,200,250,301, plus existing bases. The final301 checkpoint represents the end of300 rounds. Reuse original base/final news forecasts after verifying hashes. Evaluate original250 news and rerun historical base/final/250 forecasts on the same A5000 runtime as all new historical evaluations, avoiding cross-hardware comparisons as the primary trajectory.

News: unchanged frozen316-market plan, five independent branches, five draws, matching prompt hashes and decoding. Primary paired directional success, zero/invalid fail; threshold sensitivity at1pp/3pp; irrelevant/repeated absolute movement with prespecified2pp interval criterion. Historical: unchanged1024-question greedy and318-market five-draw tests. Never score hypothetical news against historical settlements.

Report all seeds and the complete grid, separate original/replay lineages. Intervals are descriptive market-family bootstrap intervals without sequential-look correction. Do not select checkpoints on these reused test sets or claim an untouched holdout. Smaller-model evaluation follows the already queued32B midpoint evaluation; training is dependent on all current32B seeds completing. No active32B training is interrupted.

Development loss is1-minus mean recorded reward; invalid responses receive loss1. This equals Brier on valid forecasts but is not ordinary Brier if invalid responses occur. An early peak followed by deterioration would support an overtraining interpretation; improving forecasting with deteriorating evidence response instead indicates a transfer tradeoff. No causal mechanism is presumed.
'''
    (common.HERE/'PROTOCOL.md').write_text(protocol)
    for f in common.HERE.glob('*.py'):dependencies[str(f)]=common.ext.study.sha(f)
    for f in common.HERE.glob('*.sbatch'):dependencies[str(f)]=common.ext.study.sha(f)
    for name in ['PROTOCOL.md','original_items.json','checkpoint_inventory.json']:
        f=common.HERE/name;dependencies[str(f)]=common.ext.study.sha(f)
    manifest=dict(status='frozen',at=common.ext.now(),evaluation_steps=[25,50,100,150,200,250,301],retained_steps=list(range(25,301,25))+[301],models=list(design['roster']),seeds=[42,43,44],source_hashes=dependencies,n_original_evaluation_items=len(items),n_replay_evaluation_items=63,planned_replay_forecasts=63*10514,design=common.ext.artifact(common.DESIGN/'manifest.json'),interpretation='Exploratory fixed-grid trajectory; no held-out checkpoint selection; replay lineage distinct.')
    common.ext.study.write_new(common.HERE/'manifest.json',manifest)
    print(json.dumps(dict(original_items=len(items),replay_items=63,development_points=len(dev),runtime_matches_original=True)))

if __name__=='__main__':main()
