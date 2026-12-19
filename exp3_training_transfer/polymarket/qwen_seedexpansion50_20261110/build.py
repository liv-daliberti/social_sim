"""Create isolated, provenance-preserving five-seed extensions."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
POLY = HERE.parent


def replace(text, old, new):
    assert old in text, old
    return text.replace(old, new)


def main():
    for size in (4, 8):
        old = POLY / f'qwen3_{size}b_matched50_20261109'
        new = POLY / f'qwen3_{size}b_matched50_seeds5_20261110'
        new.mkdir()
        for item in json.loads((old/'registration.json').read_text())['artifacts']:
            assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest() == item['sha256'], item['path']
        for p in old.iterdir():
            if p.suffix in ('.py', '.sh', '.sbatch') or p.name == 'base_manifest.json':
                (new/p.name).write_text(p.read_text().replace(old.name, new.name))
        def edit(name, fn):
            p = new/name
            p.write_text(fn(p.read_text()))
        edit('config.py', lambda t: replace(t, 'SEEDS = (42,43,44)', 'SEEDS = (42,43,44,45,46)'))
        edit('train_node302_ray_owner.sh', lambda t: replace(t, '42|43|44)', '45|46)'))
        def extension(t):
            t = replace(t, 'from config import MODEL_ID, REVISION, TEMPLATE', 'from config import MODEL_ID, REVISION, TEMPLATE, SEEDS')
            t = replace(t, 'import study\n', "import study\nstudy.SYSTEMS = ('base',) + tuple(f'seed_{s}' for s in SEEDS)\n")
            t = replace(t, "if set(jobs)!={'42','43','44'}", 'if set(jobs)!={str(s) for s in SEEDS}')
            t = replace(t, 'def result_dir(system):\n    return HERE/', f"PARENT = HERE.parent / '{old.name}'\n\ndef source_campaign(system):\n    return PARENT if system in ('base','seed_42','seed_43','seed_44') else HERE\n\ndef result_dir(system):\n    return source_campaign(system)/")
            t = replace(t, "else HERE/'results'/f'step_", "else source_campaign(system)/'results'/f'step_")
            t = replace(t, "    seed=system[5:];job=spec['training_jobs'][seed]", "    campaign=source_campaign(system)\n    seed=system[5:];job=spec['training_jobs'][seed]")
            return t
        edit('extension.py', extension)
        edit('historical.py', lambda t: replace(t, "choices=['base','seed_42','seed_43','seed_44']", 'choices=list(ext.study.SYSTEMS)'))
        def point(t):
            t = replace(t, 'import analyze\n', 'import analyze_core as analyze\n')
            t = replace(t, "study.sha(ext.HERE/'registration.json')", "study.sha(ext.source_campaign(system)/'registration.json')")
            t = replace(t, "study.sha(ext.HERE/'manifest.json')", "study.sha(ext.source_campaign(system)/'manifest.json')")
            t = replace(t, ')/3 for i', ')/len(ext.SEEDS) for i')
            return t.replace('three', 'five')
        edit('analyze_extension.py', point)
        def matched(t):
            t = replace(t, 'import analyze\n', 'import analyze_core as analyze\n')
            t = replace(t, 'sum(values)/3', 'sum(values)/len(ext.SEEDS)')
            t = replace(t, ")/3 for r in rows]", ")/len(ext.SEEDS) for r in rows]")
            t = replace(t, "'seeds':[42,43,44]", "'seeds':list(ext.SEEDS)")
            t = replace(t, "        for step in (25,50):\n            tables={}", "        for step in (25,50):\n            ext.CHECKPOINT_STEP=step\n            tables={}")
            t = replace(t, "ext.HERE/'results'/f'step_{step:03d}'/system/'historical'", "ext.result_dir(system)/'historical'")
            return t.replace('three', 'five')
        edit('analyze_matched.py', matched)
        core = (POLY/'fixed_history/analyze.py').read_text()
        core = replace(core, 'sum(values)/3', 'sum(values)/len(SYSTEMS[1:])')
        core = replace(core, 'n_planned_branches=len(plan)*4', 'n_planned_branches=len(plan)*len(SYSTEMS)')
        (new/'analyze_core.py').write_text(core)
        def register(t):
            t = replace(t, "    files += [Path(a['path']) for a in m['frozen_artifacts']]", f"    old = HERE.parent/'{old.name}'\n    files += [old/'registration.json', old/'manifest.json', old/'submission.json']\n    files += list((old/'results').rglob('completion.json')) + list((old/'results').rglob('manifest.json'))\n    files += list((old/'reports').glob('full_*/completion.json'))\n    files += [Path(a['path']) for a in m['frozen_artifacts']]")
            t = replace(t, 'n_draws=55300', 'n_draws=86900, new_seeds=[45,46], reused_seeds=[42,43,44], original_campaign=str(old), extension_after_observing_three_seed_results=True')
            t = replace(t, 'seeds 42/43/44 at checkpoints 25/50, 55,300', 'five seeds 42-46 at checkpoints 25/50, 86,900')
            return t
        edit('register.py', register)
        (new/'PROTOCOL.md').write_text(f'''# Qwen3-{size}B: five-seed extension of matched 50-round experiment

The user requested two additional seeds, 45 and 46, after seeing results from
seeds 42, 43, 44. This is an exploratory sample-size extension, not a new
confirmatory study. Include all five seeds without selecting by performance.

Original campaign: {old}. Its registration, results and sources remain
unchanged. Reuse its base evaluation and complete 50-round trajectories for
42, 43, 44, together with both their checkpoint evaluations. Validate reused
outputs against their original registration and manifest, and new outputs
against this registration. Preserve all raw responses and checkpoint hashes.

New seeds 45 and 46 start from the same pinned base, using identical training
arguments, dataset, template and hardware topology as the original campaign.
Each run is uninterrupted: 50 rounds, 800 prompt presentations, 6400 responses,
400 optimizer updates; checkpoints 25/50 and tensor-identical final 51.
Evaluate both checkpoints using the original frozen 316-market evidence task
and historical test1024/scale318 tasks, identical decoding and scoring rules.
No additional base evaluation is needed.

Compute equal-weight five-seed estimates versus base at each checkpoint and
matched 50-minus-25 differences, per seed and averaged over five. Preserve
family-cluster bootstrap intervals conditional on these five seeds. No
sequential-look or cross-model adjustment; do not label results confirmatory.
New analysis outputs live here; original three-seed analysis stays intact.

Scheduling: the four new 4B/8B training runs precede pending 32B and 72B entry
jobs. Larger models are released after all four training attempts terminate
(afterany), including failure, to avoid permanent dependency failure. Existing
internal dependencies are preserved. No running job is interrupted.
''')
        for p in new.glob('*.py'):
            ast.parse(p.read_text(), filename=str(p))
        for pattern in ('*.sh','*.sbatch'):
            for p in new.glob(pattern):
                subprocess.run(['bash','-n',str(p)],check=True)
        expected = (old/'train_node302_ray_owner.sh').read_text().replace(old.name,new.name).replace('42|43|44)', '45|46)')
        assert (new/'train_node302_ray_owner.sh').read_text() == expected
        assert (new/'run_mechanism_rl_ray_owner.py').read_text() == (old/'run_mechanism_rl_ray_owner.py').read_text().replace(old.name,new.name)
        print('created', new, flush=True)


if __name__ == '__main__':
    main()
