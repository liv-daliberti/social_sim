"""Refresh the rebuttal's three updating outcomes for five seeds per model."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from build_wcug_per_seed_table import inference, markdown, paragraph, word_table

OUT = Path(__file__).resolve().parent
POLY = OUT.parent / 'exp3_training_transfer/polymarket'
KEYS = ['positive_success', 'negative_success', 'neutral_unchanged']
SOURCES = {}


def read(path, lines=False):
    data = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(data).hexdigest()
    return [json.loads(s) for s in data.splitlines() if s] if lines else json.loads(data)


def main():
    previous = read(OUT / 'wcug_seed_average_directional.json')
    results, differences, reference = [], [], None
    for size in ['4b', '8b', '14b']:
        campaign = POLY / f'qwen3_{size}_matched50_20261109'
        day = '20261111' if size == '14b' else '20261110'
        extension = POLY / f'qwen3_{size}_matched50_seeds5_{day}'
        plan = read(campaign / 'plan.jsonl', True)
        assert read(extension / 'plan.jsonl', True) == plan
        rows = list({r['task_id']: r for r in plan}.values())
        assert len(rows) == 316
        if reference is None:
            reference = rows
        else:
            assert reference == rows
        arrays = {}
        for system in ['base'] + [f'seed_{s}' for s in range(42, 47)]:
            source = extension if system in ['seed_45', 'seed_46'] else campaign
            folder = source / 'results' / ('base' if system == 'base' else f'step_050/{system}')
            records = read(folder / 'responses.jsonl', True)
            manifest = read(folder / 'manifest.json')
            done = read(folder / 'completion.json')
            assert done['status'] == 'complete'
            assert done['responses_sha256'] == SOURCES[str(folder / 'responses.jsonl')]
            assert done['manifest_sha256'] == SOURCES[str(folder / 'manifest.json')]
            assert manifest['plan_sha256'] == SOURCES[str(campaign / 'plan.jsonl')]
            if size == '14b' and system in ['seed_45', 'seed_46']:
                checkpoint = manifest['checkpoint']
                receipt = checkpoint['completion']
                training = read(Path(receipt['path']))
                assert SOURCES[receipt['path']] == receipt['sha256']
                assert checkpoint['seed'] == int(system[5:]) and checkpoint['evaluation_step'] == 50
                assert training['status'] == 'complete' and training['training_rounds'] == 50
                assert training['step50_matches_final']
                assert training['checked_counters']['misc/policy_sgd_step'] == 400
                assert training['checkpoints']['50']['sha256'] == checkpoint['sha256']
            table = {(r['task_id'], r['branch']): r for r in records}
            assert len(table) == len(records) == len(plan) == 1580
            for item in plan:
                r = table[item['task_id'], item['branch']]
                assert r['system'] == system and r['prompt_sha256'] == item['prompt_sha256']
                assert len(r['draws']) == 5 and all(0 <= p <= 1 for p in r['draws'])
                assert abs(np.mean(r['draws']) - r['probability']) < 1e-12
            probs = {b: np.array([table[r['task_id'], b]['probability'] for r in rows])
                     for b in ['none', 'supportive', 'opposing', 'orthogonal']}
            arrays[system] = np.array([probs['supportive'] > probs['none'],
                probs['opposing'] < probs['none'], abs(probs['orthogonal']-probs['none']) <= 1e-12], dtype=float).T
        diff = np.mean([arrays[f'seed_{s}'] for s in range(42, 47)], axis=0) - arrays['base']
        differences.append(diff)
        results.append(dict(model=f'Qwen3-{size.upper()}', seeds=list(range(42,47)),
            per_seed_changes={str(s): dict(zip(KEYS, (arrays[f'seed_{s}']-arrays['base']).mean(axis=0))) for s in range(42,47)}))
    stats = inference(reference, np.concatenate(differences, axis=1), 2026111103)
    for i, result in enumerate(results):
        result['effects'] = {key: {k:v for k,v in stats[i*3+j].items() if k != 'p_raw'} for j,key in enumerate(KEYS)}
        if i < 2:
            for key in KEYS:
                for field in ['change', 'ci95_low', 'ci95_high']:
                    assert abs(result['effects'][key][field] - previous['results'][i]['effects'][key][field]) < 1e-12
    headers = ['Model', 'Seeds', 'Supporting evidence success Δ', 'Opposing evidence success Δ', 'Unchanged under irrelevant information Δ']
    def fmt(v):
        return f"{100*v['change']:+.2f} [{100*v['ci95_low']:+.2f}, {100*v['ci95_high']:+.2f}]".replace('-', '−')
    table = [[r['model'], '5'] + [fmt(r['effects'][key]) for key in KEYS] for r in results]
    note = ('Changes are trained minus base, in percentage points, averaged over seeds 42–46 at 50 training rounds. '
            'Brackets show 95% percentile confidence intervals from 100,000 paired connected-market-family bootstrap resamples '
            '(316 questions, 221 families), using the previous analysis method and random seed. Intervals are conditional on '
            'these training seeds and saved forecasts; they do not include variability over new training seeds and are not '
            'adjusted for multiple comparisons. Each condition averages five sampled forecasts before scoring. '
            'Unchanged refers only to irrelevant evidence and allows a 1e-12 numerical tolerance.')
    stem = OUT / 'wcug_five_seed_updating_20261112'
    stem.with_suffix('.md').write_text(markdown(headers, table) + '\n\n' + note + '\n')
    with stem.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(headers); writer.writerows(table)
    stem.with_suffix('.json').write_text(json.dumps(dict(results=results, methods=note, rng_seed=2026111103,
        sources=SOURCES, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2)+'\n')
    with zipfile.ZipFile(OUT / 'wcug_seed_average_directional.docx') as z:
        parts = {name:z.read(name) for name in z.namelist()}
    body = paragraph('Evidence updating: five seeds per model', True, 24) + word_table(headers, table, [1200,500,2650,2650,3080]) + paragraph(note, size=18)
    xml = '<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' + body + '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080"/></w:sectPr></w:body></w:document>'
    ET.fromstring(xml)
    parts['word/document.xml'] = xml.encode()
    with zipfile.ZipFile(stem.with_suffix('.docx'), 'w', zipfile.ZIP_DEFLATED) as z:
        for name,data in parts.items(): z.writestr(name,data)
    with zipfile.ZipFile(stem.with_suffix('.docx')) as z:
        assert z.testzip() is None
    print(markdown(headers, table))
    print(json.dumps(results[-1]['per_seed_changes'], indent=2))


if __name__ == '__main__':
    main()
