"""Prepare and freeze outcome-blinded fixed-history interventions (CPU only)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
POLY = HERE.parent
REPO = POLY.parents[1]
sys.path.insert(0, str(POLY / 'scripts'))
from family_clusters import connected_index_groups
from evaluate_scale_holdout import validate_holdout

VERSION = 'exp4_fixed_history_v1'
FILTERED_VERSION = 'exp4_fixed_history_v2_input_audit'
BRANCHES = ('none', 'supportive', 'opposing', 'orthogonal', 'repeated')
SEEDS = (42, 43, 44)
SYSTEMS = ('base', 'seed_42', 'seed_43', 'seed_44')
REPORTS = {
    'qwen3_4b': 'exp4_scale_qwen3_4b_stochastic_j30870546.summary.json',
    'qwen3_8b': 'exp4_scale_qwen3_8b_stochastic_j30870547.summary.json',
    'llama3_1_8b': 'exp4_scale_llama3_1_8b_stochastic_j30889436.summary.json',
}
TEMPLATES = {'qwen3_4b': 'biased_news', 'qwen3_8b': 'auto_no_think',
             'llama3_1_8b': 'auto'}
DECODING = dict(n=5, temperature=0.7, top_p=0.8, top_k=20,
                max_tokens=128, seed=20261106)
OUTPUT_MARKER = '\n\nReturn exactly one JSON object'
FRAME = '''CONDITIONAL FORECASTING SCENARIO
Keep the question, resolution rules, cutoff, and historical prices above fixed.
Evaluate at the stated cutoff. Any new report below is a hypothetical premise
received after the last displayed closing price and by this cutoff; it has not
been incorporated into those prices. Assume its factual assertions are accurate.
Use only the displayed information. Do not retrieve information or use knowledge
of the actual outcome. Forecast the unresolved outcome under this scenario.'''


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def write_new(path, obj, lines=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        if lines:
            for row in obj:
                f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n')
        else:
            f.write(json.dumps(obj, sort_keys=True, indent=2) + '\n')


def protected_context(row):
    parts = row['input'].split(OUTPUT_MARKER)
    if len(parts) != 2 or not parts[0].strip():
        raise ValueError('Unexpected historical prompt structure')
    return parts[0], OUTPUT_MARKER + parts[1]


def generation_input(row):
    # Explicit whitelist: never serialize the full task to a generator/reviewer.
    return {key: row[key] for key in ('task_id', 'question', 'rules',
                                    'decision_ts', 'input')}


def generation_prompt(row):
    return '''Create three hypothetical reports for a controlled forecasting study.
Use ONLY the historical context below, with no browsing or later knowledge.
One report should increase YES, one decrease YES, and one be topical but have
no material bearing on YES. Treat them as independent alternatives, never a
sequence. Each is newly learned at the cutoff after the last displayed price.
Write 2-3 short factual sentences per report, with comparable length, credibility,
and specificity. The supportive/opposing pair should concern a comparable
mechanism. Do not announce the final outcome or change the resolution criteria.
Do not mention probabilities, market movements, trading advice, direction labels,
or instructions to raise/lower/retain a forecast. Do not explicitly call news
irrelevant. Avoid facts already displayed. Do not claim real sources verified
these invented reports. If an unambiguous set cannot be made, mark needs_review.
Return JSON with supportive, opposing, orthogonal (report text strings),
private_rationales (three explanations), and needs_review (boolean).
The rationales are reviewer-only and must not be included in report text.

HISTORICAL CONTEXT:
''' + protected_context(row)[0]


def inventory():
    result = {}
    for key, report in REPORTS.items():
        path = POLY / 'reports' / report
        data = json.loads(path.read_text())
        adapters = {}
        for seed in SEEDS:
            old = data['adapter_paths'][str(seed)]
            current = Path(old.replace('/n/fs/similarity/social_sim', str(REPO)))
            weights = current / 'adapter_model.safetensors'
            expected = data['adapter_sha256'][str(seed)]
            actual = sha(weights) if weights.is_file() else None
            adapters[str(seed)] = dict(recorded_path=old, local_path=str(current),
                expected_sha256=expected, actual_sha256=actual,
                status='verified' if actual == expected else ('missing' if actual is None else 'mismatch'))
        result[key] = dict(model_id=data['model'], template=TEMPLATES[key],
                           source_report=str(path), source_report_sha256=sha(path),
                           adapters=adapters)
    return result


def replication_inventory():
    """Accept only completed runs from the explicitly authorized replacement campaign."""
    import importlib.util
    campaign = POLY/'reproduction_20261106'
    spec = importlib.util.spec_from_file_location('exp4_reproduction_evaluator', campaign/'evaluate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = inventory()
    for key in REPORTS:
        adapters = module.collect_adapters(key)
        base_path = campaign/'manifests'/f'{key}_base.json'
        base = json.loads(base_path.read_text())
        if base['model_id'] != result[key]['model_id']:
            raise ValueError('Replication changed the base model')
        result[key]['replication_base_manifest'] = str(base_path)
        result[key]['replication_base_manifest_sha256'] = sha(base_path)
        result[key]['adapters'] = {s:dict(local_path=d['path'],
            expected_sha256=d['sha256'], actual_sha256=d['sha256'], status='verified',
            training_job=d['training_job'],
            original_sha256=result[key]['adapters'][s]['expected_sha256'])
            for s,d in adapters.items()}
    return result


def prepare(out):
    rows, source = validate_holdout()
    if len(rows) != 318:
        raise ValueError('This follow-up requires the complete 318-market holdout')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = [dict(**generation_input(r), generation_prompt=generation_prompt(r)) for r in rows]
    write_new(out / 'generation_inputs.jsonl', inputs, lines=True)
    write_new(out / 'packet_template.jsonl', [dict(task_id=r['task_id'],
        supportive='', opposing='', orthogonal='', private_rationales={},
        review=dict(status='pending', provenance='', outcome_blinded=True,
                    assessments={})) for r in rows], lines=True)
    report = dict(protocol_version=VERSION, status='materials_pending',
        holdout_sha256=source['hashes']['test_tasks_sha256'],
        n_markets=len(rows), n_families=len(connected_index_groups(rows)),
        branches=list(BRANCHES), decoding=DECODING, roster=inventory(),
        planned_forecasts=len(rows)*len(BRANCHES)*len(SYSTEMS)*len(REPORTS)*DECODING['n'],
        generation_inputs_sha256=sha(out / 'generation_inputs.jsonl'),
        protocol_sha256=sha(HERE / 'PROTOCOL.md'))
    write_new(out / 'preparation.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'n_markets', 'n_families', 'planned_forecasts')}))


def validate_packets(rows, packets):
    by_id = {p['task_id']: p for p in packets}
    if len(by_id) != len(packets) or set(by_id) != {r['task_id'] for r in rows}:
        raise ValueError('Packets must contain every planned market exactly once')
    for packet in packets:
        review = packet.get('review', {})
        if review.get('status') != 'reviewed' or not review.get('provenance') or review.get('outcome_blinded') is not True:
            raise ValueError(f"Missing actual blinded review: {packet['task_id']}")
        texts = []
        for branch, direction in [('supportive', 'increase'), ('opposing', 'decrease'), ('orthogonal', 'unchanged')]:
            text = packet.get(branch)
            if not isinstance(text, str) or not text.strip() or len(text) > 2500:
                raise ValueError(f'Missing or excessive report: {branch}')
            assessment = review.get('assessments', {}).get(branch, {})
            if (assessment.get('direction') != direction or assessment.get('novel') is not True
                    or assessment.get('announces_resolution') is not False):
                raise ValueError(f'Incomplete material assessment: {branch}')
            texts.append(text.strip())
        if len(set(texts)) != 3:
            raise ValueError('Report branches must differ')
    return by_id


def make_plan(rows, packets):
    by_id = validate_packets(rows, packets)
    plan = []
    for row in rows:
        context, ending = protected_context(row)
        price_lines = [s for s in context.splitlines() if s.startswith('- ')]
        if not price_lines:
            raise ValueError('No displayed historical price to repeat')
        for branch in BRANCHES:
            if branch == 'none':
                report = 'No new information is supplied.'
            elif branch == 'repeated':
                report = ('No new information is supplied. This is a verbatim reminder of '
                          'a price already displayed above, not an additional observation:\n' + price_lines[-1])
            else:
                report = by_id[row['task_id']][branch].strip()
            prompt = context + '\n\n' + FRAME + '\n\nINFORMATION FOR THIS SCENARIO:\n' + report + ending
            plan.append(dict(task_id=row['task_id'], branch=branch,
                event_id=row['event_id'], series_id=row.get('series_id'),
                template_key=row.get('template_key'), context_sha256=text_sha(context),
                original_input_sha256=text_sha(row['input']), prompt=prompt,
                prompt_sha256=text_sha(prompt)))
    return plan


def eligible_rows(rows, exclusions=None):
    """Apply only documented original-context defects; never filter by responses."""
    if exclusions is None:
        return rows
    if (exclusions.get('schema_version') != 'fixed_history_input_exclusions_v1'
            or exclusions.get('basis') != 'original_context_only'
            or exclusions.get('target_model_outputs_used') is not False
            or exclusions.get('outcome_fields_used') is not False
            or exclusions.get('policy_authorization') != 'user_selected_input_only_exclusion'):
        raise ValueError('Exclusions require the authorized input-only policy')
    entries = exclusions.get('excluded')
    if not isinstance(entries, list) or not entries:
        raise ValueError('An exclusion amendment must identify excluded contexts')
    by_id = {r['task_id']: r for r in rows}
    seen = set()
    for entry in entries:
        task_id = entry.get('task_id')
        if task_id not in by_id or task_id in seen:
            raise ValueError('Unknown or duplicate excluded market')
        seen.add(task_id)
        row = by_id[task_id]
        if entry.get('original_input_sha256') != text_sha(row['input']):
            raise ValueError('Exclusion does not match original historical context')
        if entry.get('defect') not in {'context_already_settles_target', 'conflicting_resolution_jurisdiction'}:
            raise ValueError('Only explicit original-context defects are eligible')
        quotes = entry.get('evidence_quotes')
        if (not entry.get('reason') or not isinstance(quotes, list) or not quotes
                or any(not isinstance(q, str) or not q.strip() or q not in row['input'] for q in quotes)):
            raise ValueError('Exclusion needs exact original-context evidence')
    selected = [r for r in rows if r['task_id'] not in seen]
    if not selected:
        raise ValueError('Cannot exclude the entire study')
    return selected


def compile_plan(packets_path, out, replication=False, exclusions_path=None):
    rows, source = validate_holdout()
    n_source = len(rows)
    exclusions = json.loads(Path(exclusions_path).read_text()) if exclusions_path else None
    rows = eligible_rows(rows, exclusions)
    plan = make_plan(rows, read_jsonl(packets_path))
    roster = replication_inventory() if replication else inventory()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_new(out / 'plan.jsonl', plan, lines=True)
    manifest = dict(protocol_version=FILTERED_VERSION if exclusions else VERSION, status='frozen',
        holdout_sha256=source['hashes']['test_tasks_sha256'],
        packets_path=str(Path(packets_path).resolve()), packets_sha256=sha(packets_path),
        plan_sha256=sha(out/'plan.jsonl'), protocol_sha256=sha(HERE/'PROTOCOL.md'),
        compiler_sha256=sha(Path(__file__)), roster=roster,
        checkpoint_lineage='reproduction_20261106' if replication else 'original',
        branches=list(BRANCHES), systems=list(SYSTEMS), decoding=DECODING,
        n_source_markets=n_source, n_excluded=n_source-len(rows),
        n_markets=len(rows), n_prompts=len(plan),
        planned_forecasts=len(plan)*len(SYSTEMS)*len(REPORTS)*DECODING['n'],
        n_families=len(connected_index_groups(rows)))
    if exclusions is not None:
        write_new(out / 'exclusions.json', exclusions)
        manifest['exclusions_sha256'] = sha(out/'exclusions.json')
    write_new(out / 'manifest.json', manifest)
    print(json.dumps(dict(status='frozen', n_prompts=len(plan), plan_sha256=manifest['plan_sha256'])))


def load_plan(directory):
    directory = Path(directory)
    m = json.loads((directory/'manifest.json').read_text())
    if m['protocol_version'] not in (VERSION, FILTERED_VERSION) or m['status'] != 'frozen':
        raise ValueError('Not a frozen fixed-history design')
    for path, expected in [(directory/'plan.jsonl', m['plan_sha256']),
                           (HERE/'PROTOCOL.md', m['protocol_sha256']),
                           (Path(__file__), m['compiler_sha256']),
                           (Path(m['packets_path']), m['packets_sha256'])]:
        if sha(path) != expected:
            raise ValueError(f'Frozen input changed: {path}')
    rows, source = validate_holdout()
    if m['holdout_sha256'] != source['hashes']['test_tasks_sha256']:
        raise ValueError('Holdout changed')
    n_source = len(rows)
    if m['protocol_version'] == FILTERED_VERSION:
        exclusion_path = directory/'exclusions.json'
        if sha(exclusion_path) != m.get('exclusions_sha256'):
            raise ValueError('Frozen exclusion amendment changed')
        rows = eligible_rows(rows, json.loads(exclusion_path.read_text()))
    elif m.get('exclusions_sha256') or m.get('n_excluded', 0):
        raise ValueError('Exclusions require the amended protocol version')
    if (m.get('n_source_markets', n_source) != n_source
            or m.get('n_excluded', 0) != n_source-len(rows)
            or m['n_markets'] != len(rows)
            or m['n_prompts'] != len(rows)*len(BRANCHES)
            or m.get('planned_forecasts',len(rows)*len(BRANCHES)*len(SYSTEMS)*len(REPORTS)*DECODING['n'])
               != len(rows)*len(BRANCHES)*len(SYSTEMS)*len(REPORTS)*DECODING['n']):
        raise ValueError('Frozen denominator disagrees with eligible roster')
    plan = read_jsonl(directory/'plan.jsonl')
    if plan != make_plan(rows, read_jsonl(m['packets_path'])):
        raise ValueError('Plan is not the exact compiled intervention set')
    if m['decoding'] != DECODING or m['branches'] != list(BRANCHES) or m['systems'] != list(SYSTEMS):
        raise ValueError('Evaluation roster/settings changed')
    if set(m['roster']) != set(REPORTS):
        raise ValueError('Model roster changed')
    if m.get('checkpoint_lineage') == 'reproduction_20261106':
        if m['roster'] != replication_inventory():
            raise ValueError('Replication checkpoints or provenance changed')
        return plan, m
    if m.get('checkpoint_lineage') != 'original':
        raise ValueError('Unknown checkpoint lineage')
    for key, report_name in REPORTS.items():
        spec = m['roster'][key]
        report_path = POLY/'reports'/report_name
        report = json.loads(report_path.read_text())
        if (sha(report_path) != spec['source_report_sha256']
                or spec['model_id'] != report['model'] or spec['template'] != TEMPLATES[key]
                or {s:d['expected_sha256'] for s,d in spec['adapters'].items()} != report['adapter_sha256']):
            raise ValueError('Checkpoint identities disagree with the historical results')
    return plan, m


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare'); prep.add_argument('--out', type=Path, required=True)
    comp = sub.add_parser('compile'); comp.add_argument('--packets', type=Path, required=True)
    comp.add_argument('--out', type=Path, required=True)
    comp.add_argument('--exclusions-json', type=Path, help='Explicit input-only exclusion amendment; eligible-market denominator is recorded')
    comp.add_argument('--replication-20261106', action='store_true',
        help='Use all nine verified final adapters from the authorized reproduction, with separate lineage')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.out)
    else:
        compile_plan(args.packets, args.out, args.replication_20261106, args.exclusions_json)
