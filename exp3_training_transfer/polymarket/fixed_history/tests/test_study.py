from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import study
import analyze
import run


def task(task_id='t1', event_id='e1'):
    return dict(task_id=task_id, event_id=event_id, series_id=None,
        template_key=task_id, question='Will A pass?', rules='Official decision.',
        decision_ts='2026-01-01T00:00:00Z', settlement_yes='SECRET_OUTCOME',
        reference='SECRET_REFERENCE', market_close_ts='SECRET_FUTURE_TIME',
        input='Question: Will A pass?\nResolution rules: Official decision.\n'
              'Forecast cutoff: 2026-01-01\nGenuine pre-cutoff YES closing prices:\n'
              '- 2025-12-31: 0.4000\n\nReturn exactly one JSON object: {"yes_prob": 0.5}\n/no_think')


def packet(task_id='t1'):
    return dict(task_id=task_id, supportive='Supportive test report.',
        opposing='Opposing test report.', orthogonal='Topical test report.',
        private_rationales={'supportive':'PRIVATE_REASON'},
        review=dict(status='reviewed', provenance='TEST_FIXTURE_ONLY', outcome_blinded=True,
            assessments={b:dict(direction=d, novel=True, announces_resolution=False)
                for b,d in [('supportive','increase'),('opposing','decrease'),('orthogonal','unchanged')]}))


def test_whitelist_does_not_expose_outcomes_or_reference():
    exported = json.dumps(study.generation_input(task())) + study.generation_prompt(task())
    assert 'SECRET_' not in exported
    assert 'settlement_yes' not in exported


def test_all_branches_preserve_exact_history_and_hide_labels():
    row = task(); plan = study.make_plan([row], [packet()])
    context, ending = study.protected_context(row)
    assert len(plan) == 5
    assert len({p['context_sha256'] for p in plan}) == 1
    for p in plan:
        assert p['prompt'].startswith(context+'\n\n')
        assert p['prompt'].endswith(ending)
        assert 'PRIVATE_REASON' not in p['prompt']
        assert 'SECRET_' not in p['prompt']
        assert p['prompt_sha256'] == study.text_sha(p['prompt'])
    repeated = next(p for p in plan if p['branch']=='repeated')['prompt']
    assert repeated.count('- 2025-12-31: 0.4000') == 2
    assert 'not an additional observation' in repeated


def test_materials_require_complete_actual_review():
    bad = packet(); bad['review']['status']='pending'
    with pytest.raises(ValueError, match='review'):
        study.make_plan([task()], [bad])
    bad=packet(); bad['review']['assessments']['supportive']['direction']='decrease'
    with pytest.raises(ValueError, match='assessment'):
        study.make_plan([task()], [bad])
    with pytest.raises(ValueError, match='exactly once'):
        study.make_plan([task()], [packet(), packet()])


def test_zero_missing_and_wrong_direction_fail_unconditional_success():
    assert analyze.metrics(dict(none=.5,supportive=.5,opposing=.4))['paired_success']==0
    assert analyze.metrics(dict(none=.5,supportive=.6))['paired_success']==0
    assert analyze.metrics(dict(none=None,supportive=.6,opposing=.4))['paired_success']==0
    assert analyze.metrics(dict(none=.5,supportive=.4,opposing=.3))['paired_success']==0
    m=analyze.metrics(dict(none=.5,supportive=.51,opposing=.49))
    assert m['paired_success']==1
    assert m['paired_success_1pp']==1
    assert m['paired_success_3pp']==0


def test_equal_calibration_shift_does_not_improve_news_response():
    p=dict(none=.5,supportive=.6,opposing=.4,orthogonal=.5,repeated=.5)
    shifted={k:v+.1 for k,v in p.items()}
    a,b=analyze.metrics(p),analyze.metrics(shifted)
    for key in a:
        assert a[key] == pytest.approx(b[key])


def records(plan, system, probabilities):
    return [dict(system=system, task_id=r['task_id'], branch=r['branch'],
        prompt_sha256=r['prompt_sha256'], probability=probabilities[r['branch']],
        draws=[probabilities[r['branch']]]*5) for r in plan]


def test_seed_success_is_averaged_without_ensembling_and_missing_models_remain():
    plan=study.make_plan([task()], [packet()])
    good=dict(none=.5,supportive=.75,opposing=.25,orthogonal=.5,repeated=.5)
    bad=dict(none=.5,supportive=.25,opposing=.75,orthogonal=.5,repeated=.5)
    raw=records(plan,'base',bad)+records(plan,'seed_42',good)+records(plan,'seed_43',bad)+records(plan,'seed_44',bad)
    result=analyze.analyze(plan, {'qwen3_4b':raw}, repetitions=30)
    primary=result['models']['qwen3_4b']['comparisons']['paired_success']
    assert primary['trained_mean']['estimate']==pytest.approx(1/3)
    assert result['models']['qwen3_8b']['n_recorded_branches']==0
    assert result['models']['qwen3_8b']['systems']['base']['orthogonal_stability_below_2pp'] is None


def test_corrupted_or_duplicate_response_cannot_enter_analysis():
    plan=study.make_plan([task()], [packet()])
    good=dict(none=.5,supportive=.75,opposing=.25,orthogonal=.5,repeated=.5)
    raw=records(plan,'base',good)
    with pytest.raises(ValueError, match='Duplicate'):
        analyze.analyze(plan, {'qwen3_4b':raw+[raw[0]]}, repetitions=10)
    raw[0]['probability']=.75
    with pytest.raises(ValueError, match='Aggregate'):
        analyze.analyze(plan, {'qwen3_4b':raw}, repetitions=10)


def test_bootstrap_keeps_connected_markets_together():
    rows=[task('t1','e1'), task('t2','e1'), task('t3','e2')]
    weights=analyze.bootstrap_weights(rows, 100)
    assert (weights[:,0]==weights[:,1]).all()
    assert (weights[:,0]!=weights[:,2]).any()


def test_restored_adapters_must_match_original_hash(tmp_path):
    directory=tmp_path/'adapter'; directory.mkdir()
    (directory/'adapter_model.safetensors').write_bytes(b'correct fixture')
    (directory/'adapter_config.json').write_text('{"r":32}')
    spec={'adapters':{str(s):dict(local_path=str(directory),expected_sha256=study.sha(directory/'adapter_model.safetensors')) for s in study.SEEDS}}
    assert len(run.adapter_paths(spec, {}))==3
    (directory/'adapter_model.safetensors').write_bytes(b'wrong checkpoint')
    with pytest.raises(ValueError, match='hash mismatch'):
        run.adapter_paths(spec, {})


def test_new_outputs_never_overwrite_prior_artifacts(tmp_path):
    path=tmp_path/'manifest.json'
    study.write_new(path, {'version':1})
    with pytest.raises(FileExistsError):
        study.write_new(path, {'version':2})
    assert json.loads(path.read_text())=={'version':1}


def exclusion_for(row):
    return dict(schema_version='fixed_history_input_exclusions_v1',basis='original_context_only',
        target_model_outputs_used=False,outcome_fields_used=False,
        policy_authorization='user_selected_input_only_exclusion',
        excluded=[dict(task_id=row['task_id'],original_input_sha256=study.text_sha(row['input']),
            defect='conflicting_resolution_jurisdiction',reason='Synthetic fixture only',
            evidence_quotes=['Question: Will A pass?'])])


def test_input_exclusions_reject_wrong_hash_unquoted_basis_and_outcome_selection():
    rows=[task('keep'),task('exclude')];record=exclusion_for(rows[1])
    assert [r['task_id'] for r in study.eligible_rows(rows,record)]==['keep']
    for change in ('hash','quote','duplicate','outcome','unreviewed'):
        bad=copy.deepcopy(record)
        if change=='hash':bad['excluded'][0]['original_input_sha256']='wrong'
        if change=='quote':bad['excluded'][0]['evidence_quotes']=['Not in original input']
        if change=='duplicate':bad['excluded'].append(copy.deepcopy(bad['excluded'][0]))
        if change=='outcome':bad['target_model_outputs_used']=True
        if change=='unreviewed':bad['excluded'][0]['defect']='failed_material_review'
        with pytest.raises(ValueError):study.eligible_rows(rows,bad)


def test_amended_plan_freezes_exclusions_and_correct_denominator(tmp_path,monkeypatch):
    rows=[task('keep','e1'),task('exclude','e2')]
    source={'hashes':{'test_tasks_sha256':'fixture_source'}}
    monkeypatch.setattr(study,'validate_holdout',lambda:(rows,source))
    roster={key:{} for key in study.REPORTS}
    monkeypatch.setattr(study,'replication_inventory',lambda:roster)
    packets=tmp_path/'packets.jsonl';study.write_new(packets,[packet('keep')],lines=True)
    exclusions=tmp_path/'exclusions_input.json';study.write_new(exclusions,exclusion_for(rows[1]))
    out=tmp_path/'plan';study.compile_plan(packets,out,True,exclusions)
    plan,manifest=study.load_plan(out)
    assert manifest['protocol_version']==study.FILTERED_VERSION
    assert (manifest['n_source_markets'],manifest['n_excluded'],manifest['n_markets'])==(2,1,1)
    assert len(plan)==5 and manifest['planned_forecasts']==300
    assert all(p['prompt'].startswith(study.protected_context(rows[0])[0]) for p in plan)
    result=analyze.analyze(plan,{},repetitions=20)
    assert result['n_markets']==1
    assert result['models']['qwen3_4b']['systems']['base']['paired_success']['estimate']==0
    bad=dict(manifest);bad['n_markets']=2
    (out/'manifest.json').write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='denominator'):study.load_plan(out)
    (out/'manifest.json').write_text(json.dumps(manifest))
    (out/'exclusions.json').write_text('{}')
    with pytest.raises(ValueError,match='exclusion'):study.load_plan(out)
