"""Regression checks for starting finished systems without shrinking the roster."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import incremental as inc
import study
from test_study import task, packet


def fixture_checkpoint(tmp_path):
    campaign=tmp_path/'campaign'
    root=campaign/'reports/full_qwen3_4b_seed42_j123'
    adapter=root/'saved_models/step_00301'
    adapter.mkdir(parents=True)
    (adapter/'adapter_model.safetensors').write_bytes(b'fixture weights')
    study.write_new(adapter/'adapter_config.json',{'r':32})
    study.write_new(root/'base_manifest.json',{'fixture':'base'})
    data=tmp_path/'data/exp3b_registered/manifest.json'
    data.parent.mkdir(parents=True)
    study.write_new(data,{'fixture':'data'})
    (root/'dataset_manifest.json').write_bytes(data.read_bytes())
    done=dict(status='complete',final_step=301,final_adapter=str(adapter),adapter_sha256=study.sha(adapter/'adapter_model.safetensors'))
    study.write_new(root/'completion.json',done)
    spec=dict(base=inc.artifact(root/'base_manifest.json'),training_jobs={'42':'123','43':'124','44':'125'})
    return campaign,root,adapter,spec


def test_base_has_no_training_dependency(tmp_path):
    assert inc.resolve_adapter({},'qwen3_4b','base',tmp_path/'nonexistent') is None


def test_one_finished_seed_does_not_wait_for_other_seeds(tmp_path):
    campaign,root,adapter,spec=fixture_checkpoint(tmp_path)
    result=inc.resolve_adapter(spec,'qwen3_4b','seed_42',campaign)
    assert result['path']==str(adapter) and result['final_step']==301
    with pytest.raises(ValueError,match='has not completed'):
        inc.resolve_adapter(spec,'qwen3_4b','seed_43',campaign)


@pytest.mark.parametrize('corruption',['step','weights','base','data','path'])
def test_ready_seed_still_checks_its_own_provenance(tmp_path,corruption):
    campaign,root,adapter,spec=fixture_checkpoint(tmp_path)
    done=inc.read(root/'completion.json')
    if corruption=='step':done['final_step']=299
    if corruption=='path':done['final_adapter']=str(tmp_path/'other_adapter')
    if corruption=='weights':(adapter/'adapter_model.safetensors').write_bytes(b'wrong')
    if corruption=='base':(root/'base_manifest.json').write_text('{}')
    if corruption=='data':(root/'dataset_manifest.json').write_text('{}')
    (root/'completion.json').write_text(json.dumps(done))
    with pytest.raises(ValueError):inc.resolve_adapter(spec,'qwen3_4b','seed_42',campaign)


def test_resume_retains_invalid_draws_and_rejects_duplicates_or_changed_values():
    plan=study.make_plan([task()],[packet()]);p=plan[0]
    record=dict(task_id=p['task_id'],branch=p['branch'],system='seed_42',prompt_sha256=p['prompt_sha256'],
        draws=[.5,None,.5,.5,.5],responses=['{"yes_prob":0.5}','invalid','{"yes_prob":0.5}','{"yes_prob":0.5}','{"yes_prob":0.5}'],probability=None)
    assert len(inc.validate_records([record],plan,'seed_42'))==1
    with pytest.raises(ValueError,match='Duplicate'):inc.validate_records([record,record],plan,'seed_42')
    with pytest.raises(ValueError,match='unplanned'):inc.validate_records([record],plan,'seed_43')
    changed=copy.deepcopy(record);changed['probability']=.5
    with pytest.raises(ValueError,match='Aggregate'):inc.validate_records([changed],plan,'seed_42')


def test_final_analysis_cannot_silently_drop_pending_systems(tmp_path,monkeypatch):
    monkeypatch.setattr(inc,'load',lambda _: ([],{'roster':{k:{} for k in study.REPORTS}}))
    with pytest.raises(ValueError,match='all planned systems') as error:
        inc.analyze_all(tmp_path,tmp_path,tmp_path/'analysis.json')
    assert all(k+'/'+s in str(error.value) for k in study.REPORTS for s in study.SYSTEMS)
    assert not (tmp_path/'analysis.json').exists()
