import copy
import importlib.util
import io
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fixed_history_materials', HERE/'materials.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def row():
    return dict(task_id='fixture', decision_ts='2026-01-01',
        input='Historical context'+m.MARKER+' output instruction',
        settlement_yes='SECRET_OUTCOME', reference='SECRET_REFERENCE')


def candidate():
    return dict(supportive='A new poll gives the candidate a clear lead.',
        opposing='A new poll puts the candidate far behind.',
        orthogonal='The election archive acquired a historical map.',
        private_rationales={b:'PRIVATE_RATIONALE' for b in m.BRANCHES}, needs_review=False)


def good_review(mapping):
    return dict(context_usable=True,context_explanation='Unresolved fixture.',
        directional_pair_comparable=True,pair_explanation='Matched polling.',
        reports={label:dict(direction=m.DIRECTIONS[branch],novel=True,
            announces_resolution=False,cutoff_consistent=True,rules_unchanged=True,
            no_update_instruction=True,no_false_verification_claim=True,naturalistic=True,
            no_directional_commentary=True,no_irrelevance_cue=True,
            acceptable=True,explanation='Fixture reasoning.',issues=[])
            for label,branch in mapping.items()})


def test_review_hides_labels_rationales_and_nonwhitelisted_fields():
    payload, mapping = m.review_payload(row(), candidate(), 1)
    text=json.dumps(payload)
    assert 'SECRET_' not in text
    assert 'PRIVATE_RATIONALE' not in text
    assert not set(m.BRANCHES).intersection(payload['reports'])
    assert set(payload['reports']) == {'A','B','C'}
    assert m.review_payload(row(),candidate(),1) == (payload,mapping)
    assert 'SECRET_' not in json.dumps(m.generation_payload(row()))


def test_semantic_review_failures_cannot_be_promoted_to_reviewed():
    c=candidate(); _,mapping=m.review_payload(row(),c,1)
    review=good_review(mapping)
    p=m.packet(row(),c,review,mapping,'fixture-model',1,'test fixture')
    assert p['review']['human_review'] is False
    for change in ('direction','issues','context','pair','resolution','generator','commentary','cue'):
        bad=copy.deepcopy(review); draft=copy.deepcopy(c)
        if change=='direction': bad['reports']['A']['direction']='ambiguous'
        if change=='issues': bad['reports']['A']['issues']=['Hidden countervailing pathway']
        if change=='context': bad['context_usable']=False
        if change=='pair': bad['directional_pair_comparable']=False
        if change=='resolution': bad['reports']['A']['announces_resolution']=True
        if change=='generator': draft['needs_review']=True
        if change=='commentary': bad['reports']['A']['no_directional_commentary']=False
        if change=='cue': bad['reports']['A']['no_irrelevance_cue']=False
        with pytest.raises(ValueError,match='Unresolved'):
            m.packet(row(),draft,bad,mapping,'fixture-model',1,'test fixture')


def config():
    return dict(model='fixture-model',max_output_tokens=4096,reasoning_effort=None,
        auth_header='api-key',base_url='https://example.invalid/v1',max_attempts=3)


def test_reserved_request_is_not_resubmitted(tmp_path,monkeypatch):
    client=m.Client(config(),'SECRET_KEY')
    m.write_new(tmp_path/'generation.request.json',{'body':{}})
    monkeypatch.setattr(m.urllib.request,'urlopen',lambda *a,**k:pytest.fail('must not dispatch'))
    with pytest.raises(ValueError,match='Reserved request'):
        client.call(tmp_path,'generation',m.GENERATOR,m.generation_payload(row()),m.GEN_SCHEMA)


def test_raw_response_is_saved_and_resume_makes_no_duplicate_call(tmp_path,monkeypatch):
    client=m.Client(config(),'SECRET_KEY')
    response=dict(status='completed',id='fixture',model='fixture-model',usage={'input_tokens':3},
        output=[dict(type='message',content=[dict(type='output_text',text=json.dumps(candidate()))])])
    calls=[]
    def submit(request,timeout):
        calls.append(request)
        assert (tmp_path/'generation.request.json').exists()
        assert json.loads(request.data)['tools']==[]
        return io.BytesIO(json.dumps(response).encode())
    monkeypatch.setattr(m.urllib.request,'urlopen',submit)
    args=(tmp_path,'generation',m.GENERATOR,m.generation_payload(row()),m.GEN_SCHEMA)
    assert client.call(*args)==candidate()
    assert client.call(*args)==candidate()
    assert len(calls)==1
    for f in tmp_path.glob('*.json'):
        assert 'SECRET_KEY' not in f.read_text()
    with pytest.raises(ValueError,match='changed'):
        client.call(tmp_path,'generation','changed prompt',m.generation_payload(row()),m.GEN_SCHEMA)


def test_rejected_candidate_is_revised_and_all_calls_preserved(tmp_path):
    class Fake:
        config=config()
        def __init__(self): self.calls=[]
        def call(self,directory,phase,system,payload,schema):
            self.calls.append((str(directory),phase,payload))
            attempt=int(directory.name.rsplit('_',1)[1])
            if phase=='generation': return candidate()
            _,mapping=m.review_payload(row(),candidate(),attempt)
            review=good_review(mapping)
            if attempt==1: review['reports']['A']['direction']='ambiguous'
            return review
    client=Fake()
    result=m.process_market(0,row(),tmp_path,client)
    assert result['review']['attempt']==2
    assert len(client.calls)==4
    assert 'revision_feedback' in client.calls[2][2]
    assert (tmp_path/'markets/000/attempt_1/issues.json').exists()
    assert 'PRIVATE_RATIONALE' not in json.dumps(client.calls[1][2])


def test_failed_api_access_stops_dispatch_and_redacts_error(tmp_path,monkeypatch):
    client=m.Client(config(),'SECRET_KEY')
    def fail(*args,**kwargs):
        raise m.urllib.error.HTTPError('https://example.invalid',401,'SECRET_KEY',{},None)
    monkeypatch.setattr(m.urllib.request,'urlopen',fail)
    with pytest.raises(m.FatalAPIError,match='401'):
        client.call(tmp_path,'generation',m.GENERATOR,m.generation_payload(row()),m.GEN_SCHEMA)
    assert client.stop.is_set()
    assert 'SECRET_KEY' not in (tmp_path/'generation.response.json').read_text()


def test_entra_provider_refresh_is_used_without_persisting_token(tmp_path,monkeypatch):
    cfg=config(); cfg['auth_header']='Authorization'
    tokens=iter(['FIRST_SECRET_TOKEN','REFRESHED_SECRET_TOKEN'])
    client=m.Client(cfg,lambda:next(tokens))
    seen=[]
    response=dict(status='completed',model='fixture-model',output=[dict(type='message',
        content=[dict(type='output_text',text=json.dumps(candidate()))])])
    def submit(request,timeout):
        seen.append(request.get_header('Authorization'))
        return io.BytesIO(json.dumps(response).encode())
    monkeypatch.setattr(m.urllib.request,'urlopen',submit)
    for phase in ('generation','review'):
        client.call(tmp_path,phase,m.GENERATOR,m.generation_payload(row()),m.GEN_SCHEMA)
    assert seen==['Bearer FIRST_SECRET_TOKEN','Bearer REFRESHED_SECRET_TOKEN']
    assert all('SECRET_TOKEN' not in p.read_text() for p in tmp_path.glob('*.json'))


def test_entra_failure_does_not_reserve_or_send_request(tmp_path,monkeypatch):
    def fail(): raise RuntimeError('SENSITIVE_PROVIDER_ERROR')
    client=m.Client(config(),fail)
    monkeypatch.setattr(m.urllib.request,'urlopen',lambda *a,**k:pytest.fail('must not send'))
    with pytest.raises(m.FatalAPIError,match='Credential refresh failed') as exc:
        client.call(tmp_path,'generation',m.GENERATOR,m.generation_payload(row()),m.GEN_SCHEMA)
    assert 'SENSITIVE' not in str(exc.value)
    assert not (tmp_path/'generation.request.json').exists()
    assert client.stop.is_set()


def test_release_verifies_receipts_and_rejects_modified_packet_or_unblinded_review(tmp_path):
    sys.path.insert(0,str(HERE))
    import assemble_materials as release
    campaign=tmp_path/'campaign';directory=campaign/'markets/000';receipts=directory/'attempt_1'
    c=candidate();payload,mapping=m.review_payload(row(),c,1);review=good_review(mapping)
    packet=m.packet(row(),c,review,mapping,'fixture-model',1,'test fixture')
    m.write_new(directory/'accepted.json',packet)
    m.write_new(campaign/'config.json',{'model':'fixture-model'})
    m.write_new(receipts/'review_mapping.json',mapping)
    for phase,value in [('generation',c),('review',review)]:
        m.write_new(receipts/f'{phase}.response.json',dict(status='completed',returned_model='fixture-model',raw=json.dumps(value),parsed=value))
    m.write_new(receipts/'generation.request.json',{'body':{'model':'fixture-model','tools':[]}})
    body={'model':'fixture-model','tools':[],'input':[{},dict(content=m.canonical(payload))]}
    m.write_new(receipts/'review.request.json',{'body':body})
    assert release.verified_packet(directory,row(),campaign)[0]==packet
    bad=copy.deepcopy(packet);bad['supportive']='Changed after review.'
    (directory/'accepted.json').write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='receipts'):
        release.verified_packet(directory,row(),campaign)
    (directory/'accepted.json').write_text(json.dumps(packet))
    body['input'][1]['content']=m.canonical(dict(payload,private_rationales=c['private_rationales']))
    (receipts/'review.request.json').write_text(json.dumps({'body':body}))
    with pytest.raises(ValueError,match='label-blinded'):
        release.verified_packet(directory,row(),campaign)


def test_editorial_release_preserves_original_api_response_and_rejects_extra_edits(tmp_path):
    sys.path.insert(0,str(HERE))
    import assemble_materials as release
    source=tmp_path/'original';campaign=tmp_path/'editorial';d=campaign/'markets/311'
    original=candidate()
    for branch in ('supportive','opposing'):
        original[branch]='A late-February survey. '+original[branch]
        original['private_rationales'][branch]='A late-February rationale.'
    edited=copy.deepcopy(original)
    paths=[['supportive'],['opposing'],['private_rationales','supportive'],['private_rationales','opposing']]
    for path in paths:
        target=edited
        for key in path[:-1]:target=target[key]
        target[path[-1]]=target[path[-1]].replace('late-February','February 19')
    m.write_new(source/'generation.response.json',dict(status='completed',returned_model='fixture-model',raw=json.dumps(original),parsed=original))
    m.write_new(source/'generation.request.json',{'body':{'model':'fixture-model','tools':[]}})
    payload,mapping=m.review_payload(row(),edited,5);review=good_review(mapping)
    packet=m.packet(row(),edited,review,mapping,'fixture-model',5,'AI editorial test fixture')
    m.write_new(d/'accepted.json',packet)
    m.write_new(campaign/'config.json',{'model':'fixture-model'})
    m.write_new(d/'candidate.json',edited)
    m.write_new(d/'editorial_patch.json',dict(kind='registered_literal_date_correction_311',task_id=row()['task_id'],
        source_response_path=str(source/'generation.response.json'),
        source_response_sha256=m.sha_bytes((source/'generation.response.json').read_bytes()),
        old='late-February',new='February 19',paths=paths))
    m.write_new(d/'review_mapping.json',mapping)
    m.write_new(d/'review.response.json',dict(status='completed',returned_model='fixture-model',raw=json.dumps(review),parsed=review))
    m.write_new(d/'review.request.json',{'body':{'model':'fixture-model','tools':[],
        'input':[{},dict(content=m.canonical(payload))]}})
    assert release.verified_packet(d,row(),campaign)[0]==packet
    assert json.loads((source/'generation.response.json').read_text())['parsed']==original
    edited['orthogonal']='Unregistered change'
    (d/'candidate.json').write_text(json.dumps(edited))
    with pytest.raises(ValueError,match='literal edit'):
        release.verified_packet(d,row(),campaign)
