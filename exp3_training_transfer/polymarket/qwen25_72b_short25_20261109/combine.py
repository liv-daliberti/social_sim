"""Append the separately labeled Qwen2.5 result to the completed Qwen3 report."""
import copy
import json
from pathlib import Path
import extension as ext


def main():
    ext.validate()
    qwen3_path=ext.HERE.parent/'qwen_scaling25_20261109/results.json'
    extra_path=ext.HERE/'results/analysis.json'
    original=ext.read(qwen3_path)
    extra=ext.read(extra_path)
    assert original['status']=='complete_exploratory'
    assert original['training_rounds']==25 and original['seeds']==[42,43,44]
    assert set(original['models'])=={'qwen3_4b','qwen3_8b','qwen3_14b','qwen3_32b'}
    assert extra['status']=='complete_exploratory_extension'
    assert extra['registration']==ext.artifact(ext.HERE/'registration.json')
    assert extra['models'][ext.MODEL_KEY]['n_recorded_branches']==6320
    for system in ext.study.SYSTEMS:
        folder=ext.HERE/'results'/system
        assert extra['sources'][system]==ext.artifact(folder/'completion.json')
        done=ext.read(folder/'completion.json')
        assert done['responses_sha256']==ext.study.sha(folder/'responses.jsonl')
        assert done['manifest_sha256']==ext.study.sha(folder/'manifest.json')
        historical=ext.read(folder/'historical/completion.json')
        assert historical['status']=='complete'
        for name,digest in historical['files_sha256'].items():
            assert ext.study.sha(folder/'historical'/name)==digest
    result=copy.deepcopy(original)
    result['models'][ext.MODEL_KEY]=extra['models'][ext.MODEL_KEY]
    result['historical'][ext.MODEL_KEY]=extra['historical']
    result['sources']['qwen3_combined']=ext.artifact(qwen3_path)
    result['sources'][ext.MODEL_KEY]=ext.artifact(extra_path)
    result['comparison_groups']={'qwen3':list(original['models']),'cross_generation_addition':[ext.MODEL_KEY]}
    result['qwen25_registration']=ext.artifact(ext.HERE/'registration.json')
    result['note']='Four Qwen3 sizes plus Qwen2.5-72B-Instruct; 15 trained runs, three seeds each, 25 rounds. Exploratory cross-generation comparison, not pure parameter scaling. Templates and hardware topology differ. Intervals conditional on the three seeds; no cross-model or sequential-look adjustment.'
    ext.study.write_new(ext.HERE/'combined_results.json',result)
    print(json.dumps({k:v['comparisons']['paired_success'] for k,v in result['models'].items()},indent=2))


if __name__=='__main__':main()
