"""Final exploratory comparison, requiring base and all three completed seeds."""
from pathlib import Path
import json
import extension as ext
import study
import analyze


def main():
    plan,m=ext.load(ext.HERE);records=[];sources={};spec=m['roster'][ext.MODEL_KEY]
    for system in study.SYSTEMS:
        d=ext.HERE/'results'/system
        meta=ext.read(d/'manifest.json');done=ext.read(d/'completion.json')
        if (done['status']!='complete' or meta['system']!=system or meta['model_key']!=ext.MODEL_KEY
                or meta['plan_manifest_sha256']!=study.sha(ext.HERE/'manifest.json')
                or meta['decoding']!=study.DECODING or meta['execution']!=ext.EXECUTION
                or meta['checkpoint']!=ext.resolve_adapter(spec,ext.MODEL_KEY,system)
                or meta['base_manifest_sha256']!=spec['base']['sha256']):
            raise ValueError('System provenance mismatch')
        if done['responses_sha256']!=study.sha(d/'responses.jsonl') or done['manifest_sha256']!=study.sha(d/'manifest.json'):
            raise ValueError('Completed outputs changed')
        rows=study.read_jsonl(d/'responses.jsonl')
        if len(ext.validate_records(rows,plan,system,meta['rendered_prompt_hashes']))!=len(plan):raise ValueError('Missing prompts')
        records.extend(rows);sources[system]=ext.artifact(d/'completion.json')
    analyze.REPORTS=(ext.MODEL_KEY,)
    result=analyze.analyze(plan,{ext.MODEL_KEY:records})
    result.update(status='complete_exploratory_extension',protocol_version=ext.VERSION,
        sources=sources,registration=ext.artifact(ext.HERE/'registration.json'),
        note='Model chosen after inspecting earlier Llama results. Both model size and version change. Intervals are exploratory; the inherited three-family adjustment does not confer confirmatory status.')
    study.write_new(ext.HERE/'results/analysis.json',result)
    print(json.dumps(result['models'][ext.MODEL_KEY]['comparisons']['paired_success'],indent=2))


if __name__=='__main__':main()
