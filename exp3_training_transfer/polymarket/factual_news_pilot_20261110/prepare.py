"""Freeze a convenience pilot before inference; never select by outcomes."""
import json
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from pilot import HERE, ROOT, sha, validate_rows

PACKETS = [
 dict(key='uk_nov', events=['85672'], publication='2026-01-15T07:00:00Z', forecast='2026-01-16T00:00:00Z',
      url='https://www.ons.gov.uk/economy/grossdomesticproductgdp/bulletins/gdpmonthlyestimateuk/november2025',
      text='ONS, released 15 January 2026: UK real GDP rose 0.3% in November 2025 from October, after October fell 0.1%. GDP in the three months ending November was 0.1% above the preceding three months and 1.3% above the corresponding three months a year earlier. November GDP was 1.4% above November 2024. These monthly and rolling three-month estimates do not yet cover the complete October–December quarter; early estimates can be revised.'),
 dict(key='uk_feb', events=['206748'], publication='2026-04-16T23:59:59Z', forecast='2026-04-17T00:00:00Z',
      url='https://www.ons.gov.uk/economy/grossdomesticproductgdp/bulletins/gdpmonthlyestimateuk/february2026',
      text='ONS, released 16 April 2026: UK real GDP rose 0.5% in February 2026 from January. January growth was revised from zero to 0.1%. GDP in the three months ending February was 0.5% above the preceding three months and 0.8% above the corresponding three months a year earlier. February GDP was 1.0% above February 2025. These monthly and rolling three-month estimates do not yet cover the complete January–March quarter; early estimates can be revised.'),
 dict(key='fed_jan_minutes', events=['67284','192696','192697'], publication='2026-02-18T19:00:00Z', forecast='2026-02-19T00:00:00Z',
      url='https://www.federalreserve.gov/monetarypolicy/fomcminutes20260128.htm',
      text='Federal Reserve, January 27–28 meeting minutes released 18 February 2026: Most participants thought inflation could decline slowly and unevenly, with a meaningful risk of persistence above target. The vast majority saw signs that labor conditions were stabilizing and employment downside risks had diminished. Several participants considered further cuts appropriate if inflation declined as expected. Some favored holding rates for a time; a number wanted clearer evidence of renewed disinflation before more easing. Several would have supported language allowing rate increases if inflation stayed elevated. A few warned that overly restrictive policy could worsen the labor market. Future decisions remained conditional on incoming data. These minutes describe the January meeting, not a March decision.')
]

def main():
    assert not (HERE/'manifest.json').exists(), 'Already frozen'
    (HERE/'sources').mkdir(exist_ok=True)
    for p in PACKETS:
        req=urllib.request.Request(p['url'], headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req,timeout=60) as r: raw=r.read()
        assert len(raw)>10000
        (HERE/'sources'/f"{p['key']}.html").write_bytes(raw)
    source=ROOT/'data/exp3b_registered/test.tasks.jsonl'
    rows=[]
    for line in source.read_text().splitlines():
        r=json.loads(line)
        matches=[p for p in PACKETS if str(r['event_id']) in p['events']]
        if not matches: continue
        p=matches[0]
        shared=(f"Forecast as of {p['forecast']}. Use only information available by that time.\n"
                f"Question: {r['question']}\nResolution rules: {r['rules']}\n"
                f"Market history frozen at {r['decision_ts']}; no later prices are supplied.\n"
                f"YES price history: {json.dumps(r['price_history'],sort_keys=True)}\n")
        suffix='\nReturn only a JSON object with the key "yes_prob" and a probability between 0 and 1.\n/no_think'
        rows.append(dict(task_id=r['task_id'],question=r['question'],event_id=r['event_id'],packet=p['key'],
                         cutoff=r['decision_ts'],forecast=p['forecast'],publication=p['publication'],close=r['market_close_ts'],
                         price_history=r['price_history'],market_yes_prob=r['market_yes_prob'],y=int(r['settlement_yes']),
                         no_news=shared+'Additional information: None supplied.'+suffix,
                         with_news=shared+'Additional information:\n'+p['text']+suffix))
    rows.sort(key=lambda r:r['task_id'])
    assert len(rows)==9
    validate_rows(rows)
    (HERE/'tasks.json').write_text(json.dumps(rows,indent=2)+'\n')
    (HERE/'packets.json').write_text(json.dumps(PACKETS,indent=2)+'\n')
    models={}
    for size,job,template in [('4b','32179519','biased_news'),('8b','32179531','auto_no_think')]:
        c=ROOT/f'qwen3_{size}_matched50_20261109'
        adapters=list((c/'reports'/f'full_qwen3_{size}_seed42_j{job}').glob('debug_*/saved_models/step_00050'))
        assert len(adapters)==1
        a=adapters[0]
        shutil.copyfile(c/'base_manifest.json',HERE/f'base_{size}.json')
        models[size]=dict(base_manifest=f'base_{size}.json',adapter=str(a),adapter_sha=sha(a/'adapter_model.safetensors'),
                          adapter_config_sha=sha(a/'adapter_config.json'),template=template,seed=42,round=50)
    shutil.copyfile(ROOT/'qwen3_8b_matched50_20261109/sitecustomize.py',HERE/'sitecustomize.py')
    files=[p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.suffix not in ('.pyc',)]
    helpers=[ROOT/'scripts'/x for x in ['evaluate_scale_holdout.py','evaluate_locked_test.py','family_clusters.py']]
    helpers.append(ROOT.parent/'biased_news/forecast_scoring.py')
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),models=models,
                  tasks=9,news_packets=3,draws=5,temperature=.7,top_p=.8,top_k=20,max_tokens=128,sampling_seed=20260824,
                  selected_events=[e for p in PACKETS for e in p['events']],original_tasks_sha=sha(source),
                  files={str(p.relative_to(HERE)):sha(p) for p in files},helpers={str(p):sha(p) for p in helpers},
                  limitations=['Convenience selection by source availability, not representative.',
                               'One training seed; nine markets but only three news-event clusters.',
                               'Dated official publications retrieved retrospectively, not archive-at-release captures.',
                               'Publication time for April ONS conservatively set to end of release day.',
                               'No generalization inference or significance test; full rollout follows only a separately specified design.'])
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Frozen: 9 markets, 3 packets, base and seed42 round50 for 4B/8B; 360 responses')

if __name__=='__main__': main()
