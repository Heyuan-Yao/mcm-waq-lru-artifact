"""Exact ID-based hit audit and synthetic smoke; no conversation exports."""
import argparse
import collections
import json
import math
import re
import statistics
import time
import urllib.request
from pathlib import Path

ID = re.compile(r'exp2-s\d{5}-t\d{3}')


def traces(out):
    by_id = collections.defaultdict(list)
    for path in (out/'block-traces').glob('prefill-block-stats-*.jsonl'):
        with path.open() as stream:
            for line in stream:
                t = json.loads(line)
                match = ID.search(t['request_id'])
                if match:
                    by_id[match.group()].append(t)
    return by_id


def post(url, payload=None, headers=None):
    req = urllib.request.Request(url, data=json.dumps(payload or {}).encode(),
        headers={'Content-Type':'application/json', **(headers or {})}, method='POST')
    with urllib.request.urlopen(req, timeout=180) as response:
        raw = response.read()
        return json.loads(raw) if raw else {}


def smoke(out):
    rows = []
    context = ' '.join(f'Clause {i}: validate deterministic memory reuse carefully.' for i in range(100))
    for wi, workflow in enumerate(('w1','w2')):
        messages = [{'role':'user','content':context+' Say yes.'}]
        for turn in range(3):
            if turn == 1:
                messages += [{'role':'assistant','content':'Yes.'},
                             {'role':'user','content':'Confirm again.'}]
            if turn == 2:
                messages = [{'role':'user','content':context+' Say yes.'}]
            rid = f'exp2-s{90000+wi:05d}-t{turn:03d}'
            payload = dict(model='qwen3-32b', messages=messages, max_tokens=1,
                temperature=0, ignore_eos=True, stream=False,
                chat_template_kwargs={'enable_thinking':False},
                cache_salt=f'waq|{workflow}|smoke-{wi}-{int(turn==2)}')
            body = post('http://127.0.0.1:18000/v1/chat/completions',payload,
                        {'X-Experiment-Request-Id':rid})
            assert body['usage']['completion_tokens']==1, body.get('usage')
            rows.append(dict(experiment_request_id=rid,workflow=workflow,turn=turn,
                             prompt_tokens=body['usage']['prompt_tokens']))
    time.sleep(2)
    lookup = traces(out)
    for r in rows:
        ts = lookup[r['experiment_request_id']]
        assert len(ts)==1, (r, len(ts))
        t=ts[0]
        assert t['num_prompt_tokens']==r['prompt_tokens']
        assert t['physical_blocks']==math.ceil(r['prompt_tokens']/128)
        assert t['external_cpu_hit_tokens']==0
        assert t['local_hbm_hit_blocks'] <= r['prompt_tokens']//128
        assert (t['local_hbm_hit_blocks']>0) == (r['turn']==1), (r,t)
        r['hbm_hit_blocks']=t['local_hbm_hit_blocks']
    pools=[]
    for p in (out/'block-traces').glob('pool-*.jsonl'):
        with p.open() as stream:
            pools += [json.loads(x) for x in stream if 'pool_init' in x]
    assert len(pools)==1 and pools[0]['physical']==4608 and pools[0]['allocatable']==4607, pools
    result=dict(passed=True, tests=rows,pool=pools[0])
    (out/'smoke_passed.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def summary(out, output=None):
    request_path = out / 'requests.jsonl'
    if not request_path.exists():
        request_path = out / 'requests.numeric.jsonl'
    if not request_path.exists():
        raise FileNotFoundError(
            f"Neither requests.jsonl nor requests.numeric.jsonl exists in {out}"
        )
    with request_path.open() as stream:
        requests=[json.loads(x) for x in stream]
    lookup=traces(out)
    measured=[r for r in requests if not r.get('is_warmup')]
    errors=[]
    incomplete=[]
    matched=[]
    for r in measured:
        if r['status']!='ok': continue
        ts=lookup[r['experiment_request_id']]
        if len(ts)!=1:
            errors.append([r['experiment_request_id'],'trace_count',len(ts)]);continue
        t=ts[0]
        prompt_tokens=r.get('prompt_tokens')
        if prompt_tokens is None or r.get('first_token_latency_ms') is None or r.get('completion_tokens') is None:
            incomplete.append(r['experiment_request_id'])
        if (prompt_tokens is not None and t['num_prompt_tokens']!=prompt_tokens) or t['physical_blocks']!=math.ceil(t['num_prompt_tokens']/128):
            errors.append([r['experiment_request_id'],'prompt_or_block_mismatch'])
        if t['local_hbm_hit_blocks']>t['num_prompt_tokens']//128 or t['local_hbm_hit_token_remainder']!=0:
            errors.append([r['experiment_request_id'],'invalid_hit_alignment'])
        matched.append((r,t))

    def group(rs,pairs):
        denom=sum(t['physical_blocks'] for _,t in pairs)
        h=sum(t['local_hbm_hit_blocks'] for _,t in pairs)
        tt=sorted(r['first_token_latency_ms'] for r in rs
                  if r['status']=='ok' and r['first_token_latency_ms'] is not None)
        def quant(p):
            if not tt:return None
            x=(len(tt)-1)*p;lo=math.floor(x);hi=math.ceil(x)
            return tt[lo]+(tt[hi]-tt[lo])*(x-lo)
        return dict(attempted=len(rs),successful=sum(r['status']=='ok' for r in rs),
            incomplete_client_success=sum(r['experiment_request_id'] in incomplete for r in rs),
            ttft_observations=len(tt),
            failed=sum(r['status']!='ok' for r in rs),physical_blocks=denom,hbm_hit_blocks=h,
            hbm_hit_ratio=h/denom if denom else None,
            cpu_hit_tokens=sum(t['external_cpu_hit_tokens'] for _,t in pairs),
            ttft_ms=dict(mean=statistics.fmean(tt) if tt else None,p50=quant(.5),p95=quant(.95),p99=quant(.99)),
            clipped_intervals=sum(r.get('interarrival_clipped') is True for r in rs))
    result=dict(join_method='exact experiment request ID; no timestamp/length matching',
        audit_version='nullable-client-metadata-v2',
        incomplete_client_success_ids=incomplete,
        hit_denominator='physical blocks from uniquely joined server traces; includes incomplete client successes',
        validation_errors=errors, measurement=group(measured,matched),
        by_workflow={w:group([r for r in measured if r['workflow_id']==w],
                            [(r,t) for r,t in matched if r['workflow_id']==w]) for w in ('w1','w2')},
        all_trace_cpu_hit_tokens=sum(t['external_cpu_hit_tokens'] for ts in lookup.values() for t in ts))
    output = output or (out/'exact_hit_summary.reproduced.json')
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    assert not errors, errors[:3]
    assert result['all_trace_cpu_hit_tokens']==0
    assert result['measurement']['successful']>0
    assert result['measurement']['failed']/result['measurement']['attempted']<=.01, 'Failure rate exceeds 1%'
    assert (result['measurement']['failed']+len(incomplete))/result['measurement']['attempted']<=.01, 'Failed or incomplete response rate exceeds 1%'


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['smoke','summary'])
    parser.add_argument('out',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.mode == 'summary':
        summary(args.out, args.output)
    else:
        smoke(args.out)
