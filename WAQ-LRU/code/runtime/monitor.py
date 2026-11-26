"""Read-only metrics and conservative stop signals for the owned benchmark."""
import json
import time
import urllib.request
from pathlib import Path
import sys

out=Path(sys.argv[1]);offset=0;recent=[];last_progress=time.time();bad_since=None
with (out/'serving_metrics.jsonl').open('a',buffering=1) as log:
    while not (out/'benchmark.finished').exists():
        endpoints={}
        for port in (7100,7200):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics',timeout=3) as r:
                    values={}
                    for line in r.read().decode().splitlines():
                        if line.startswith('vllm:') and not any(s in line.split(' ')[0] for s in ('_bucket','_created')):
                            k,v=line.rsplit(None,1)
                            try:values[k]=float(v)
                            except ValueError:pass
                endpoints[str(port)]={'ok':True,'values':values}
            except Exception as exc:endpoints[str(port)]={'ok':False,'error':type(exc).__name__}
        log.write(json.dumps(dict(timestamp_unix=time.time(),endpoints=endpoints))+'\n')
        f=out/'requests.jsonl'
        if f.exists():
            with f.open() as inp:
                inp.seek(offset)
                while True:
                    pos=inp.tell();line=inp.readline()
                    if not line or not line.endswith('\n'):offset=pos;break
                    recent.append(json.loads(line));last_progress=time.time()
                recent=recent[-100:]
        reason=None
        if len(recent)==100:
            errors=sum(r.get('status')!='ok' for r in recent)
            slow=sum((r.get('e2el_ms') or 0)+(r.get('client_queue_ms') or 0)>60000 for r in recent)
            if errors>=20 or slow>=80:
                bad_since=bad_since or time.time()
                if time.time()-bad_since>120:reason='Sustained errors or >60s end-to-end latency'
            else:bad_since=None
        if time.time()-last_progress>300:reason='No completed requests for 300 seconds'
        if reason:
            (out/'STOP_REQUESTED.json').write_text(json.dumps(dict(reason=reason,time=time.time())))
            break
        time.sleep(10)
