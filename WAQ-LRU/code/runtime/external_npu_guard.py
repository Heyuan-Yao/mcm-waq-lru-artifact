"""Host-side sampled container-boundary check; no external process mutation."""
import json
from pathlib import Path
import re
import subprocess
import time

def parse_npu_pids(output):
    return sorted({int(m.group(1)) for m in re.finditer(r'^\|\s*\d+\s+\d+\s+(\d+)\s+\S+',output,re.M)})

def check(out,container):
    out=Path(out)
    try:
        raw=subprocess.check_output(['npu-smi','info'],text=True,timeout=15)
        if 'Process id' not in raw:
            raise RuntimeError('Unrecognized npu-smi process-table format')
        pids=parse_npu_pids(raw)
        top=subprocess.check_output(['docker','top',container,'-eo','pid'],text=True,timeout=15)
        allowed={int(line.strip()) for line in top.splitlines() if line.strip().isdigit()}
        foreign=[pid for pid in pids if pid not in allowed and Path(f'/proc/{pid}').exists()]
        row=dict(time=time.time(),npu_pids=pids,external_pids=foreign)
    except Exception as exc:
        row=dict(time=time.time(),guard_error=type(exc).__name__)
    with (out/'external_npu_checks.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    if row.get('external_pids') or row.get('guard_error'):
        (out/'EXTERNAL_INTERFERENCE.json').write_text(json.dumps(row,indent=2))
        (out/'STOP_REQUESTED.json').write_text(json.dumps(dict(reason='External NPU process or guard failure',**row),indent=2))
        return False
    return True
