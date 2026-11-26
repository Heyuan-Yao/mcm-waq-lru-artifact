import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import audit


class AuditTests(unittest.TestCase):
    def run_case(self, null_count=0, cpu=0, mismatch=False, duplicate=False,
                 request_filename='requests.jsonl'):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'block-traces').mkdir()
            requests, traces = [], []
            for i in range(200):
                rid = f'exp2-s{i:05d}-t000'
                requests.append(dict(experiment_request_id=rid, status='ok',
                    is_warmup=False, workflow_id='w1',
                    prompt_tokens=None if i < null_count else 129,
                    completion_tokens=None if i < null_count else 1,
                    first_token_latency_ms=None if i < null_count else 100.0))
                traces.append(dict(request_id=rid, num_prompt_tokens=129,
                    physical_blocks=3 if mismatch and i == 0 else 2,
                    local_hbm_hit_blocks=1, local_hbm_hit_token_remainder=0,
                    external_cpu_hit_tokens=cpu if i == 0 else 0))
            if duplicate:
                traces.append(traces[0])
            (out / request_filename).write_text('\n'.join(map(json.dumps, requests)))
            (out / 'block-traces/prefill-block-stats-test.jsonl').write_text('\n'.join(map(json.dumps, traces)))
            with contextlib.redirect_stdout(io.StringIO()):
                output = out / 'reproduced.json'
                audit.summary(out, output=output)
            return json.loads(output.read_text())

    def test_normal(self):
        self.assertEqual(self.run_case()['measurement']['hbm_hit_ratio'], .5)

    def test_numeric_request_fallback(self):
        result = self.run_case(request_filename='requests.numeric.jsonl')
        self.assertEqual(result['measurement']['hbm_hit_ratio'], .5)

    def test_nullable_metadata(self):
        m = self.run_case(null_count=2)['measurement']
        self.assertEqual(m['incomplete_client_success'], 2)
        self.assertEqual(m['ttft_observations'], 198)
        self.assertEqual(m['ttft_ms']['mean'], 100)
        self.assertEqual(m['physical_blocks'], 400)

    def test_excess_incomplete(self):
        with self.assertRaises(AssertionError): self.run_case(null_count=3)

    def test_cpu_hit(self):
        with self.assertRaises(AssertionError): self.run_case(cpu=128)

    def test_mismatch(self):
        with self.assertRaises(AssertionError): self.run_case(mismatch=True)

    def test_duplicate_trace(self):
        with self.assertRaises(AssertionError): self.run_case(duplicate=True)


if __name__ == '__main__':
    unittest.main()
