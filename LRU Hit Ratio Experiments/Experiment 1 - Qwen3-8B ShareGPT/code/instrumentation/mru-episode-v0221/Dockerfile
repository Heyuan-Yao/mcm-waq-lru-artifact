FROM quay.io/ascend/vllm-ascend:v0.22.1rc1

COPY kv_cache_utils.py block_pool.py /tmp/mcm-instrumentation/
RUN python -B -c "import py_compile, shutil; from pathlib import Path; import vllm.v1.core as core; dst=Path(core.__file__).parent; [(shutil.copy2('/tmp/mcm-instrumentation/'+name, dst/name), py_compile.compile(str(dst/name), doraise=True)) for name in ('kv_cache_utils.py','block_pool.py')]"
