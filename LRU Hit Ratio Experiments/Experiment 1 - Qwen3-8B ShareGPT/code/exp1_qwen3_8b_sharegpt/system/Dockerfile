ARG BASE_IMAGE=vllm-ascend-instrumented:latest
FROM ${BASE_IMAGE}
ARG VLLM_ROOT=/opt/vllm
ARG PROXY_ROOT=/opt/vllm-ascend
COPY source/scheduler.py ${VLLM_ROOT}/vllm/v1/core/sched/scheduler.py
COPY source/proxy.py ${PROXY_ROOT}/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py
RUN python -B -m py_compile ${VLLM_ROOT}/vllm/v1/core/sched/scheduler.py ${PROXY_ROOT}/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py
