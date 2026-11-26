"""Experiment-local diagnostics; policy implementation is unchanged."""
import os

if os.getenv('WAQ32_PROBE') == '1':
    try:
        from runtime_probe import install
        install()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(78)  # Never silently run without the requested policy/probe.
