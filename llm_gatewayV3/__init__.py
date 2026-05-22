"""Make llm_gatewayV3 importable. Only ``client`` is meant to be imported by
the agent — everything else (FastAPI app, providers, router) runs in the
gateway's own venv started by ``run.sh``.
"""
