"""
Main registry lab script that orchestrates SDK and Client SDK operations.
This script imports and uses the separated modules for SDK registration and client operations.
"""
from mlflow.tracking import MlflowClient
import mlflow

from sdk_registry import sdk_auto_register
from client_version_tag_registry import (
    create_model_version_from_client,
    canonical_flow_with_versions_tags_aliases
)

TRACKING_URI = "http://localhost:5000"
MODEL_CLIENT_NAME = "registered-model-via-client"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()

def main():
    # --- Registering using SDK (auto-register via log_model) ---
    sdk_run_artifact_uri, sdk_run_id = sdk_auto_register()

    # --- Create a separate Registered Model via client & add a version ---
    create_model_version_from_client(
        name=MODEL_CLIENT_NAME,
        source=sdk_run_artifact_uri,
        run_id=sdk_run_id
    )

    # --- Canonical RM flow: descriptions, tags, aliases, get by version & alias ---
    canonical_flow_with_versions_tags_aliases()

if __name__ == "__main__":
    main()
