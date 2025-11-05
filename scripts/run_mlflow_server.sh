#!/usr/bin/env bash
set -euo pipefail

# Launch MLflow Tracking Server on port 5000
# If running on a remote VM, ensure port 5000 is open in firewall/SG.
mlflow server --host 0.0.0.0 --port 5000 --allowed-hosts '*' --cors-allowed-origins '*'
