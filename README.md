# MLflow Model Registry — Hands‑On Lab

This lab teaches you how to use **MLflow Model Registry** end‑to‑end:
- Train a model and log **params / metrics / artifacts**
- **Register** the model using **SDK** and **Client SDK** approaches
- Add **descriptions**, **tags**, and **aliases** (e.g., `Champion`)
- **Read back** the model metadata and **load the model by alias**
- Create **model versions**, update metadata, get versions by **number** and **alias**
- Manage **version lifecycle** with tags and aliases
- (Optional) **Delete** tags, aliases, and versions

> ✅ **Important:** Don't name your script `mlflow.py`. It shadows the real `mlflow` package.

---

## Table of Contents
- [What is Model Registry?](#what-is-model-registry)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Setup (venv + install)](#setup-venv--install)
- [Start MLflow Tracking Server](#start-mlflow-tracking-server)
- [Run the Lab](#run-the-lab)
- [Scripts Overview](#scripts-overview)
- [Common Gotchas](#common-gotchas)

---

## What is Model Registry?

**MLflow Model Registry** is a centralized model store (plus UI & APIs) to manage the **full lifecycle** of ML models. It provides:

- **Centralized Management**: A single source of truth for all your ML models
- **Versioning**: Automatic versioning of models with full history tracking
- **Rich Metadata**: Descriptions and tags for both registered models and versions
- **Aliases**: Named references (e.g., `Champion`, `Staging`, `Production`) that point to specific versions
- **Lineage**: Complete traceability from model versions back to MLflow runs and experiments

### Key Concepts

#### Registered Models
A **Registered Model** is a named entity that represents a collection of model versions. It acts as a container for versions of the same model over time, with shared metadata and tags.

#### Model Versions
Each time you register a model artifact, MLflow creates a new **Model Version** under the registered model. Versions are numbered sequentially (v1, v2, v3, ...) and maintain:
- Link to the source MLflow run
- Artifact location
- Version-specific metadata and tags
- Status (e.g., `None`, `Archived`, `Production`)

#### Aliases
**Aliases** are human-readable names that point to specific model versions. They enable:
- **Semantic Versioning**: Use names like `Champion`, `Staging`, `Production` instead of version numbers
- **Dynamic Updates**: Change which version an alias points to without updating code
- **Multi-Environment Management**: Different aliases for different deployment environments

#### Tags
**Tags** are key-value pairs that provide metadata for filtering and organization:
- **Registered Model Tags**: Apply to all versions (e.g., `framework`, `task`, `project_name`)
- **Version Tags**: Specific to individual versions (e.g., `validation_status`, `deployment_date`)

### Registration Approaches

#### 1. SDK Auto-Registration
Using `mlflow.sklearn.log_model()` with `registered_model_name` parameter automatically:
- Logs the model artifact to the run
- Creates a registered model if it doesn't exist
- Creates version 1 (or next version) under the registered model

**Advantages**: Simple, one-step process, automatic versioning

#### 2. Client SDK Registration
Using `MlflowClient` provides more control:
- Explicitly create registered models and versions
- Link versions to existing runs
- Fine-grained control over metadata and tags

**Advantages**: More flexibility, better for complex workflows, explicit control

---

## Project Structure

```
mlflow-model-registry-lab/
├─ README.md
├─ requirements.txt
├─ src/
│  ├─ rf_single_file_mlflow.py              # Single-run example: train, log, register, tag, alias, read back + load by alias
│  ├─ sdk_registry.py                       # SDK-based auto-registration using mlflow.sklearn.log_model
│  ├─ client_version_tag_registry.py        # Client SDK operations for versions, tags, and aliases
│  └─ registry_lab.py                       # Main orchestrator: combines SDK and Client SDK workflows
└─ scripts/
   └─ run_mlflow_server.sh                  # Launches MLflow server on port 5000
```

---

## Prerequisites
- Python 3.9+ recommended
- Linux/macOS/WSL or Windows PowerShell

If you’re on Ubuntu/Debian, you can update base packages:
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-venv
```

---

## Setup (venv + install)

### Linux/macOS/WSL
```bash
cd mlflow-model-registry-lab
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)
```powershell
cd mlflow-model-registry-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Start MLflow Tracking Server

Open a new terminal **(keep your venv active)** and run:
```bash
bash scripts/run_mlflow_server.sh
```
This runs:
```bash
mlflow server --host 0.0.0.0 --port 5000 --allowed-hosts '*' --cors-allowed-origins '*'
```
Then open the UI at:  
**http://localhost:5000**

> If running on a remote VM, replace `localhost` with your server’s IP. Ensure port **5000** is reachable in firewall settings.

---

## Run the Lab

In another terminal (with venv active), you can run individual scripts or the main orchestrator:

### 1) Single‑file flow (one run; register + tag + alias + read back + load by alias)
```bash
python src/rf_single_file_mlflow.py
```

### 2) SDK Auto-Registration
```bash
python src/sdk_registry.py
```
Demonstrates automatic model registration using `mlflow.sklearn.log_model()` with `registered_model_name`.

### 3) Client SDK Operations (Versions, Tags, Aliases)
```bash
python src/client_version_tag_registry.py
```
Demonstrates using `MlflowClient` for version management, setting tags, and managing aliases.

### 4) Full Registry Walkthrough (Recommended)
```bash
python src/registry_lab.py
```
Orchestrates both SDK and Client SDK approaches, demonstrating the complete workflow:
- SDK auto-registration
- Client SDK version creation
- Version management with tags and aliases
- Retrieving models by version number and alias

You'll see the **runs** under *Experiments → Default* and the **registered models** under *Models* in the MLflow UI.

---

## Scripts Overview

### `src/rf_single_file_mlflow.py`
**Purpose**: Complete single-run workflow demonstrating end-to-end model registration and usage.

**What it does**:
- Trains a **RandomForestClassifier** on the Iris dataset
- Logs **params/metrics** and **model artifact** to MLflow
- Auto‑**registers** the model under `random-forest-classifier`
- Sets **Registered Model** and **Model Version** descriptions
- Adds **tags** at both registered model and version levels
- Sets **alias** `Champion` to this version
- **Reads back** metadata by alias
- **Loads the model by alias** and makes predictions

**Key Learning**: How to register a model in one workflow and use aliases to load it later.

---

### `src/sdk_registry.py`
**Purpose**: Demonstrates **SDK-based auto-registration** using MLflow's high-level API.

**What it does**:
- Trains a RandomForestClassifier model
- Uses `mlflow.sklearn.log_model()` with `registered_model_name` parameter
- Automatically creates a registered model and version in one step
- Returns the artifact URI and run ID for further operations

**Key Learning**: The simplest way to register models - just add `registered_model_name` to `log_model()`.

**Theoretical Note**: SDK auto-registration is ideal when you want to register a model immediately after training. It's the most straightforward approach for simple workflows.

---

### `src/client_version_tag_registry.py`
**Purpose**: Demonstrates **Client SDK operations** for advanced model registry management.

**What it does**:
- **Ensures registered models exist** (creates if missing)
- **Creates model versions** using `MlflowClient.create_model_version()`
- **Updates model descriptions** at both registered model and version levels
- **Sets tags** on registered models (e.g., `framework`, `task`, `project_name`)
- **Manages aliases** (e.g., `Champion`, `development`, `candidate`)
- **Retrieves versions** by version number and by alias
- Demonstrates **multiple versions** (Version A and Version B)
- Shows **alias reassignment** (Champion moves from v1 to v2)

**Key Learning**: Full control over model registry operations using the programmatic API.

**Theoretical Note**: Client SDK provides explicit control over the model registry lifecycle. Use this approach when:
- You need to link versions to existing runs
- You require fine-grained control over metadata
- You're building automated CI/CD pipelines
- You need to manage multiple versions and aliases programmatically

---

### `src/registry_lab.py`
**Purpose**: **Main orchestrator** that combines SDK and Client SDK approaches in a comprehensive workflow.

**What it does**:
1. **SDK Auto-Registration**: Registers a model using `sdk_registry.py`
2. **Client SDK Version Creation**: Creates a separate registered model and version using `MlflowClient`
3. **Canonical Flow**: Demonstrates the complete workflow with:
   - Multiple model versions (Version A and Version B)
   - Registered model and version descriptions
   - Tag management at registered model level
   - Alias management (`development`, `candidate`, `Champion`)
   - Alias reassignment (Champion moves from v1 to v2)
   - Retrieval by version number and alias

**Key Learning**: How to combine both registration approaches and manage the complete model lifecycle.

**Theoretical Note**: This script demonstrates best practices for production model registry workflows:
- Using SDK for initial registration (simplicity)
- Using Client SDK for version management (control)
- Tagging for organization and filtering
- Aliases for semantic versioning and deployment

---

## Common Gotchas

### Naming and Imports
- **Don't name your script `mlflow.py` or `sklearn.py`** - This shadows the real packages and causes import errors
- If you see *"partially initialized module … most likely due to a circular import"*, you probably shadowed a package with your filename
- When importing local modules, ensure you're running from the correct directory or use proper Python path setup

### Model Registration
- **Always fit sklearn models before logging** - `log_model()` requires a fitted model
- `mlflow.sklearn.log_model()` **does not** accept `description=` parameter — set version description via `MlflowClient.update_model_version()`
- Use **hyphens/underscores** in model names (avoid spaces): e.g., `random-forest-classifier`
- Registered model names are case-sensitive

### Version and Alias Management
- **Aliases are unique per registered model** - You can have `Champion` for different registered models
- **Aliases can be reassigned** - Setting an alias to a new version automatically removes it from the old version
- **Version numbers are sequential** - MLflow automatically increments versions (v1, v2, v3, ...)
- **Searching versions** requires exact match syntax: `f"name = '{model_name}' and run_id = '{run_id}'"`

### Client SDK Operations
- **Create registered models before creating versions** - Use `ensure_registered_model()` or `create_registered_model()` first
- **Version creation requires artifact URI** - Get this from `run.info.artifact_uri`
- **Tags are key-value pairs** - Both keys and values are strings
- **Alias names are case-sensitive** - `Champion` and `champion` are different aliases

### Best Practices
- **Use descriptive run names** - Helps track which runs created which versions
- **Set descriptions early** - Add metadata when creating versions for better traceability
- **Use tags for filtering** - Tags enable efficient searching and organization
- **Aliases for deployment** - Use aliases like `Production`, `Staging` for deployment workflows
- **Version before deploying** - Always create a new version rather than updating an existing one

---

## Additional Resources

- [MLflow Model Registry Documentation](https://www.mlflow.org/docs/latest/model-registry.html)
- [MLflow Tracking API Reference](https://www.mlflow.org/docs/latest/python_api/mlflow.html)
- [MlflowClient API Reference](https://www.mlflow.org/docs/latest/python_api/mlflow.tracking.html#mlflow.tracking.MlflowClient)

Happy experimenting! 🚀
