# Mastering MLflow Model Registry: A Complete Hands-On Guide

*Learn how to register, version, and manage machine learning models in production using MLflow Model Registry*

---

## Introduction

In the world of machine learning, managing models effectively is crucial for production success. As teams collaborate on ML projects, tracking different model versions, understanding their performance, and deploying the right models becomes increasingly complex. This is where **MLflow Model Registry** comes in—a centralized system for managing the complete lifecycle of ML models.

In this comprehensive guide, we'll walk through everything you need to know about MLflow Model Registry, from basic registration to advanced version management. We'll use practical examples with a Random Forest Classifier on the Iris dataset, and all code examples are available in our [GitHub repository](https://github.com/your-repo/mlflow-model-registry-lab).

---

## Table of Contents

1. [What is Model Registry?](#what-is-model-registry)
2. [Setting Up the Environment](#setting-up-the-environment)
3. [Registering a Model](#registering-a-model)
4. [Registering Using SDK](#registering-using-sdk)
5. [Creating Model Versions](#creating-model-versions)
6. [Updating Model Metadata](#updating-model-metadata)
7. [Getting Model Versions](#getting-model-versions)
8. [Deleting Information or Metadata](#deleting-information-or-metadata)
9. [Conclusion](#conclusion)

---

## What is Model Registry?

**MLflow Model Registry** is a centralized model store with APIs and UI support to collaboratively manage the full lifecycle of ML models from development to production. Think of it as a version control system specifically designed for machine learning models.

### Key Benefits

**Centralized Management**: A single source of truth for all your ML models, making it easy to track what's deployed and where.

**Version Control**: Automatic versioning of models with full history tracking. Every model registration creates a new version, allowing you to roll back if needed.

**Lifecycle Management**: Track models through different stages (development, staging, production) using aliases and tags.

**Deployment Readiness**: Ensure models are production-ready with validation, testing, and proper documentation before deployment.

**Collaboration**: Multiple team members can work on the same models, see changes, and understand the lineage of each version.

### Core Concepts

**Registered Models**: Named entities that represent a collection of model versions. They act as containers for versions of the same model over time.

**Model Versions**: Each time you register a model, MLflow creates a new version (v1, v2, v3, ...). Versions maintain:
- Link to the source MLflow run
- Artifact location
- Version-specific metadata and tags
- Status (None, Archived, Production)

**Aliases**: Human-readable names (like `Champion`, `Staging`, `Production`) that point to specific versions. They enable semantic versioning without hardcoding version numbers.

**Tags**: Key-value pairs for metadata organization:
- **Registered Model Tags**: Apply to all versions (e.g., `framework`, `task`, `project_name`)
- **Version Tags**: Specific to individual versions (e.g., `validation_status`, `deployment_date`)

---

## Setting Up the Environment

### Prerequisites

- Python 3.9 or higher
- Linux/macOS/WSL or Windows PowerShell
- Basic understanding of machine learning and Python

### Installation

First, update your system and install dependencies:

```bash
# For Ubuntu/Debian
sudo apt update
sudo apt upgrade
sudo apt install -y python3 python3-pip python3-venv python3-full
```

Create a virtual environment and install required packages:

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip
pip install mlflow scikit-learn pandas matplotlib seaborn
```

Or install from requirements.txt:

```bash
pip install -r requirements.txt
```

### Starting MLflow Server

To access the MLflow UI, you need to start the MLflow tracking server. Open a terminal and run:

```bash
mlflow server --host 0.0.0.0 --port 5000 --allowed-hosts '*' --cors-allowed-origins '*'
```

**Important**: Make sure there are no extra spaces between the option and its value.

Get your server IP:

```bash
# On Linux/macOS
ifconfig

# On Windows
ipconfig
```

Then access the MLflow UI at: `http://<YOUR_IP>:5000`

You'll see experiments under **Experiments → Default** and registered models under **Models** in the MLflow UI.

---

## Registering a Model

Let's start with the simplest approach—registering a model during a training run. We'll use a Random Forest Classifier on the Iris dataset.

### Basic Registration

Here's a complete example from our `rf_single_file_mlflow.py`:

```python
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

TRACKING_URI = "http://localhost:5000"
REGISTERED_MODEL_NAME = "random-forest-classifier"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()

# Load and split data
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
clf = RandomForestClassifier(n_estimators=120, random_state=42)
clf.fit(X_train, y_train)

# Log model and auto-register
with mlflow.start_run(run_name="rf-iris-single-file") as run:
    mlflow.log_param("n_estimators", 120)
    mlflow.log_param("random_state", 42)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    mlflow.log_metric("accuracy", acc)
    
    # This automatically registers the model!
    mlflow.sklearn.log_model(
        sk_model=clf,
        artifact_path="RandomForestClassifier",
        registered_model_name=REGISTERED_MODEL_NAME
    )
```

**What happened?**
- MLflow logged the model artifact to the run
- Created a registered model named `random-forest-classifier` (if it didn't exist)
- Created version 1 under this registered model
- All in one step!

You can verify this in the MLflow UI by navigating to **Models** and seeing your registered model.

---

## Registering Using SDK

The SDK approach is the simplest way to register models. Instead of manually clicking "Register Model" in the UI, you can do it programmatically.

### SDK Auto-Registration

In our `sdk_registry.py` file, we demonstrate this:

```python
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

TRACKING_URI = "http://localhost:5000"
MODEL_SDK_NAME = "registered-model-sdk"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()

def train_fit_model(n_estimators=50, random_state=42):
    """Train a RandomForestClassifier model."""
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def sdk_auto_register():
    """Register a model using SDK auto-register via log_model."""
    model = train_fit_model(80)
    with mlflow.start_run(run_name="sdk-auto-register") as run:
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="RandomForestClassifier",
            registered_model_name=MODEL_SDK_NAME  # This parameter does the magic!
        )
        print(f"[SDK] Auto-registered under '{MODEL_SDK_NAME}' with run_id={run.info.run_id}")
        return run.info.artifact_uri, run.info.run_id
```

**Key Point**: By adding `registered_model_name="registered-model-sdk"` to `log_model()`, MLflow automatically:
1. Creates the registered model if it doesn't exist
2. Creates version 1 (or next version if the model exists)
3. Links the version to the current run

This is the **recommended approach** for most use cases because it's simple and requires minimal code.

### Creating Registered Models via Client

For more control, you can explicitly create registered models using `MlflowClient`:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
model_name = "registered-model-via-client"

try:
    result = client.create_registered_model(name=model_name)
    print(f"Model {result.name} created")
    print(f"Model description: {result.description}")
    print(f"Model creation timestamp: {result.creation_timestamp}")
    print(f"Model tags: {result.tags}")
except Exception as e:
    print(f"Error: {e}")
```

This is useful when you want to:
- Create a registered model before training
- Set up the model structure before adding versions
- Have more explicit control over the registration process

---

## Creating Model Versions

Once you have a registered model, you can create multiple versions. Each version represents a different iteration of your model.

### Creating Versions from Existing Runs

In our `client_version_tag_registry.py`, we show how to create versions from existing runs:

```python
def create_model_version_from_client(name: str, source: str, run_id: str):
    """Create a model version using MlflowClient."""
    # Ensure the registered model exists
    try:
        client.get_registered_model(name)
    except Exception:
        client.create_registered_model(name)
    
    # Create a version from an existing run
    mv = client.create_model_version(
        name=name,
        source=source,  # Artifact URI from the run
        run_id=run_id,
        description="Model version created using MlflowClient"
    )
    print(f"[Client] Created model version v{mv.version} for '{name}'")
    return mv
```

**Usage Example**:

```python
# After running a training run
with mlflow.start_run(run_name="my-training-run") as run:
    mlflow.sklearn.log_model(sk_model=model, artifact_path="model")
    artifact_uri = run.info.artifact_uri
    run_id = run.info.run_id

# Create a version from that run
mv = create_model_version_from_client(
    name="my-model",
    source=artifact_uri,
    run_id=run_id
)

print(f"Version: {mv.version}")
print(f"Status: {mv.status}")
print(f"Source: {mv.source}")
print(f"Run ID: {mv.run_id}")
```

**Output**:
```
Version: 1
Status: READY
Source: file:///path/to/mlruns/0/abc123/artifacts
Run ID: abc123def456...
```

### Why Create Versions?

Creating versions allows you to:
- **Track model evolution**: See how your model improves over time
- **Compare versions**: Evaluate different model configurations
- **Rollback**: Revert to a previous version if needed
- **A/B testing**: Test different versions in production

---

## Updating Model Metadata

Metadata helps you organize and understand your models. MLflow supports descriptions, tags, and aliases at both the registered model and version levels.

### Updating Registered Model Description

```python
client.update_registered_model(
    name="random-forest-classifier",
    description="Random Forest classifier for Iris classification task"
)
```

### Adding Registered Model Tags

Tags are useful for filtering and organizing models. For example, in our `rf_single_file_mlflow.py`:

```python
rm_tags = {
    "project_name": "iris-demo",
    "task": "classification",
    "framework": "sklearn",
    "owner": "faizul",
}

for key, value in rm_tags.items():
    client.set_registered_model_tag(
        name=REGISTERED_MODEL_NAME, 
        key=key, 
        value=str(value)
    )
```

### Adding Model Version Description

Each version can have its own description:

```python
client.update_model_version(
    name="random-forest-classifier",
    version="1",
    description="Version 1: n_estimators=120, accuracy=0.9667"
)
```

### Adding Model Version Tags

Version-specific tags help track version-level information:

```python
client.set_model_version_tag(
    name="random-forest-classifier",
    version="1",
    key="validation_status",
    value="pending"
)

client.set_model_version_tag(
    name="random-forest-classifier",
    version="2",
    key="validation_status",
    value="Ready for deployment"
)
```

### Working with Aliases

**Aliases** are powerful because they let you reference models by meaningful names instead of version numbers.

#### Setting Aliases

In our `client_version_tag_registry.py`, we demonstrate setting multiple aliases:

```python
registered_model_name = "random-forest-classifier-lab"

# Set multiple aliases for version 1
for alias in ["development", "candidate", "Champion"]:
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=alias,
        version="1"
    )
```

#### Reassigning Aliases

**Important**: You cannot use the same alias for multiple versions of a model. When you assign an alias to a new version, it automatically moves from the old version.

```python
# Version 1 has "Champion" alias
client.set_registered_model_alias(
    name=registered_model_name,
    alias="Champion",
    version="1"
)

# Later, assign "Champion" to version 2
# This automatically removes "Champion" from version 1
client.set_registered_model_alias(
    name=registered_model_name,
    alias="Champion",
    version="2"
)
```

**Why this matters**: Aliases enable semantic versioning. Instead of hardcoding version numbers in your deployment code, you can use aliases like `Production`, `Staging`, or `Champion`. When you want to deploy a new model, just update the alias—no code changes needed!

### Complete Metadata Example

Here's a comprehensive example from our `client_version_tag_registry.py` that demonstrates the full workflow:

```python
def canonical_flow_with_versions_tags_aliases():
    """Complete workflow with versions, tags, and aliases."""
    registered_model_name = "random-forest-classifier-lab"
    
    # Ensure registered model exists
    try:
        client.get_registered_model(registered_model_name)
    except Exception:
        client.create_registered_model(registered_model_name)
    
    # Version A
    modelA = train_fit_model(60)
    with mlflow.start_run(run_name="canonical-A") as runA:
        mlflow.sklearn.log_model(
            sk_model=modelA,
            artifact_path="RandomForestClassifier",
            registered_model_name=registered_model_name
        )
        runA_id = runA.info.run_id
    
    # Update registered model description
    client.update_registered_model(
        name=registered_model_name,
        description="Canonical RF classifier lab model"
    )
    
    # Find version A and update it
    versions_A = client.search_model_versions(
        f"name = '{registered_model_name}' and run_id = '{runA_id}'"
    )
    vA = versions_A[0].version
    
    client.update_model_version(
        name=registered_model_name,
        version=vA,
        description="Version A: n_estimators=60"
    )
    
    # Set registered model tags
    for k, v in {
        "project_name": "UNDERFINED",
        "task": "classification",
        "framework": "sklearn"
    }.items():
        client.set_registered_model_tag(
            name=registered_model_name,
            key=k,
            value=v
        )
    
    # Set aliases for version A
    for alias in ["development", "candidate", "Champion"]:
        client.set_registered_model_alias(
            name=registered_model_name,
            alias=alias,
            version=vA
        )
    
    # Version B
    modelB = train_fit_model(120)
    with mlflow.start_run(run_name="canonical-B") as runB:
        mlflow.sklearn.log_model(
            sk_model=modelB,
            artifact_path="RandomForestClassifier"
        )
        mvB = client.create_model_version(
            name=registered_model_name,
            source=runB.info.artifact_uri,
            run_id=runB.info.run_id,
            description="Version B: n_estimators=120"
        )
    
    # Move Champion alias to version B
    client.set_registered_model_alias(
        name=registered_model_name,
        alias="Champion",
        version=mvB.version
    )
```

This demonstrates:
- Creating multiple versions
- Setting descriptions at different levels
- Adding tags for organization
- Managing aliases and reassigning them

---

## Getting Model Versions

Retrieving model versions is essential for loading models in production, testing, or comparing different versions.

### Get Model Version by Version Number

```python
model_version_1 = client.get_model_version(
    name="random-forest-classifier",
    version="1"
)

print(f"Model version: {model_version_1.version}")
print(f"Model version creation time: {model_version_1.creation_timestamp}")
print(f"Model version description: {model_version_1.description}")
print(f"Model version source: {model_version_1.source}")
print(f"Model version status: {model_version_1.status}")
print(f"Model version run_id: {model_version_1.run_id}")
print(f"Model version tags: {model_version_1.tags}")
print(f"Model version aliases: {model_version_1.aliases}")
```

**Output**:
```
Model version: 1
Model version creation time: 1753041595909
Model version description: Version 1: n_estimators=120, accuracy=0.9667
Model version source: file:///path/to/mlruns/0/abc123/artifacts/RandomForestClassifier
Model version status: READY
Model version run_id: abc123def456...
Model version tags: {'validation_status': 'pending'}
Model version aliases: ['development', 'candidate']
```

### Get Model Version by Alias

This is often more useful in production because you don't need to know the version number:

```python
model_version_champ = client.get_model_version_by_alias(
    name="random-forest-classifier",
    alias="Champion"
)

print(f"Model version: {model_version_champ.version}")
print(f"Model version description: {model_version_champ.description}")
print(f"Model version status: {model_version_champ.status}")
print(f"Model version aliases: {model_version_champ.aliases}")
```

**Output**:
```
Model version: 2
Model version description: Version B: n_estimators=120
Model version status: READY
Model version aliases: ['Champion']
```

### Loading Models by Alias

The real power of aliases comes when loading models:

```python
import mlflow

# Load model by alias
model_uri = f"models:/random-forest-classifier@Champion"
loaded_model = mlflow.pyfunc.load_model(model_uri=model_uri)

# Make predictions
predictions = loaded_model.predict(X_test)
```

**Why this is powerful**: Your deployment code doesn't need to know which version is the "Champion." When you promote a new version to Champion, your code automatically uses it without any changes!

### Searching Model Versions

You can also search for versions using filters:

```python
# Find all versions for a model
versions = client.search_model_versions(f"name = 'random-forest-classifier'")
for mv in versions:
    print(f"Version {mv.version}: {mv.status}")

# Find versions by run_id
versions = client.search_model_versions(
    f"name = 'random-forest-classifier' and run_id = 'abc123'"
)
```

---

## Deleting Information or Metadata

Sometimes you need to clean up metadata or remove versions. MLflow provides methods for this.

### Delete Model Version Tags

```python
client.delete_model_version_tag(
    name="random-forest-classifier",
    version="1",
    key="validation_status"
)
```

### Delete Registered Model Aliases

```python
client.delete_registered_model_alias(
    name="random-forest-classifier",
    alias="Champion"
)
```

**Note**: This removes the alias entirely. If you want to move an alias to a different version, just set it again—it will automatically move.

### Delete Model Versions

**⚠️ Warning**: This permanently deletes the version. Use with caution!

```python
client.delete_model_version(
    name="random-forest-classifier",
    version="1"
)
```

### Best Practices for Deletion

- **Avoid deleting versions**: Instead, archive them or use tags to mark them as deprecated
- **Use tags for soft deletion**: Set a `status` tag to `archived` or `deprecated`
- **Document deletions**: Keep a log of why versions were deleted
- **Test deletion workflows**: Ensure your code handles missing versions gracefully

---

## Complete Workflow Example

Our `registry_lab.py` orchestrates the complete workflow:

```python
from sdk_registry import sdk_auto_register
from client_version_tag_registry import (
    create_model_version_from_client,
    canonical_flow_with_versions_tags_aliases
)

def main():
    # 1. SDK Auto-Registration
    sdk_run_artifact_uri, sdk_run_id = sdk_auto_register()
    
    # 2. Create version via Client SDK
    create_model_version_from_client(
        name="registered-model-via-client",
        source=sdk_run_artifact_uri,
        run_id=sdk_run_id
    )
    
    # 3. Complete workflow with versions, tags, aliases
    canonical_flow_with_versions_tags_aliases()

if __name__ == "__main__":
    main()
```

Run it with:

```bash
python src/registry_lab.py
```

This demonstrates:
- ✅ SDK auto-registration
- ✅ Client SDK version creation
- ✅ Multiple versions
- ✅ Tags and descriptions
- ✅ Alias management
- ✅ Retrieval by version and alias

---

## Conclusion

MLflow Model Registry is a powerful tool for managing ML models in production. In this guide, we've covered:

✅ **Model Registration**: Both SDK and Client SDK approaches  
✅ **Version Management**: Creating and tracking multiple model versions  
✅ **Metadata Management**: Descriptions, tags, and aliases  
✅ **Version Retrieval**: Getting models by version number or alias  
✅ **Cleanup**: Deleting metadata and versions when needed  

### Key Takeaways

1. **Use SDK auto-registration** for simplicity—just add `registered_model_name` to `log_model()`
2. **Use Client SDK** when you need more control or want to link versions to existing runs
3. **Aliases are powerful**—use them for semantic versioning in production
4. **Tags help organize**—use them for filtering and searching
5. **Version before deploying**—always create new versions rather than updating existing ones

### Next Steps

- Explore the [MLflow Model Registry documentation](https://www.mlflow.org/docs/latest/model-registry.html)
- Try the examples in our [GitHub repository](https://github.com/your-repo/mlflow-model-registry-lab)
- Experiment with different alias strategies for your deployment workflows
- Integrate Model Registry into your CI/CD pipelines

### Resources

- [MLflow Documentation](https://www.mlflow.org/docs/latest/index.html)
- [MLflow Model Registry Guide](https://www.mlflow.org/docs/latest/model-registry.html)
- [MlflowClient API Reference](https://www.mlflow.org/docs/latest/python_api/mlflow.tracking.html#mlflow.tracking.MlflowClient)

---

**Happy modeling! 🚀**

*If you found this guide helpful, please share it and star our repository!*

