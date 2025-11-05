"""
Client SDK operations for model versions, tags, and aliases.
This module demonstrates using MlflowClient for version management, tagging, and aliasing.
"""
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

TRACKING_URI = "http://localhost:5000"
MODEL_CLIENT_NAME = "registered-model-via-client"
RM_CANONICAL = "random-forest-classifier-lab"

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

def ensure_registered_model(name: str):
    """Ensure a registered model exists, create if it doesn't."""
    try:
        client.get_registered_model(name)
        print(f"[RM] Registered model exists: {name}")
    except Exception:
        client.create_registered_model(name)
        print(f"[RM] Created registered model: {name}")

def create_model_version_from_client(name: str, source: str, run_id: str):
    """Create a model version using MlflowClient."""
    ensure_registered_model(name)
    mv = client.create_model_version(
        name=name,
        source=source,
        run_id=run_id,
        description="Model version created using MlflowClient"
    )
    print(f"[Client] Created model version v{mv.version} for '{name}'")
    return mv

def canonical_flow_with_versions_tags_aliases():
    """
    Canonical flow demonstrating versions, tags, and aliases.
    Creates multiple versions, sets tags and aliases, and retrieves by version/alias.
    """
    ensure_registered_model(RM_CANONICAL)

    # Version A
    modelA = train_fit_model(60)
    with mlflow.start_run(run_name="canonical-A") as runA:
        mlflow.sklearn.log_model(
            sk_model=modelA,
            artifact_path="RandomForestClassifier",
            registered_model_name=RM_CANONICAL
        )
        runA_id = runA.info.run_id

    # Update RM description
    client.update_registered_model(
        name=RM_CANONICAL,
        description="Canonical RF classifier lab model"
    )

    # Find version A and tag/alias it
    versions_A = client.search_model_versions(f"name = '{RM_CANONICAL}' and run_id = '{runA_id}'")
    if not versions_A:
        raise RuntimeError("Could not find version for canonical-A")
    vA = versions_A[0].version
    client.update_model_version(
        name=RM_CANONICAL, version=vA, description="Version A: n_estimators=60"
    )
    
    # Set registered model tags
    for k, v in {"project_name": "UNDERFINED", "task": "classification", "framework": "sklearn"}.items():
        client.set_registered_model_tag(name=RM_CANONICAL, key=k, value=v)
    
    # Set aliases for version A
    for alias in ["development", "candidate", "Champion"]:
        client.set_registered_model_alias(name=RM_CANONICAL, alias=alias, version=vA)
    print(f"[RM] Aliases set to v{vA} for {RM_CANONICAL}")

    # Version B
    modelB = train_fit_model(120)
    with mlflow.start_run(run_name="canonical-B") as runB:
        mlflow.sklearn.log_model(sk_model=modelB, artifact_path="RandomForestClassifier")
        mvB = client.create_model_version(
            name=RM_CANONICAL,
            source=runB.info.artifact_uri,
            run_id=runB.info.run_id,
            description="Version B: n_estimators=120"
        )
    client.set_registered_model_alias(name=RM_CANONICAL, alias="Champion", version=mvB.version)
    print(f"[RM] Champion -> v{mvB.version}")

    # Get by version number
    mv1 = client.get_model_version(name=RM_CANONICAL, version=str(vA))
    print(f"[GetByVersion] v{mv1.version} status={mv1.status} source={mv1.source} aliases={mv1.aliases}")

    # Get by alias
    champ = client.get_model_version_by_alias(name=RM_CANONICAL, alias="Champion")
    print(f"[GetByAlias] Champion=v{champ.version} status={champ.status} source={champ.source}")

    # Delete examples (comment out to keep data)
    # client.delete_model_version_tag(name=RM_CANONICAL, version=str(vA), key="validation_status")
    # client.delete_registered_model_alias(name=RM_CANONICAL, alias="candidate")
    # client.delete_model_version(name=RM_CANONICAL, version=str(vA))

if __name__ == "__main__":
    canonical_flow_with_versions_tags_aliases()

