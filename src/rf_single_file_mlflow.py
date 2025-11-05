import mlflow
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import sklearn

TRACKING_URI = "http://localhost:5000"
REGISTERED_MODEL_NAME = "random-forest-classifier"  # avoid spaces
RUN_NAME = "rf-iris-single-file"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()

def main():
    # Data
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    n_estimators = 120
    random_state = 42
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf.fit(X_train, y_train)

    with mlflow.start_run(run_name=RUN_NAME) as run:
        run_id = run.info.run_id

        # Log params/metrics
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("sklearn_version", sklearn.__version__)

        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", acc)

        # Log model and auto-register
        mlflow.sklearn.log_model(
            sk_model=clf,
            artifact_path="RandomForestClassifier",
            registered_model_name=REGISTERED_MODEL_NAME
        )

        artifact_uri = run.info.artifact_uri
        print(f"[Run] run_id={run_id}")
        print(f"[Run] artifact_uri={artifact_uri}")
        print(f"[Run] logged accuracy={acc:.4f}")

    # Ensure RM exists (idempotent)
    try:
        client.get_registered_model(REGISTERED_MODEL_NAME)
        print(f"[Registry] Registered model exists: {REGISTERED_MODEL_NAME}")
    except Exception:
        client.create_registered_model(REGISTERED_MODEL_NAME)
        print(f"[Registry] Created registered model: {REGISTERED_MODEL_NAME}")

    # Find version created by this run
    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}' and run_id = '{run_id}'"
    )
    if not versions:
        raise RuntimeError("Could not locate the model version created by this run.")
    mv = sorted(versions, key=lambda v: int(v.version))[-1]
    version_num = mv.version
    print(f"[Registry] Located version v{version_num} for run_id={run_id}")

    # Set descriptions
    client.update_registered_model(
        name=REGISTERED_MODEL_NAME,
        description="RandomForest classifier on Iris; registered via single-file script."
    )
    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version_num,
        description=f"Version {version_num}: RF(n_estimators={n_estimators}, random_state={random_state}), accuracy={acc:.4f}"
    )

    # Tags (Registered Model)
    rm_tags = {
        "project_name": "iris-demo",
        "task": "classification",
        "framework": "sklearn",
        "owner": "faizul",
    }
    for k, v in rm_tags.items():
        client.set_registered_model_tag(name=REGISTERED_MODEL_NAME, key=k, value=str(v))

    # Tags (Model Version)
    mv_tags = {
        "dataset": "iris",
        "split": "80/20",
        "accuracy": f"{acc:.4f}",
        "artifact_uri": mv.source,
    }
    for k, v in mv_tags.items():
        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME, version=version_num, key=k, value=str(v)
        )

    # Alias
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="Champion",
        version=version_num
    )
    print(f"[Registry] Alias 'Champion' -> v{version_num}")

    # Read Back by alias
    champ = client.get_model_version_by_alias(
        name=REGISTERED_MODEL_NAME,
        alias="Champion"
    )
    print("\n---------- READ BACK: Champion ----------")
    print(f"name: {REGISTERED_MODEL_NAME}")
    print(f"version: {champ.version}")
    print(f"creation_time: {champ.creation_timestamp}")
    print(f"description: {champ.description}")
    print(f"source: {champ.source}")
    print(f"status: {champ.status}")
    print(f"run_id: {champ.run_id}")
    print(f"tags: {champ.tags}")
    print(f"aliases: {champ.aliases}")
    print("-----------------------------------------\n")

    # Load by alias and predict
    model_uri = f"models:/{REGISTERED_MODEL_NAME}@Champion"
    loaded = mlflow.pyfunc.load_model(model_uri=model_uri)
    preds = loaded.predict(X_test[:5])
    print(f"[LoadByAlias] uri={model_uri}")
    print(f"[LoadByAlias] first 5 predictions: {preds.tolist()}")

if __name__ == "__main__":
    main()
