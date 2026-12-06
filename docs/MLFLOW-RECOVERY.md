# MLflow Recovery

Author: Tariq Hussain

Preserved resources:

- backups/mlflow-final.db
- mlruns/
- reports/mlflow-registry-export.json
- Local model deployment bundles

The database backup passed SQLite integrity_check.

Original project path: /home/ubuntu/dl-aiops.

Restore into the original directory layout or migrate
absolute artifact paths carefully.

Copy the backup to mlflow.db before starting MLflow.

Cross-host restoration has not been independently tested.
