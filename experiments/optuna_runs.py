# pip install optuna plotly
import optuna
import pandas as pd 
from pathlib import Path
from experiments.optuna_search import create_obj
import json

from optuna.visualization import (
   plot_optimization_history,
     plot_param_importances,
     plot_parallel_coordinate,
     plot_slice)


project = Path("/content/Epitar")
config_path = project/ "configs" / "dataset_configs.json"

with open(config_path, "r", encoding="utf-8") as f:
    dataset_config = json.load(f)

dataset_name = dataset_config["selected_dataset"]
dataset_path = project / dataset_config["datasets"][dataset_name]

dataset = pd.read_csv(dataset_path)

optuna_result = project / "results" / "optuna_result"
optuna_result.mkdir(parents=True, exist_ok=True)

study_name = f"optuna_{dataset_name}"

db_file = optuna_result / f"{study_name}.db"
db_path = f"sqlite:///{db_file.as_posix()}"

batch_size = dataset_config["batch_size"]
objective_func = create_obj(df=dataset, seed=42, name=dataset_name, batch_size=batch_size)


study = optuna.create_study(
    study_name="study_name",
    storage=db_path,
    load_if_exists=True,
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(
    n_startup_trials=5, n_warmup_steps=3, interval_steps=1),
)

passed_trials = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)

remining_trials = 15 - passed_trials

if remining_trials > 0:
  print(f"Remaining trials: {remining_trials}")
  study.optimize(objective_func, n_trials=remining_trials)

print("Best trial:", study.best_trial.number)
print("Best value:", study.best_trial.value)

for key, value in study.best_params.items():
    print(f"{key}: {value}")

if passed_trials > 10:
    plot_optimization_history(study).show()
    plot_param_importances(study).show()
    plot_parallel_coordinate(study).show()
    plot_slice(study).show()
