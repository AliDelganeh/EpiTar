# pip install optuna plotly
import optuna
import pandas as pd 
from pathlib import Path
from experiments.optuna_search import create_obj

from optuna.visualization import (
   plot_optimization_history,
     plot_param_importances,
     plot_parallel_coordinate,
     plot_slice)


project = Path("/content/Epitar")
dataset_path = project / "data" / "epitar_dataset.csv"
dataset = pd.read_csv(dataset_path)
optuna_result = Path(project/"results"/"optuna_result")
optuna_result.mkdir(parents=True, exist_ok=True)
db_file = optuna_result / "optuna_epitar_otpuna.db"
db_path = f"sqlite:///{db_file.as_posix()}"

objective_func = create_obj(df=dataset, seed=42, name="epitar",batch_size=32)


study = optuna.create_study(
    study_name="optuna_epitar",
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
    #optimization history
    fig = plot_optimization_history(study)
    fig.show

    # Parameter Importance
    fig = plot_param_importances(study)
    fig.show()

    # Parallel Coordinate
    fig = plot_parallel_coordinate(study)
    fig.show()

    # Slice Plot
    fig = plot_slice(study)
    fig.show()