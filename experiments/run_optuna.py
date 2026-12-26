
import json
from pathlib import Path
import optuna
import pandas as pd


project = Path(__file__).resolve().parents[1]

config_path = project / "configs" / "optuna_config.json"

optuna_dir = project / "results" / "dataset_config.json"
optuna_dir.mkdir(parents=True, exist_ok=True)

with open(config_path, "r", encoding="utf-8") as f:
    config = json.load(f)

n_trails = config["n_trails"]
seed = config["seed"]
batch_size = config["batch_size"]
dataset = config["selected_dataset"]


dataset = project/config["datasets"][dataset]

def save_best_params(config, dataset_name, study):
    """
    Save the best Optuna parameters into dataset_config.json.
    Existing configuration entries are preserved.
    """

    best_params = dict(study.best_params)

    # Store derived parameters explicitly as well.
    if dataset_name == "epitar":
        best_params["use_focal"] = True
        best_params["w_pos"] = 1.0 - best_params["w_neg"]
    else:
        best_params["use_focal"] = False
        best_params["gamma"] = None
        best_params["w_neg"] = 0.5
        best_params["w_pos"] = 0.5

    best_params["lambda2"] = best_params["lambda1"]

    config.setdefault("optuna_best_params", {})
    config["optuna_best_params"][dataset_name] = {
        "best_value": float(study.best_value),
        "best_trial": int(study.best_trial.number),
        "params": best_params,
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print(f"\nBest parameters saved to: {CONFIG_PATH}")


def save_optuna_plots(study, dataset_name):
    """Save Optuna visualization plots as HTML files."""

    try:
        from optuna.visualization import (
            plot_optimization_history,
            plot_param_importances,
            plot_parallel_coordinate,
            plot_slice,
        )

        plot_dir = optuna_dir / "plots" / dataset_name
        plot_dir.mkdir(parents=True, exist_ok=True)

        plots = {
            "optimization_history": plot_optimization_history(study),
            "param_importances": plot_param_importances(study),
            "parallel_coordinate": plot_parallel_coordinate(study),
            "slice": plot_slice(study),
        }

        for name, figure in plots.items():
            output_path = plot_dir / f"{name}.html"
            figure.write_html(str(output_path))
            print(f"Saved: {output_path}")

    except Exception as exc:
        print(f"Could not generate Optuna plots: {exc}")


def main():

    config = load_config()

    dataset_name = config["selected_dataset"]

    if dataset_name not in config["datasets"]:
        raise KeyError(
            f"Dataset '{dataset_name}' was not found in config['datasets']."
        )

    dataset_path = PROJECT / config["datasets"][dataset_name]

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}"
        )

    seed = config.get("seed", DEFAULT_SEED)
    batch_size = config.get("batch_size", DEFAULT_BATCH_SIZE)

    print(f"\nSelected dataset: {dataset_name}")
    print(f"Dataset path: {dataset_path}")
    print(f"Seed: {seed}")
    print(f"Batch size: {batch_size}")

    # Import here to keep project imports inside the project context.
    from experiments.optuna_search import create_obj

    df = pd.read_csv(dataset_path)

    objective_func = create_obj(
        df=df,
        seed=seed,
        name=dataset_name,
        batch_size=batch_size,
    )

    # --------------------------------------------------
    # Persistent Optuna study
    # --------------------------------------------------

    study_name = f"optuna_sample_{dataset_name}"

    db_path = optuna_dir / f"{study_name}.db"
    storage = f"sqlite:///{db_path.as_posix()}"

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=2,
        ),
    )

    completed_trials = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]

    remaining_trials = max(0, N_TRIALS - len(study.trials))

    print(f"\nStudy name: {study_name}")
    print(f"Database: {db_path}")
    print(f"Completed trials: {len(completed_trials)}")
    print(f"Total trials recorded: {len(study.trials)}")
    print(f"Remaining trials: {remaining_trials}")

    if remaining_trials > 0:
        study.optimize(
            objective_func,
            n_trials=remaining_trials,
            gc_after_trial=True,
            show_progress_bar=True,
        )
    else:
        print("\nThe target number of trials has already been reached.")


    completed_trials = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]

    if not completed_trials:
        raise RuntimeError("No completed Optuna trial is available.")

    print("OPTUNA RESULTS")

    print(f"Best trial: {study.best_trial.number}")
    print(f"Best value: {study.best_value:.6f}")
    print("\nBest parameters:")

    for key, value in study.best_params.items():
        print(f"{key}: {value}")



    save_best_params(config=config, dataset_name=dataset_name, study=study,)


    save_optuna_plots( study=study, dataset_name=dataset_name,)


if __name__ == "__main__":
    main()
