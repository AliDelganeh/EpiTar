from pathlib import Path
import json
import random
from src.training.trainer import run_experiment

project = Path(__file__).resolve().parents[1]
config_path = project / "configs" / "dataset_config.json"

with open(config_path, "r", encoding="utf-8") as f:
    config = json.load(f)

dataset_name = config["selected_dataset"]
test_data = str(dataset_name + "ln")


dataset_path = project / config["datasets"][dataset_name]
train_path = project / config["datasets"][dataset_name]
test_path = project / config["datasets"][test_data]
save_dir = project / config["output_dirs"][dataset_name]

batch_size = config["batch_size"]
num_epochs = config["num_epochs"]

best_config = config[f"{dataset_name}_config"]
hyper_param = best_config["hyperparameters"]

# seeds = random.Random(42).sample(range(2001), 29)
# print(seeds)
# seeds = [1309, 228, 51, 1518, 563, 501, 457, 285, 1508, 209, 1385, 1516, 1827, 1116, 178, 1209, 864, 65, 61, 191, 447, 476, 1034, 1232, 54, 1149, 407, 1466, 1330]
seeds = [228, 51, 1518, 563, 501, 457, 285, 1508, 209, 1385, 1516, 1827, 1116, 178, 1209, 864, 65, 61, 191, 447, 476, 1034, 1232, 54, 1149, 407, 1466, 1330]
for i, seed in enumerate(seeds):
    print(f"run {i} / {len(seeds)} , from seed: {seed} started")
    
    run_experiment(
        dataset_name=dataset_name, seed=seed, num_epochs=num_epochs,
        batch_size=batch_size, save_dir=str(save_dir),
        latent_dim=hyper_param["latent_dim"],
        lr_head=hyper_param["lr_head"],
        lr_bert=hyper_param["lr_bert"],
        beta1_max=hyper_param["beta1"],
        beta2_max=hyper_param["beta2"],
        lambda1_max=hyper_param["lambda1"],
        df_path=str(dataset_path),
        split=True
    )


run_experiment(
    dataset_name=dataset_name, seed=1, num_epochs=num_epochs,
    batch_size=batch_size, save_dir=str(save_dir),
    latent_dim=hyper_param["latent_dim"],
    lr_head=hyper_param["lr_head"],
    lr_bert=hyper_param["lr_bert"],
    beta1_max=hyper_param["beta1"],
    beta2_max=hyper_param["beta2"],
    lambda1_max=hyper_param["lambda1"],
    train_path="/home/ubuntu/projects/EpiTar/data/processed/deepmirtar.csv",
    val_path="/home/ubuntu/projects/EpiTar/data/processed/deepmirtar.csv",
    test_path="/home/ubuntu/projects/EpiTar/data/processed/deepmirtar.csv",
    split=False
)
# run_experiment(
#     dataset_name=dataset_name, seed=1309, num_epochs=num_epochs,
#     batch_size=batch_size, save_dir=str(save_dir),
#     latent_dim=hyper_param["latent_dim"],
#     lr_head=hyper_param["lr_head"],
#     lr_bert=hyper_param["lr_bert"],
#     beta1_max=hyper_param["beta1"],
#     beta2_max=hyper_param["beta2"],
#     lambda1_max=hyper_param["lambda1"],
#     test_path=str(test_path), 
#     split=False,
#     for_ig=True
# )


    

