import torch

from data.dataset import retrieve_dataset, TabularDataset
from data.preprocessing import (
    drop_missing,
    replace_infinite,
    split_data,

)
from data.dataloader import create_dataloader
from experiments.runner import run_experiments

from modules.projections import Linear
from modules.composition import Sequential
from modules.activations import ReLU

from training.losses import mse_loss
from evaluation.metrics import mse, rmse, mae, r2
from evaluation.benchmarks import count_parameters

DATASET_NAME = "california_housing"
MODEL_NAME = "MLP"

SEEDS = [42]
BATCH_SIZE = 128
LEARNING_RATE = 0.001
EPOCHS = 100
PATIENCE = 10

VAL_SIZE = 0.2
TEST_SIZE = 0.2
NUM_WORKERS = 0

HIDDEN = 128

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def dataloader_fn(seed):
    dataset, metadata = retrieve_dataset(DATASET_NAME)

    features = metadata["feature_columns"]
    targets = metadata["target_columns"]

    dataset = replace_infinite(dataset)
    dataset = drop_missing(dataset)

    train, val, test = split_data(dataset, seed, VAL_SIZE, TEST_SIZE)

    train_dataset = TabularDataset(train, features, targets)
    val_dataset = TabularDataset(val, features, targets)
    test_dataset = TabularDataset(test, features, targets)

    return create_dataloader(
        train_dataset,
        val_dataset,
        test_dataset,
        seed=seed,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )
    
def model_fn(num_features, num_targets):
    return Sequential(
        Linear(num_features, HIDDEN), 
        ReLU(), 
        Linear(HIDDEN, HIDDEN), 
        ReLU(), 
        Linear(HIDDEN, num_targets)
        ) 
    
def optimizer_fn(parameters):
    return torch.optim.Adam(
        parameters, 
        lr=LEARNING_RATE
    )
    
def main():
    results = run_experiments(
        model_fn=model_fn,
        optimizer_fn=optimizer_fn,
        dataloader_fn=dataloader_fn,
        model_name=MODEL_NAME,
        dataset_name=DATASET_NAME,
        loss_fn=mse_loss,
        metrics=[mse, rmse, mae, r2],
        benchmarks=[count_parameters],
        monitor="mse",
        epochs=EPOCHS,
        patience=PATIENCE,
        device=DEVICE,
        seeds=SEEDS,
        mode="min"
    )

    print(results)


if __name__ == "__main__":
    main()
    


