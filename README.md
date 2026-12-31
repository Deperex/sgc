# SGC

SGC is a PyTorch framework for comparing neural networks on tabular regression tasks. It trains each model with early stopping, restores the weights from the best validation epoch, and reports metrics separately for the training, validation, and test sets.

## Setup

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). Run the commands below from the repository root.

```bash
uv sync --locked
```

## Run a local experiment

This CPU example learns a linear relationship from synthetic data. It uses the repository's linear layer, trainer, and evaluator without downloading a dataset. The command sets `PYTHONPATH` because the runner imports modules relative to the `sgc/` directory.

```bash
PYTHONPATH=sgc uv run python - <<'PY'
import torch
from torch.utils.data import TensorDataset, random_split

from data.dataloader import create_dataloader
from evaluation.benchmarks import count_parameters
from evaluation.metrics import mae, mse, r2, rmse
from experiments.runner import run_experiment
from modules.projections import Linear
from training.losses import mse_loss


def dataloader_fn(seed):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(500, 2, generator=rng)
    y = 2 * x[:, :1] - x[:, 1:] + 0.5
    train, val, test = random_split(
        TensorDataset(x, y), [300, 100, 100], generator=rng
    )
    train_loader, test_loader, val_loader = create_dataloader(
        train, val, test, seed=seed, batch_size=32, num_workers=0
    )
    return train_loader, val_loader, test_loader


results = run_experiment(
    model_fn=lambda: Linear(2, 1),
    optimizer_fn=lambda params: torch.optim.Adam(params, lr=0.05),
    dataloader_fn=dataloader_fn,
    model_name="Linear",
    dataset_name="synthetic",
    loss_fn=mse_loss,
    metrics=[mse, rmse, mae, r2],
    benchmarks=[count_parameters],
    monitor="mse",
    mode="min",
    epochs=20,
    patience=5,
    device="cpu",
    seed=42,
)
print("Best epoch", results["training"]["best_epoch"])
print("Test metrics", results["test"])
print("Benchmarks", results["benchmarks"])
PY
```

The model has three trainable parameters, one weight per feature and a bias. To inspect the learning curve, use `results["training"]["history"]`. Each entry records the epoch, training loss, and validation metrics.

## Configure an experiment

[The runner](sgc/experiments/runner.py) sets the seed and calls three functions supplied by the experiment.

| Function | Responsibility |
| --- | --- |
| `dataloader_fn(seed)` | Prepare the datasets and return loaders in train, validation, test order. |
| `model_fn()` | Build a fresh model with the input and output dimensions already specified. |
| `optimizer_fn(parameters)` | Create the optimizer for the new model's parameters. |

Set `monitor` to the name of a function in `metrics`. Use `mode="min"` for MSE, RMSE, or MAE and `mode="max"` for R². Training stops after `patience` consecutive epochs without improvement.

[Benchmarks](sgc/evaluation/benchmarks.py) include trainable parameter count, model size in MiB, inference latency in seconds per batch, and throughput in samples per second. Timing benchmarks use a validation batch, so keep batch size and device consistent when comparing models.

## California Housing

[The reference experiment](sgc/main.py) defines a two-hidden-layer MLP with 128 units per layer, ReLU activations, and Adam. It uses a 60/20/20 train, validation, and test split and monitors validation MSE.

**Two changes are needed before running this entry point.** In `sgc/main.py`, pass `model_fn=lambda: model_fn(8, 1)` to the runner for the eight housing features and single target. In `dataloader_fn`, reorder the loaders as shown in the local example. [The loader helper](sgc/data/dataloader.py) currently returns the test loader second. Passing its output straight through would use the test set for early stopping.

## Add a dataset

1. Add a dataset name and Hugging Face repository ID to [the registry](sgc/data/registry.yaml).
2. Store the numeric data in a single split. [The dataset reader](sgc/data/dataset.py) loads the first split and reads `evaluation.yaml` from the dataset repository root.
3. List the input and target columns in that file. Their order determines the order of values in each float32 tensor.

For example, a dataset with two inputs and one target could use this metadata.

```yaml
task: regression
split_name: full
feature_columns: [area, rooms]
target_columns: [price]
```

### Optional publishing workflow

[The upload script](scripts/datasets/upload.py) loads a scikit-learn dataset, checks its columns against the YAML configuration, and publishes the data and metadata to Hugging Face. To inspect the command without uploading anything, run

```bash
uv run python -m scripts.datasets.upload --help
```

The script requires `--config_path`, `--dataset_name`, and `--hf_username`. Publishing requires write access to the destination. Review the visibility setting first. The supplied [California Housing configuration](scripts/datasets/configs/sklearn.yaml) sets `private: false`.
