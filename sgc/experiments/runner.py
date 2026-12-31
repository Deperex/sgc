from utils import set_seed
from training.trainer import train
from evaluation.evaluator import evaluate_all


def run_experiment(
    model_fn,
    optimizer_fn,
    dataloader_fn,
    model_name,
    dataset_name,
    loss_fn, # update parameters
    metrics, # all metrics we wanna track
    benchmarks,
    monitor, # used to track model performance and store best checkpoint
    epochs,
    patience,
    device,
    seed,
    mode="min"
):
    set_seed(seed)

    train_loader, val_loader, test_loader = dataloader_fn(seed)

    model = model_fn().to(device)
    optimizer = optimizer_fn(model.parameters())

    training_results = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        metrics=metrics,
        monitor=monitor,
        epochs=epochs,
        device=device,
        patience=patience,
        mode=mode
    )

    results = evaluate_all(
        model=model,
        model_name=model_name,
        dataset_name=dataset_name,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        metrics=metrics,
        benchmarks=benchmarks,
        device=device,
        seed=seed
    )

    results["training"] = training_results

    return results

def run_experiments(seeds, **kwargs):
    results = []

    for seed in seeds:
        print(f"\nRunning experiment with seed {seed}")

        result = run_experiment(seed=seed, **kwargs)
        results.append(result)

    return results