import torch

@torch.no_grad()
def evaluate(model, dataloader, metrics, device):
    model.eval()
    
    predictions = []
    targets = []
    
    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)
        
        y_pred = model(X)
        predictions.append(y_pred)
        targets.append(y)

    predictions = torch.cat(predictions, dim=0)
    targets = torch.cat(targets, dim=0)

    results = {}

    for metric in metrics:
        results[metric.__name__] = metric(
            predictions, targets
        ).item()

    return results


def evaluate_all(
    model,
    model_name,
    dataset_name,
    train_loader,
    val_loader,
    test_loader,
    metrics,
    benchmarks,
    device,
    seed
):
    loaders = {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader
    }

    results = {
        "model": model_name,
        "dataset": dataset_name,
        "seed": seed
    }

    for name, loader in loaders.items():
        results[name] = evaluate(
            model, loader, metrics, device
        )
        
    results["benchmarks"] = {}

    if benchmarks:
        x, _ = next(iter(val_loader))
        x = x.to(device)

        for benchmark in benchmarks:
            results["benchmarks"][benchmark.__name__] = benchmark(
                model, x
            )

    return results
    
    
    