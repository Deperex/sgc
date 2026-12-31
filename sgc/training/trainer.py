import copy
import time

from evaluation.evaluator import evaluate
from tqdm.auto import tqdm

def train_epoch(model, dataloader, optimizer, loss_fn, device):
    model.train()

    total_loss = 0
    total_samples = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        predictions = model(x)
        loss = loss_fn(predictions, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.shape[0]
        total_samples += x.shape[0]

    return total_loss / total_samples


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_fn,
    metrics,
    monitor,
    epochs,
    device,
    patience,
    mode="min"
):
    if mode not in ("min", "max"):
        raise ValueError("mode must be 'min' or 'max'")

    history = []
    best_score = float("inf") if mode == "min" else -float("inf")
    best_state = None
    best_epoch = None
    epochs_without_improvement = 0

    start = time.perf_counter()
    for epoch in  tqdm(range(epochs), desc="Training"):

        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        val_results = evaluate(model, val_loader, metrics, device)

        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val": val_results})
        score = val_results[monitor]

        if mode == "min":
            improved = score < best_score
        else:
            improved = score > best_score

        if improved:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        tqdm.write( f"Epoch {epoch + 1} Loss: {train_loss:.4f} {monitor}: {score:.4f}")

        if epochs_without_improvement >= patience:
            tqdm.write(f"Early stopping at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "training_time": time.perf_counter() - start
    }