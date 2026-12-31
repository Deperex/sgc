import time
import torch

def count_parameters(model, x=None, trainable_only=True):
    return sum(
        p.numel()
        for p in model.parameters()
        if not trainable_only or p.requires_grad
    )
    
def model_size(model, x=None):
    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    buffer_bytes = sum(
        b.numel() * b.element_size()
        for b in model.buffers()
    )

    return (parameter_bytes + buffer_bytes) / 1024**2

@torch.no_grad()
def inference_latency(model, x, warmup=10, runs=100):
    
    model.eval()
    for _ in range(warmup):
        model(x)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    start = time.perf_counter()
    for _ in range(runs):
        model(x)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    end = time.perf_counter()
    
    return (end - start) / runs

def throughput(model, x, warmup=10, runs=100):
    latency = inference_latency(model, x, warmup, runs)

    return x.shape[0] / latency