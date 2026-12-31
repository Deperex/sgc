import torch
import torch.nn as nn

class ReLU(nn.Module):
    def forward(self, x):
        return torch.clamp(x, min=0)
    
class Sigmoid(nn.Module):
    def forward(self, x):
        return 1 / (1 + torch.exp(-x))
    
class Softmax(nn.Module):
    def forward(self, x):
        return torch.exp(x) / torch.sum(torch.exp(x), dim=-1, keepdim=True)
    

    