import math 

import torch
import torch.nn as nn

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        bound = 1 / math.sqrt(in_features)
        nn.init.uniform(self.weight, -bound, bound)
        nn.init.uniform(self.bias, -bound, bound)
        
    def forward(self, x): 
        return x @ self.weight.T + self.bias
    
class FeatureWiseLinear(nn.Module):
    def __init__(self, D, d, dout):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(D, d, dout))
        self.bias = nn.Parameter(torch.empty(D, dout))
        bound = 1 / math.sqrt(d)
        nn.init.uniform(self.weight, -bound, bound)
        nn.init.uniform(self.bias, -bound, bound)
        
    def forward(self, x):
        # x shape = (B, D, d)
        # weight shape = (D, d, dout)
        
        out = x.unsqueeze(-2) @ self.weight # shape = (B, D, 1, dout)
        return out.squeeze(-2) + self.bias
    
