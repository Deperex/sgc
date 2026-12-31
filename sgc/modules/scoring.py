import torch
import math
import torch.nn as nn

# x shape: (batch_size, num_features, embedding_dim)

class DotProduct(nn.Module):
    def forward(self, x, y):
        return x @ y.transpose(-2, -1)
    
class ScaledDotProduct(nn.Module):
    def forward(self, x, y):
        return ( x @ y.transpose(-2, -1) ) / math.sqrt(x.shape[-1])
    

    
    
    
