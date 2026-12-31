import torch
import torch.nn as nn

# Gorishniy, Rubachev and Babenko's NeurIPS 2022
class Periodic(nn.Module):
    def __init__(self, in_features, d, sigma):
        super().__init__()
        self.frequencies = nn.Parameter(torch.empty(in_features, d))
        nn.init.normal_(self.frequencies, mean=0, std=sigma)        
        
    def forward(self, x):
        
        x = x.unsqueeze(-1)
        angles = 2 * torch.pi * x * self.frequencies
        sin_components = torch.sin(angles)
        cos_components = torch.cos(angles)
        return torch.cat([sin_components, cos_components], dim=-1)
        
        
        
        
        