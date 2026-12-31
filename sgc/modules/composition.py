import torch
import torch.nn as nn 

# Module composition classes
class Parallel(nn.Module):
    def __init__(self, *modules, merge):
        super().__init__()
        self.modules_list = nn.ModuleList(modules)
        self.merge = merge
        
    def forward(self, x):
        outputs = [module(x) for module in self.modules_list]
        return self.merge(*outputs)
    
class Sequential(nn.Module):
    def __init__(self, *modules):
        super().__init__()
        self.modules_list = nn.ModuleList(modules)
        
    def forward(self, x):
        for module in self.modules_list:
            x = module(x)
        return x
    
# A module is an operation applied to an input tensor
class Residual(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        
    def forward(self, x):
        return x + self.module(x)
    
# Tensor compositions




# Methods to merge outputs from parallel modules    
class Concatenate(nn.Module):
    def forward(self, *inputs):
        return torch.cat(inputs, dim=-1)
    
class Add(nn.Module):
    def forward(self, *inputs):
        return sum(inputs)
    
