import torch
from torch.utils.data import DataLoader


def create_dataloader(
    train_dataset,
    val_dataset,
    test_dataset,
    seed,
    batch_size,
    num_workers
    
):
    generator = torch.Generator()
    generator.manual_seed(seed)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size = batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers
        
    )
    
    val_loader = DataLoader(
            val_dataset,
            batch_size = batch_size,
            shuffle=False,
            generator=generator,
            num_workers=num_workers
            
        )
    
    test_loader = DataLoader(
            test_dataset,
            batch_size = batch_size,
            shuffle=False,
            generator=generator,
            num_workers=num_workers
            
        )
    
    return train_loader, test_loader, val_loader
    
