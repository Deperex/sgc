import torch
from torch.utils.data import Dataset
from datasets import load_dataset
import yaml
from pathlib import Path
from huggingface_hub import hf_hub_download


class TabularDataset(Dataset):
    def __init__(self, dataset, feature_columns, target_columns):
        self.dataset = dataset
        self.feature_columns = feature_columns
        self.target_columns = target_columns

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        row = self.dataset[idx]

        # Lazy convert required x and y values into tensors to be processed rather than storing the entire dataset in RAM
        x = torch.tensor(
            [row[col] for col in self.feature_columns],
            dtype=torch.float32
        )
        
        y = torch.tensor(
            [row[col] for col in self.target_columns],
            dtype=torch.float32
        )

        return x, y
    

def retrieve_dataset(dataset_name):
    with open(Path(__file__).parent / "registry.yaml", "r") as f:
        registry = yaml.safe_load(f)

    repo_id = registry["datasets"][dataset_name]

    dataset = next(iter(load_dataset(repo_id).values()))

    metadata_path = hf_hub_download(
        repo_id=repo_id,
        filename="evaluation.yaml",
        repo_type="dataset"
    )

    with open(metadata_path, "r") as f:
        metadata = yaml.safe_load(f)

    return dataset, metadata
