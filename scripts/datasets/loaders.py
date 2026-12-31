from pathlib import Path

import yaml
from sklearn import datasets as sklearn_datasets
from datasets import Dataset, DatasetDict
from scripts.datasets.schemas import DatasetUploadConfig

# Function to load the dataset upload config yaml file and return a DatasetUploadConfig object
def load_config(config_path: Path, dataset_name: str) -> DatasetUploadConfig:
    
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    dataset_config = config["datasets"].get(dataset_name)
    if dataset_config is None:
        raise ValueError(f"Dataset '{dataset_name}' not found in config")
    
    return DatasetUploadConfig(**dataset_config)

def load_sklearn_dataset(config: DatasetUploadConfig,) -> Dataset:
    
    loader = getattr(sklearn_datasets, config.loader, None)
    if loader is None or not callable(loader):
        raise ValueError(f"Unknown scikit-learn loader: {config.loader}")

    sklearn_dataset = loader(as_frame=True)
    if sklearn_dataset.frame is None:
        raise ValueError(f"{config.loader} did not return a DataFrame.")

    return Dataset.from_pandas(sklearn_dataset.frame, preserve_index=False,)

def load_local_dataset(path: Path) -> Dataset:
    
    readers = {
        ".csv": Dataset.from_csv,
        ".json": Dataset.from_json,
        ".jsonl": Dataset.from_json,
        ".parquet": Dataset.from_parquet,
    }
    reader = readers.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Unsupported dataset file format: {path.suffix}")
    
    return reader(str(path))

