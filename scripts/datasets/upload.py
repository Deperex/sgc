from sklearn import datasets as sklearn_datasets
import argparse

from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi
import yaml

from scripts.datasets.schemas import DatasetUploadConfig
from scripts.datasets.loaders import load_sklearn_dataset, load_local_dataset, load_config


def validate_dataset(dataset: Dataset, config: DatasetUploadConfig) -> None:
   
    expected = set(config.feature_columns) | set(config.target_columns)
    actual = set(dataset.column_names)
    missing = expected - actual
    unexpected = actual - expected
    errors = []
    if missing:
        errors.append(f"Missing columns: {', '.join(sorted(missing))}")
    if unexpected:
        errors.append(f"Unexpected columns: {', '.join(sorted(unexpected))}")
    if errors:
        raise ValueError("Dataset columns don't match the YAML.\n" + "\n".join(errors))
    
def upload_dataset(dataset: Dataset, config: DatasetUploadConfig, namespace: str,) -> None:
    
    repo_id = f"{namespace}/{config.hub_name}"
    metadata = config.model_dump(
        include={"task", "split_name", "feature_columns", "target_columns"}
    )
    evaluation_yaml = yaml.safe_dump(metadata, sort_keys=False).encode("utf-8")
    dataset_dict = DatasetDict({config.split_name: dataset})
    dataset_dict.push_to_hub(repo_id=repo_id, private=config.private)
    HfApi().upload_file(
        path_or_fileobj=evaluation_yaml,
        path_in_repo="evaluation.yaml",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Publish evaluation metadata",
    )
    print(f"Uploaded dataset and evaluation.yaml to https://huggingface.co/datasets/{repo_id}")
    
def parse_args():
    
    parser = argparse.ArgumentParser(description="Upload a dataset to the Hugging Face Hub.")
    parser.add_argument(
        "--config_path", type=str, required=True, help="Path to the dataset upload config YAML file."
    )
    parser.add_argument(
        "--dataset_name", type=str, required=True, help="Name of the dataset to upload."
    )
    parser.add_argument(
        "--hf_username", type=str, required=True, help="Hugging Face username."
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = args.config_path
    dataset_name = args.dataset_name
    namespace = args.hf_username

    config = load_config(config_path, dataset_name)
    dataset = load_sklearn_dataset(config)
    validate_dataset(dataset, config)
    upload_dataset(dataset, config, namespace)
    
if __name__ == "__main__":
    main()
