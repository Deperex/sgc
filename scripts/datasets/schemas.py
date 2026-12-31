from typing import Literal
from pathlib import Path

from pydantic import BaseModel, ConfigDict
import yaml

# Dataclass to validate dataset upload config yaml file
class DatasetUploadConfig(BaseModel):
   
    model_config = ConfigDict(extra="forbid") # Yaml must contain the fields below else error
    loader: str
    hub_name: str
    task: Literal["regression", "classification"] # literals only allow these two strings as inputs for this feature of the yaml config file
    feature_columns: list[str]
    target_columns: list[str]
    invalid_values: Literal["reject", "allow"]
    private: bool = False # All uploads will be public by default
    split_name: str = "full" # Means we are not splitting the datasets into train and test - will be handled by evaluator

