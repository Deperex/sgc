import math
import numpy as np


def drop_columns(dataset, columns):
    return dataset.remove_columns(columns)


def drop_rows(dataset, rows):
    rows = set(rows)

    return dataset.filter(
        lambda row, idx: idx not in rows,
        with_indices=True
    )


def drop_missing(dataset):
    return dataset.filter(
        lambda row: all(
            value is not None and
            not (isinstance(value, float) and math.isnan(value))
            for value in row.values()
        )
    )


def replace_infinite(dataset):
    def transform(row):
        return {
            col: None if isinstance(value, float)
            and math.isinf(value) else value
            for col, value in row.items()
        }

    return dataset.map(transform)

def split_data(dataset, seed, val_size, test_size):

    splits = dataset.train_test_split(
        test_size=test_size,
        seed=seed
    )

    test = splits["test"]

    splits = splits["train"].train_test_split(
        test_size=val_size / (1 - test_size),
        seed=seed
    )

    train = splits["train"]
    val = splits["test"]

    return train, val, test

def standardize(dataset, columns, mean, std, batch_size=4096):

    def transform(batch):
        for i, col in enumerate(columns):
            x = np.asarray(batch[col], dtype=np.float64)
            batch[col] = ((x - mean[i]) / std[i]).tolist()

        return batch

    return dataset.map(
        transform,
        batched=True,
        batch_size=batch_size
    )