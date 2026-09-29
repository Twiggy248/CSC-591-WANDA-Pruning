# Create task dataset

# Create Train Loader

# Create Calibration Loader

# Create eval loader

# src/data.py

################
# Example Code #
################

from datasets import load_dataset, DatasetDict
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding


def load_sst2() -> DatasetDict:
    """
    Load the GLUE SST-2 dataset.
    """
    return load_dataset("glue", "sst2")


def split_training_and_calibration(train_dataset, calibration_size=256, seed=42):
    """
    Split the original SST-2 training set into one for fine-tuning, and one for calibration
    """

    if calibration_size <= 0:
        raise ValueError("calibration_size must be greater than 0.")

    if calibration_size >= len(train_dataset):
        raise ValueError(
            "calibration_size must be smaller than the training dataset."
        )

    split = train_dataset.train_test_split(
        test_size=calibration_size,
        seed=seed,
        shuffle=True,
    )

    training_dataset = split["train"]
    calibration_dataset = split["test"]

    return training_dataset, calibration_dataset


def tokenize_dataset(dataset, tokenizer, max_length=128):
    """
    Tokenize provided dataset
    """

    def tokenize_batch(batch):
        return tokenizer(
            batch["sentence"],
            truncation=True,
            max_length=max_length,
        )

    tokenized_dataset = dataset.map(
        tokenize_batch,
        batched=True,
    )

    # Hugging Face models expect the training target under "labels".
    if "label" in tokenized_dataset.column_names:
        tokenized_dataset = tokenized_dataset.rename_column(
            "label",
            "labels",
        )

    # These columns are no longer required by the model.
    columns_to_remove = []

    if "sentence" in tokenized_dataset.column_names:
        columns_to_remove.append("sentence")

    if "idx" in tokenized_dataset.column_names:
        columns_to_remove.append("idx")

    if columns_to_remove:
        tokenized_dataset = tokenized_dataset.remove_columns(
            columns_to_remove
        )

    return tokenized_dataset


def prepare_sst2(tokenizer, calibration_size=256, max_length=128, seed=42):
    """
    Load, split, and tokenize SST-2. Resulting datasets are train (fine-tune), calibration, and validation
    """

    dataset = load_sst2()

    training_dataset, calibration_dataset = (
        split_training_and_calibration(
            dataset["train"],
            calibration_size=calibration_size,
            seed=seed,
        )
    )

    training_dataset = tokenize_dataset(
        training_dataset,
        tokenizer,
        max_length=max_length,
    )

    calibration_dataset = tokenize_dataset(
        calibration_dataset,
        tokenizer,
        max_length=max_length,
    )

    validation_dataset = tokenize_dataset(
        dataset["validation"],
        tokenizer,
        max_length=max_length,
    )

    return {
        "train": training_dataset,
        "calibration": calibration_dataset,
        "validation": validation_dataset,
    }


def create_dataloaders(datasets, tokenizer, train_batch_size=32, calibration_batch_size=16, evaluation_batch_size=64):
    """
    Create PyTorch DataLoaders for the prepared datasets.

    Dynamic padding is used so sequences are padded only to the longest
    sequence within each batch.
    """

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )

    train_loader = DataLoader(
        datasets["train"],
        batch_size=train_batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    calibration_loader = DataLoader(
        datasets["calibration"],
        batch_size=calibration_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    validation_loader = DataLoader(
        datasets["validation"],
        batch_size=evaluation_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    return {
        "train": train_loader,
        "calibration": calibration_loader,
        "validation": validation_loader,
    }