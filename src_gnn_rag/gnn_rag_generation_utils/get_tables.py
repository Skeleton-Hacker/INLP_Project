from tqdm import tqdm
import pandas as pd
import os
import json
from datasets import Dataset, load_dataset

TRAIN_CSV = "data/train.csv"
VAL_CSV = "data/val.csv"
DATASETS_JSON = "data/datasets.json"

if all(os.path.exists(i) for i in (TRAIN_CSV, VAL_CSV, DATASETS_JSON)):
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    with open(DATASETS_JSON) as f:
        datasets = json.load(f)
else:
    all_qa_dataset = load_dataset("cardiffnlp/databench", name="qa", split="train")
    if not isinstance(all_qa_dataset, Dataset):
        raise ValueError("Could not pull dataset")

    all_qa_train = all_qa_dataset.to_pandas()
    if not isinstance(all_qa_train, pd.DataFrame):
        raise ValueError("Could not pull dataset")

    all_qa = all_qa_train[["question", "answer", "dataset"]]

    # Shuffle the dataset
    all_qa_shuffled = all_qa.sample(frac=1, random_state=42).reset_index(drop=True)

    # Compute split index
    split_index = int(len(all_qa_shuffled) * 0.9)
    train_df = all_qa_shuffled[:split_index]
    val_df = all_qa_shuffled[split_index:]
    train_df.to_csv(TRAIN_CSV, index=False)
    val_df.to_csv(VAL_CSV, index=False)

    datasets = list({i for i in all_qa["dataset"]})
    datasets.sort()
    with open(DATASETS_JSON, "w") as f:
        json.dump(datasets, f)


def dataset_to_table_name(name: str):
    """
    Dataset name begins with an integer. So make it begin with a character
    """
    return "".join(reversed(name.split("_")))


def make_columns_unique(df: pd.DataFrame):
    """
    Rename DataFrame columns so that they are unique in a case-insensitive way.
    If two columns differ only by case, a suffix is appended to later occurrences.
    """
    new_columns = []
    seen = {}
    for col in df.columns:
        lower = col.lower()
        if lower in seen:
            seen[lower] += 1
            new_col = f"{col}_{seen[lower]}"
        else:
            seen[lower] = 0
            new_col = col
        new_columns.append(new_col)
    df.columns = new_columns
    return df


# Base directory for saving all CSV files
BASE_DIR = "data/csv_datasets"

# Create the base directory if it doesn't exist
os.makedirs(BASE_DIR, exist_ok=True)

for dataset in tqdm(datasets, "Downloading datasets and saving to CSV"):
    table_name = dataset_to_table_name(dataset)

    # Create a directory for each table
    folder_path = os.path.join(BASE_DIR, table_name)
    os.makedirs(folder_path, exist_ok=True)

    # File path for the CSV
    csv_path = os.path.join(folder_path, f"{table_name}.csv")

    # Only create the CSV if it doesn't already exist
    if not os.path.exists(csv_path):
        # Read the parquet file directly
        df = pd.read_parquet(
            f"hf://datasets/cardiffnlp/databench/data/{dataset}/all.parquet"
        )
        df = make_columns_unique(df)

        # Save to CSV instead of SQL
        df.to_csv(csv_path, index=False)
        print(f"Saved {table_name} to {csv_path}")