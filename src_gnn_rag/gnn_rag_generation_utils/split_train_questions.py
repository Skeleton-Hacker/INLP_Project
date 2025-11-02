from pathlib import Path
import pandas

DATA_DIR = Path(__file__).parent.parent / "data"
CSV_DATASETS = DATA_DIR / "csv_datasets"

SPLIT_COL_NAME = "dataset"


def dataset_to_table_name(name: str):
    return "".join(reversed(name.split("_")))


df = pandas.read_csv(DATA_DIR / "train.csv")

for value in df[SPLIT_COL_NAME].unique():
    subset = df[df[SPLIT_COL_NAME] == value].drop(columns=[SPLIT_COL_NAME])
    subset.to_csv(
        CSV_DATASETS / dataset_to_table_name(value) / "questions.csv", index=False
    )
