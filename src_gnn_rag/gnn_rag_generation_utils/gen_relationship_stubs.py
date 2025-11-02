import csv
import json
from pathlib import Path

DATA_FOLDER = Path(__file__).parent.parent / "data"

RELATIONSHIPS_FOLDER = DATA_FOLDER / "relationships"
DATASETS_FOLDER = DATA_FOLDER / "csv_datasets"


def get_csv_header(file_path: Path) -> tuple[list[str], list[str]]:
    with open(file_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile)
        header = next(reader)
        sample_record = next(reader)
    return header, sample_record


def make_relationships_stubs(dataset: str):
    dataset_path = DATASETS_FOLDER / dataset / f"{dataset}.csv"
    relationships_path = RELATIONSHIPS_FOLDER / f"{dataset}.json"

    headers, sample_record = get_csv_header(dataset_path)
    print(f"Loaded dataset '{dataset}' with headers:")
    for i, (header, sample) in enumerate(zip(headers, sample_record)):
        print(f"{i}: {header} ({sample})")

    inp = input("Please enter the index of the header you want to use as a base: ")
    try:
        head = headers[int(inp)]
    except (ValueError, IndexError):
        print("Invalid input. Please enter a number.")
        return

    ret = []
    for tail in headers:
        if tail != head:
            ret.append(
                {
                    "head_column": head,
                    "relation_name": f"{head} to {tail}",
                    "tail_column": tail,
                }
            )

    with open(relationships_path, "w", encoding="utf-8") as jsonfile:
        json.dump(ret, jsonfile, indent=4)

    print(f"Saved relationships to {relationships_path}\n")


if __name__ == "__main__":
    for dataset in DATASETS_FOLDER.iterdir():
        if dataset.is_dir():
            make_relationships_stubs(dataset.name)
