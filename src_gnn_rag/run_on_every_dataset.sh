#!/bin/bash

DATASETS_DIR="data/csv_datasets"
sh clean.sh

for dataset in "$DATASETS_DIR"/*/; do
    dataset_name=$(basename "$dataset")
    echo "Processing dataset: $dataset_name"

    python gnn_rag_generation_utils/convert_csv_to_kg.py --dataset $dataset_name
    sh copy_gnnrag.sh $dataset_name $1
    sh $1/scripts/train.sh
    sh $1/scripts/evaluate.sh
    sh $1/scripts/retrieval_augmentation.sh
    sh $1/scripts/run_llm.sh

done
