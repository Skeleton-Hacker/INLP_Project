#!/bin/bash

cp -r ../GNN-RAG/gnn gnn/
cp -r ../GNN-RAG/llm llm/
if [ -f "llm/entities_names.json" ]; then
    rm llm/entities_names.json
elif [ -f "entity_names.json" ]; then
    rm entity_names.json
fi
cp -r gnn-rag-output/data/knowledge_graphs/$1/entity_names.json llm/
mkdir -p gnn/checkpoint
mkdir -p gnn/checkpoint/pretrain
mkdir -p gnn/data/
mkdir -p gnn/data/knowledge_graphs/
mkdir -p gnn/config/
cp -r $2/data/knowledge_graphs/$1 gnn/data/knowledge_graphs/
cp -r $2/gnn/config/* gnn/config/
cp -r $2/llm/* llm/

# copy the llm_jsonl files over
cp -r $2/llm_jsonl/$1/* llm/rmanluo/$1/

# copy the patches over
cp -r gnn_rag_generation_utils/GNN_fixes/dataset_load.py gnn/
cp -r gnn_rag_generation_utils/GNN_fixes/parsing.py gnn/
cp -r gnn_rag_generation_utils/GNN_fixes/train_model.py gnn/
cp -r gnn_rag_generation_utils/GNN_fixes/evaluate.py gnn/
cp -r gnn_rag_generation_utils/LLM_fixes/llama.py llm/src/llms/language_models/llama.py
cp -r gnn_rag_generation_utils/LLM_fixes/predict_answer.py llm/src/qa_prediction/predict_answer.py
cp -r gnn_rag_generation_utils/LLM_fixes/graph_utils.py llm/src/utils/graph_utils.py
cp -r gnn_rag_generation_utils/LLM_fixes/qa_prediction/* llm/src/qa_prediction/

mkdir -p llm/rmanluo/$1/
