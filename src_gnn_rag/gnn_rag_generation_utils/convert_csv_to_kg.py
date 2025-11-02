from pathlib import Path
import pandas as pd
import json
import numpy as np
import argparse
import os
import re
import random
import shutil
from tqdm import tqdm
from collections import defaultdict


def load_csv_data(csv_path):
    """Load CSV data into a pandas DataFrame"""
    return pd.read_csv(csv_path)


def define_schema(df, relationships_path):
    """Define entities and relations based on the dataframe and a relationship config file"""
    # Load relationship definitions from JSON
    with open(relationships_path, 'r') as f:
        relationships = json.load(f)

    # Create entity dictionaries (mapping entity values to IDs)
    entity2id = {}
    id2entity = {}
    entity_id = 0

    # Create relation dictionaries
    relation2id = {}
    id2relation = {}
    relation_id = 0

    # Extract entities from columns specified in relationships
    for rel in relationships:
        head_col = rel["head_column"]
        tail_col = rel["tail_column"]

        # Ensure columns exist in the dataframe
        if head_col not in df.columns or tail_col not in df.columns:
            raise ValueError(f"Column {head_col} or {tail_col} not found in CSV data")

        # Add unique values from head column to entity dictionary
        for value in df[head_col].unique():
            if pd.notna(value) and str(value) not in entity2id:
                entity2id[str(value)] = entity_id
                id2entity[entity_id] = str(value)
                entity_id += 1

        # Add unique values from tail column to entity dictionary
        for value in df[tail_col].unique():
            if pd.notna(value) and str(value) not in entity2id:
                entity2id[str(value)] = entity_id
                id2entity[entity_id] = str(value)
                entity_id += 1

        # Add relation to relation dictionary
        relation = rel["relation_name"]
        if relation not in relation2id:
            relation2id[relation] = relation_id
            id2relation[relation_id] = relation
            relation_id += 1

    return entity2id, id2entity, relation2id, id2relation


def create_triples(df, entity2id, relation2id, relationships_path):
    """Create (head, relation, tail) triples for the knowledge graph"""
    with open(relationships_path, 'r') as f:
        relationships = json.load(f)

    triples = []

    for rel in relationships:
        head_col = rel["head_column"]
        tail_col = rel["tail_column"]
        relation = rel["relation_name"]

        # Filter out rows where any of the columns have NaN values
        valid_rows = df[(~df[head_col].isna()) & (~df[tail_col].isna())]

        for _, row in valid_rows.iterrows():
            head = str(row[head_col])
            tail = str(row[tail_col])

            # Ensure head and tail exist in entity2id (defensive check)
            if head not in entity2id:
                print(f"Warning: Head entity '{head}' not found in entity2id, skipping triple")
                continue
            if tail not in entity2id:
                print(f"Warning: Tail entity '{tail}' not found in entity2id, skipping triple")
                continue

            # Create a triple with IDs
            triple = {
                "head": entity2id[head],
                "relation": relation2id[relation],
                "tail": entity2id[tail]
            }
            triples.append(triple)

    return triples


def create_kg_format(triples, entity2id, relation2id, id2entity, id2relation):
    """Create knowledge graph in a format compatible with GNN-RAG"""
    # Create knowledge graph dictionary
    kg = {
        "entities": {str(ent_id): name for ent_id, name in id2entity.items()},
        "relations": {str(rel_id): name for rel_id, name in id2relation.items()},
        "triples": []
    }

    # Add triples to knowledge graph
    for triple in triples:
        kg["triples"].append({
            "head": triple["head"],
            "relation": triple["relation"],
            "tail": triple["tail"]
        })

    # Create adjacency lists (used by GNN-RAG)
    adj_lists = defaultdict(list)

    # Ensure all entity IDs are initialized
    for entity_id in id2entity.keys():
        adj_lists[entity_id]  # This initializes the key with an empty list in the defaultdict

    # Process triples to build adjacency lists
    for triple in triples:
        head = triple["head"]
        relation = triple["relation"]
        tail = triple["tail"]

        # Validate entity IDs just in case
        if head not in id2entity or tail not in id2entity:
            print(f"Warning: Invalid entity ID in triple: {triple}")
            continue

        # Add tail to head's adjacency list with relation
        if (relation, tail) not in adj_lists[head]:
            adj_lists[head].append((relation, tail))

        # For bidirectional graphs, also add head to tail's adjacency list
        # with inverse relation
        inv_rel = relation + len(relation2id)
        if (inv_rel, head) not in adj_lists[tail]:
            adj_lists[tail].append((inv_rel, head))

    # Convert defaultdict back to regular dict for return
    return kg, dict(adj_lists)


def extract_entities_from_text(text, entity2id):
    """Extract entity mentions from text that match entities in our KB"""
    entities = []
    entity_ids = []
    found_entity_names = set()  # To track unique entities

    # Sort entities by length (descending) to match longest entities first
    sorted_entities = sorted(entity2id.keys(), key=len, reverse=True)

    # Case insensitive text for matching
    text_lower = text.lower()

    # First pass: exact matching
    for entity_name in sorted_entities:
        # Skip empty or None entities
        if not entity_name:
            continue

        entity_lower = entity_name.lower()
        # Use word boundaries to match whole words or phrases
        pattern = r'\b' + re.escape(entity_lower) + r'\b'
        if re.search(pattern, text_lower):
            if entity_name not in found_entity_names:
                entities.append(entity_name)
                entity_ids.append(entity2id[entity_name])
                found_entity_names.add(entity_name)

    # Second pass: partial matching for multi-word entities
    if not entities:  # Only try partial matching if no exact matches found
        for entity_name in sorted_entities:
            if not entity_name or len(entity_name.split()) <= 1:
                continue  # Skip single-word entities for partial matching

            entity_lower = entity_name.lower()
            words = entity_lower.split()
            # If at least half of the words appear in the text in order
            min_words = max(1, len(words) // 2)
            matches = 0
            for word in words:
                if word in text_lower:
                    matches += 1

            if matches >= min_words:
                if entity_name not in found_entity_names:
                    entities.append(entity_name)
                    entity_ids.append(entity2id[entity_name])
                    found_entity_names.add(entity_name)

    return entities, entity_ids


def normalize_entity_name(name):
    """Normalize entity name for better matching"""
    if not name:
        return ""
    # Convert to lowercase
    name = name.lower()
    # Remove extra whitespace
    name = re.sub(r'\s+', ' ', name).strip()
    return name


def validate_qa_entities(qa_pairs, entity2id, id2entity):
    """Validate that all entities in QA pairs exist in entity2id."""
    missing_entities = set()
    valid_pairs = []

    # Create normalized entity lookup for better matching
    normalized_entity_lookup = {}
    for entity_name, entity_id in entity2id.items():
        norm_name = normalize_entity_name(entity_name)
        if norm_name:
            normalized_entity_lookup[norm_name] = (entity_name, entity_id)

    for pair in qa_pairs:
        valid_answers = []

        for answer in pair['answers']:
            # 1. Check for exact match
            if answer['text'] in entity2id:
                answer['kb_id'] = entity2id[answer['text']]
                valid_answers.append(answer)
                continue

            # 2. Try case-insensitive matching
            norm_answer = normalize_entity_name(answer['text'])
            if norm_answer in normalized_entity_lookup:
                correct_name, entity_id = normalized_entity_lookup[norm_answer]
                corrected_answer = answer.copy()
                corrected_answer['text'] = correct_name
                corrected_answer['kb_id'] = entity_id
                valid_answers.append(corrected_answer)
                continue

            # 3. Try partial matching for multi-word entities
            found_match = False
            if ' ' in norm_answer:
                best_match = None
                highest_similarity = 0

                for norm_entity, (entity_name, entity_id) in normalized_entity_lookup.items():
                    # Calculate word overlap
                    answer_words = set(norm_answer.split())
                    entity_words = set(norm_entity.split())

                    # Skip if entity is single word and answer is multi-word
                    if len(entity_words) == 1 and len(answer_words) > 1:
                        continue

                    if answer_words and entity_words:
                        intersection = answer_words.intersection(entity_words)
                        union = answer_words.union(entity_words)
                        similarity = len(intersection) / len(union)

                        if similarity > highest_similarity and similarity > 0.5:  # At least 50% match
                            highest_similarity = similarity
                            best_match = (entity_name, entity_id)

                if best_match:
                    entity_name, entity_id = best_match
                    corrected_answer = answer.copy()
                    corrected_answer['text'] = entity_name
                    corrected_answer['kb_id'] = entity_id
                    valid_answers.append(corrected_answer)
                    found_match = True

            if not found_match:
                missing_entities.add(answer['text'])

        if valid_answers:
            # Update pair with valid answers only
            updated_pair = pair.copy()
            updated_pair['answers'] = valid_answers
            valid_pairs.append(updated_pair)

    if missing_entities:
        print(f"Warning: {len(missing_entities)} entities in answers not found in entity2id:")
        print(f"Examples: {list(sorted(missing_entities))[:10]}")

    print(f"Kept {len(valid_pairs)} valid QA pairs out of {len(qa_pairs)}")
    return valid_pairs


def create_subgraph_for_entity(entity_id, adj_lists, max_hops=2, max_nodes=100):
    """Create a subgraph centered around an entity with limited number of hops"""
    visited = set([entity_id])
    subgraph_entities = {entity_id}
    subgraph_triples = []

    # BFS to expand subgraph
    queue = [(entity_id, 0)]  # (entity, hop_distance)
    while queue and len(subgraph_entities) < max_nodes:
        current_entity, hops = queue.pop(0)

        if hops >= max_hops:
            continue

        # Add neighbors to subgraph
        if current_entity in adj_lists:
            for relation, neighbor in adj_lists[current_entity]:
                subgraph_triples.append([current_entity, relation, neighbor])
                if neighbor not in subgraph_entities:
                    subgraph_entities.add(neighbor)
                    if len(subgraph_entities) >= max_nodes:
                        break
                    queue.append((neighbor, hops + 1))

    return list(subgraph_entities), subgraph_triples


def process_question_answer_pairs(questions_df, entity2id, id2entity, adj_lists):
    """Process question-answer pairs from a dataframe with support for array answers"""
    qa_pairs = []
    question_words = set()

    for i, row in tqdm(questions_df.iterrows(), total=len(questions_df), desc="Processing QA pairs"):
        question = row['question']
        answer_text = row['answer']

        # Parse array answers - handle both string representations and actual arrays
        answers = []
        if isinstance(answer_text, str) and answer_text.startswith('[') and answer_text.endswith(']'):
            try:
                # Try to parse as a Python list
                answer_list = eval(answer_text)
                if isinstance(answer_list, list):
                    answers = answer_list
                else:
                    answers = [answer_text]  # Fallback to treating as a single answer
            except:
                # If parsing fails, try simpler string splitting
                answer_text = answer_text.strip('[]')
                answers = [a.strip().strip("'\"") for a in answer_text.split(',')]
        else:
            answers = [answer_text]  # Single answer

        # Remove empty answers - handle different data types properly
        filtered_answers = []
        for a in answers:
            # Convert to string for checking if empty
            if a is None:
                continue

            # Convert various data types to string for processing
            a_str = str(a)
            if a_str and not (a_str.isspace() if isinstance(a, str) else False) and a_str != "''":
                filtered_answers.append(a)

        answers = filtered_answers

        if not answers:
            print(f"Warning: No valid answers found for question: {question}")
            continue

        # Extract words from question for word2id
        question_tokens = re.findall(r'\w+', question.lower())
        question_words.update(question_tokens)

        # Extract entities mentioned in the question
        mentioned_entities, mentioned_entity_ids = extract_entities_from_text(question, entity2id)

        if not mentioned_entity_ids:
            print(f"Warning: No entities found in question: {question}. Using all entities as context.")
            # For analytical questions, we might need to use the entire graph
            # Take a random sample of entities as context
            all_entities = list(entity2id.values())
            if len(all_entities) > 10:
                context_entities = random.sample(all_entities, 10)  # Use 10 random entities as context
            else:
                context_entities = all_entities

            mentioned_entity_ids = context_entities
            mentioned_entities = [id2entity[eid] for eid in context_entities]

        # Find all answer entities
        answer_entities = []
        for ans in answers:
            # Convert answer to string for entity matching
            ans_str = str(ans)
            potential_matches = [(ans_str, -1)]  # Default to using the answer text as-is

            # Try to match with entities in the KB
            for entity_name, entity_id in entity2id.items():
                pattern = r'\b' + re.escape(entity_name) + r'\b'
                if re.search(pattern, ans_str, re.IGNORECASE):
                    potential_matches = [(entity_name, entity_id)]
                    break

            answer_entities.append({
                "kb_id": potential_matches[0][1],  # entity_id or -1 if not found
                "text": potential_matches[0][0]  # entity_name or raw text
            })

        # Create combined subgraph for all mentioned entities
        subgraph_entities = set()
        subgraph_triples = []

        for entity_id in mentioned_entity_ids:
            entities, triples = create_subgraph_for_entity(entity_id, adj_lists)
            subgraph_entities.update(entities)
            subgraph_triples.extend(triples)

        # Create QA pair
        qa_pair = {
            "id": f"q{i}",
            "question": question,
            "entities": mentioned_entity_ids,
            "entities_text": mentioned_entities,
            "subgraph": {
                "entities": list(subgraph_entities),
                "tuples": subgraph_triples
            },
            "answers": answer_entities,
            "q_entity": mentioned_entities,
            "choices": []
        }
        qa_pair["graph"] = qa_pair["subgraph"]["tuples"]


        qa_pairs.append(qa_pair)

    return qa_pairs, question_words

def create_llm_qa_jsonl(qa_pairs, id2entity, id2relation, output_path):
    """
    Write an LLM-friendly JSONL file with names in the 'graph' field.
    """
    llm_qa_pairs = []
    for pair in qa_pairs:
        answer_names = [ans.get("text") for ans in pair.get("answers", []) if ans.get("text")]
        # Convert subgraph triples from IDs to names
        graph_triples = [
            [id2entity.get(h, str(h)), id2relation.get(r, str(r)), id2entity.get(t, str(t))]
            for h, r, t in pair["subgraph"]["tuples"]
        ]
        llm_pair = {
            "id": pair["id"],
            "question": pair["question"],
            "q_entity": pair.get("entities_text", []),  # names (strings)
            "a_entity": answer_names,  # NEW: answer entity/entities as names
            "answer": answer_names,
            "choices": [],
            "graph": graph_triples
        }
        llm_qa_pairs.append(llm_pair)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in llm_qa_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[INFO] LLM QA JSONL saved to: {output_path}")


def create_all_necessary_files(qa_pairs, kg, entity2id, id2entity, relation2id, id2relation, output_dir, dataset_name):
    """Create all files needed by GNN-RAG in the exact format required"""
    # Create directory structure
    kg_dir = os.path.join(output_dir, "data", "knowledge_graphs", dataset_name)
    os.makedirs(kg_dir, exist_ok=True)

    # Create splits
    random.shuffle(qa_pairs)
    total = len(qa_pairs)
    train_size = int(total * 0.7)
    valid_size = int(total * 0.15)

    train_pairs = qa_pairs[:train_size]
    valid_pairs = qa_pairs[train_size:train_size + valid_size]
    test_pairs = qa_pairs[train_size + valid_size:]

    # # 1. Create entity2id and relation2id files as expected by dataset_load.py
    # with open(os.path.join(kg_dir, "entities.txt"), 'w') as f:
    #     for entity_id, entity_name in id2entity.items():
    #         f.write(f"{entity_id}\t{entity_name}\n")

    num_rel = len(id2relation)
    with open(os.path.join(kg_dir, "relations.txt"), 'w') as f:
        for rel_id, rel_name in id2relation.items():
            f.write(f"{rel_id}\t{rel_name}\n")
        for rel_id, rel_name in id2relation.items():
            f.write(f"{rel_id + num_rel}\tinverse_{rel_name}\n")

    # 2. Create train/dev/test.json files - these are the main files used by dataset_load.py
    def save_json_lines(pairs, filename):
        with open(os.path.join(kg_dir, filename), 'w') as f:
            for pair in pairs:
                # Add 'answer' key as a list of answer texts for LLM compatibility
                pair_to_write = pair.copy()
                pair_to_write["answer"] = [a["text"] for a in pair.get("answers", [])]
                f.write(json.dumps(pair_to_write) + "\n")

    save_json_lines(train_pairs, "train.json")
    save_json_lines(valid_pairs, "dev.json")
    save_json_lines(test_pairs, "test.json")

    # 3. Create vocab.txt file (required for tokenization)
    # Extract words from questions, entity names, and relation names
    vocab = set()

    # Special tokens for BERT-like models
    special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab.update(special_tokens)

    # Add words from questions
    for pair in qa_pairs:
        question = pair['question'].lower()
        words = re.findall(r'\w+', question)
        vocab.update(words)

    # Add words from entity names
    for name in entity2id.keys():
        words = re.findall(r'\w+', name.lower())
        vocab.update(words)

    # Add words from relation names
    for name in relation2id.keys():
        words = re.findall(r'\w+', name.lower())
        vocab.update(words)

    # Save vocab.txt
    with open(os.path.join(kg_dir, "vocab.txt"), 'w') as f:
        # Special tokens first
        for token in special_tokens:
            f.write(f"{token}\n")

        # Then our vocabulary
        for word in sorted(list(vocab - set(special_tokens))):
            if word:  # Skip empty strings
                f.write(f"{word}\n")

    # 4. Create KG triplet files (required for GNN-RAG knowledge graph)
    # Format: head_id relation_id tail_id
    with open(os.path.join(kg_dir, "train.txt"), 'w') as f:
        for triple in kg["triples"]:
            f.write(f"{triple['head']}\t{triple['relation']}\t{triple['tail']}\n")

    # Copy to valid and test (same KG for all splits)
    shutil.copy(os.path.join(kg_dir, "train.txt"), os.path.join(kg_dir, "valid.txt"))
    shutil.copy(os.path.join(kg_dir, "train.txt"), os.path.join(kg_dir, "test.txt"))

    # 5. Create word2id file (required by dataset_load.py)
    word2id = {word: i for i, word in enumerate(list(vocab))}
    with open(os.path.join(kg_dir, "word2id"), 'w') as f:
        for word in word2id:
            f.write(f"{word}\n")

    # 6. Save entity_names.json (used for verbalization)
    entity_names = {str(entity_id): name for entity_id, name in id2entity.items()}
    with open(os.path.join(kg_dir, "entity_names.json"), 'w') as f:
        json.dump(entity_names, f, indent=2)

    # 7. Create rel_word_idx.npy (needed for relation word embeddings)
    # Extract words from relation names for embedding lookup
    rel_words = []
    max_rel_words = 0
    for rel_name in relation2id.keys():
        words = re.findall(r'\w+', rel_name.lower())
        rel_words.append(words)
        max_rel_words = max(max_rel_words, len(words))

    # Ensure max_rel_words is at least 1 to avoid broadcasting errors
    max_rel_words = max(max_rel_words, 1)

    # Create npy arrays
    rel_word_idx = np.full((len(relation2id), max_rel_words), len(word2id), dtype=int)
    for rel_id, words in enumerate(rel_words):
        for j, word in enumerate(words):
            if j < max_rel_words and word in word2id:
                rel_word_idx[rel_id, j] = word2id[word]

    np.save(os.path.join(kg_dir, "rel_word_idx.npy"), rel_word_idx)

    # 8. Create rel_texts.npy for tokenized relation representations
    # This file is used when relation_word_emb=True and lm=sbert
    try:
        # Import here to avoid requiring dependency when not needed
        from transformers import AutoTokenizer

        # Use the same tokenizer as in dataset_load.py
        tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        # Fixed tokenization length based on GNN-RAG code - ensure it's never zero
        max_token_len = max(10, 1)

        # Create array for tokenized relations (with space for inverse relations)
        num_relations = len(relation2id)
        pad_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)

        # Use a fixed token length (at least 1)
        max_token_len = max(10, 1)  # Set a minimum size of 1

        rel_texts = np.full((num_relations * 2 + 1, max_token_len), pad_id, dtype=int)

        # Tokenize each relation
        for rel_id, rel_name in id2relation.items():
            # Create a display name for the relation
            display_name = " ".join(word for word in rel_words[rel_id] if word)
            if not display_name:
                display_name = rel_name  # Fallback to original name

            # Tokenize forward relation
            tokens = tokenizer.encode_plus(
                text=display_name,
                max_length=max_token_len,
                padding="max_length",
                truncation=True,
                return_attention_mask=False
            )
            rel_texts[rel_id] = tokens["input_ids"]

            # Tokenize inverse relation
            inv_tokens = tokenizer.encode_plus(
                text=f"inverse {display_name}",
                max_length=max_token_len,
                padding="max_length",
                truncation=True,
                return_attention_mask=False
            )
            rel_texts[rel_id + num_relations] = inv_tokens["input_ids"]

        # Save the tokenized relations
        if rel_texts.shape[1] == 0:
            # Fix the array shape if it has zero width
            fixed_rel_texts = np.full((rel_texts.shape[0], 10), pad_id, dtype=int)
            np.save(os.path.join(kg_dir, "rel_texts.npy"), fixed_rel_texts)
            print(f"Fixed rel_texts.npy with shape {fixed_rel_texts.shape}")
        else:
            np.save(os.path.join(kg_dir, "rel_texts.npy"), rel_texts)
            print(f"Created rel_texts.npy with shape {rel_texts.shape}")
    except ImportError:
        print("Warning: transformers package not found. Creating a dummy rel_texts.npy file.")
        # Create a dummy file if transformers is not available
        rel_texts = np.ones((len(relation2id) * 2 + 1, 10), dtype=int)
        np.save(os.path.join(kg_dir, "rel_texts.npy"), rel_texts)

    # 9. Create empty word_emb.npy (placeholder for word embeddings)
    word_emb = np.random.randn(len(word2id), 300) * 0.1  # Initialize with small random values
    np.save(os.path.join(kg_dir, "word_emb.npy"), word_emb)

    # 10. Create chars.txt (required by the model)
    chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    with open(os.path.join(kg_dir, "chars.txt"), 'w') as f:
        for char in chars:
            f.write(f"{char}\n")

    # 11. Create subgraph folders to avoid errors
    subgraph_dir = os.path.join(kg_dir, "subgraphs")
    os.makedirs(os.path.join(subgraph_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(subgraph_dir, "valid"), exist_ok=True)
    os.makedirs(os.path.join(subgraph_dir, "test"), exist_ok=True)

    print(f"Created all necessary files in {kg_dir}")
    return train_pairs, valid_pairs, test_pairs


def setup_gnn_config(output_dir, dataset_name):
    """Create configuration files and directories for GNN-RAG"""
    # Create config directory
    config_dir = os.path.join(output_dir, "gnn", "config")
    os.makedirs(config_dir, exist_ok=True)

    # Create dataset config
    config = {
        "name": dataset_name,
        "kg_path": f"data/knowledge_graphs/{dataset_name}/",
        "use_inverse_relation": True,
        "use_self_loop": True,
        "relation_word_emb": True,
        "data_eff": False,
        "entity2id": "entities.txt",
        "relation2id": "relations.txt",
        "word2id": "vocab.txt",
        "q_type": "seq",
        "max_local_entity": 300,
        "max_facts": 1000
    }

    with open(os.path.join(config_dir, f"{dataset_name}.config.json"), 'w') as f:
        json.dump(config, f, indent=2)

    # Create run scripts
    scripts_dir = os.path.join(output_dir, "scripts")
    os.makedirs(scripts_dir, exist_ok=True)

    with open(os.path.join(scripts_dir, "train.sh"), 'w') as f:
        f.write(f"""#!/bin/bash
cd gnn
python main.py ReaRev \\
  --entity_dim 100 \\
  --num_epoch 100 \\
  --batch_size 8 \\
  --eval_every 5 \\
  --data_folder data/knowledge_graphs/{dataset_name}/ \\
  --lm sbert \\
  --num_iter 3 \\
  --num_ins 2 \\
  --num_gnn 3 \\
  --relation_word_emb True \\
  --experiment_name {dataset_name}_model
""")

    with open(os.path.join(scripts_dir, "evaluate.sh"), 'w') as f:
        f.write(f"""#!/bin/bash
cd gnn
python main.py ReaRev \\
  --entity_dim 100 \\
  --batch_size 8 \\
  --data_folder data/knowledge_graphs/{dataset_name}/ \\
  --lm sbert \\
  --num_iter 3 \\
  --num_ins 2 \\
  --num_gnn 3 \\
  --relation_word_emb True \\
  --is_eval \\
  --load_experiment {dataset_name}_model-final.ckpt

# Copy the test.info file to the llm component
mkdir -p ../llm/results/gnn/{dataset_name}/rearev-sbert/
cp checkpoint/pretrain/_test.info ../llm/results/gnn/{dataset_name}/rearev-sbert/
cp -r data/knowledge_graphs/{dataset_name}/*.json ../llm/results/gnn/{dataset_name}/rearev-sbert/
""")

    # Create directory for LLM dataset module
    llm_dataset_dir = os.path.join(output_dir, "llm", "rmanluo", dataset_name)
    os.makedirs(llm_dataset_dir, exist_ok=True)

    # Create __init__.py for the LLM dataset module
    with open(os.path.join(llm_dataset_dir, "__init__.py"), 'w') as f:
        f.write(f"""from datasets import Dataset
import json
import os

def get_dataset(split):
    # Get directory containing this script
    this_dir = os.path.dirname(os.path.abspath(__file__))

    if split == "train":
        filename = os.path.join(this_dir, "train.json")
    elif split in ["validation", "dev"]:
        filename = os.path.join(this_dir, "dev.json")
    else:
        filename = os.path.join(this_dir, "test.json")

    data = []
    if os.path.exists(filename):
        with open(filename) as f:
            for line in f:
                item = json.loads(line)
                answers = item.get("answers", [])
                # Always create 'answer' as a list (possibly empty)
                data_item = {{
                    "id": item.get("id"),
                    "question": item.get("question"),
                    "answer": [a.get("text", "") for a in answers],
                    "q_entity": item.get("entities_text")
                }}
                data.append(data_item)

    return Dataset.from_dict({{"data": data}})
""")

    # Create run_llm.sh script
    with open(os.path.join(scripts_dir, "run_llm.sh"), 'w') as f:
        f.write(f"""#!/bin/bash
cd llm

# Run the LLM component
python src/qa_prediction/predict_answer.py \\
  --model_name RoG \\
  -d {dataset_name} \\
  --prompt_path prompts/llama2_predict.txt \\
  --rule_path_g1 results/gen_rule_path/{dataset_name}/RoG/test/predictions_3_False.jsonl \\
  --rule_path_g2 results/gnn/{dataset_name}/rearev-sbert/_test.info \
  --model_path rmanluo/RoG \\
  --predict_path results/KGQA-GNN-RAG/{dataset_name} \\
  --cot
""")

    scripts_dir = os.path.join(output_dir, "scripts")
    os.makedirs(scripts_dir, exist_ok=True)
    ra_script_path = os.path.join(scripts_dir, "retrieval_augmentation.sh")

    with open(ra_script_path, "w") as f:
        f.write(f"""#!/bin/bash
    # Runs LLM-based retrieval augmentation (relation path generation) for GNN-RAG

    # Adjust these paths as needed
    DATASET="./{dataset_name}"
    MODEL_NAME="RoG"
    MODEL_PATH="rmanluo/RoG"
    SPLIT="test"
    N_BEAM=3

    cd llm

    python src/qa_prediction/gen_rule_path.py \
      --model_name $MODEL_NAME \
      --model_path $MODEL_PATH \
      -d $DATASET \
      --split $SPLIT \
      --n_beam $N_BEAM \
      --prompt_path prompts/llama2_predict.txt

    cp -r rmanluo/$DATASET/*.json results/gen_rule_path/$DATASET/RoG/test/
    echo "[INFO] Retrieval augmentation complete."
    """)
    os.chmod(ra_script_path, 0o755)
    print(f"[INFO] Created retrieval augmentation script at: {ra_script_path}")

    # Make scripts executable
    os.chmod(os.path.join(scripts_dir, "train.sh"), 0o755)
    os.chmod(os.path.join(scripts_dir, "evaluate.sh"), 0o755)
    os.chmod(os.path.join(scripts_dir, "run_llm.sh"), 0o755)


def preprocess_answers(questions_df):
    """Handle numeric and boolean answers by converting them to strings in the knowledge base"""
    # List of fields that might contain numeric or boolean values we need to convert to strings
    processed_df = questions_df.copy()

    # Convert the 'answer' column values to strings if they're not already
    processed_df['answer'] = processed_df['answer'].apply(
        lambda x: str(x) if not isinstance(x, str) else x
    )

    print("Preprocessed answers to ensure all are strings")
    return processed_df

def convert_csv_to_kg_with_qa(csv_path, relationships_path, questions_path, output_dir, dataset_name):
    """Convert CSV data to knowledge graph format for GNN-RAG, using existing QA pairs"""
    print("Loading CSV data...")
    df = load_csv_data(csv_path)

    print("Loading question-answer pairs...")
    questions_df = pd.read_csv(questions_path)
    questions_df = preprocess_answers(questions_df)

    print("Defining schema...")
    entity2id, id2entity, relation2id, id2relation = define_schema(df, relationships_path)

    print("Creating triples...")
    triples = create_triples(df, entity2id, relation2id, relationships_path)

    print(f"Created {len(triples)} triples from {len(df)} rows")

    print("Creating knowledge graph format...")
    kg, adj_lists = create_kg_format(triples, entity2id, relation2id, id2entity, id2relation)

    print("Processing question-answer pairs...")
    qa_pairs, question_words = process_question_answer_pairs(
        questions_df, entity2id, id2entity, adj_lists
    )
    all_answer_texts = set()
    for pair in qa_pairs:
        for answer in pair['answers']:
            ans_text = str(answer['text']).strip()
            all_answer_texts.add(ans_text)
    next_entity_id = max(entity2id.values()) + 1 if entity2id else 0
    for ans_text in sorted(all_answer_texts):
        if ans_text not in entity2id:
            entity2id[ans_text] = next_entity_id
            id2entity[next_entity_id] = ans_text
            next_entity_id += 1
    print(f"[INFO] Added derived answers as pseudo-entities.")

    # === IMMEDIATELY WRITE entities.txt HERE ===
    kg_dir = os.path.join(output_dir, "data", "knowledge_graphs", dataset_name)
    os.makedirs(kg_dir, exist_ok=True)
    with open(os.path.join(kg_dir, "entities.txt"), "w", encoding="utf-8") as f:
        for entity_id in sorted(id2entity):
            f.write(f"{entity_id}\t{id2entity[entity_id]}\n")
    print(f"[INFO] Wrote entities.txt with {len(id2entity)} entities including pseudo-entities.")

    # Now write all other files and proceed as normal

    print("Creating all necessary files for GNN-RAG...")
    train_pairs, valid_pairs, test_pairs = create_all_necessary_files(
        qa_pairs, kg, entity2id, id2entity, relation2id, id2relation, output_dir, dataset_name
    )

    print("Setting up GNN configuration...")
    setup_gnn_config(output_dir, dataset_name)

    print(
        f"Knowledge graph created with {len(entity2id)} entities, {len(relation2id)} relations, and {len(triples)} triples.")
    print(f"Created {len(train_pairs)} training, {len(valid_pairs)} validation, and {len(test_pairs)} test QA pairs.")
    print(f"Files saved to {os.path.join(output_dir, 'data', 'knowledge_graphs', dataset_name)}")

    # === LLM JSONL GENERATION (NEW) ===
    llm_dir = os.path.join(output_dir, "llm_jsonl", dataset_name)
    os.makedirs(llm_dir, exist_ok=True)
    create_llm_qa_jsonl(train_pairs, id2entity, id2relation, os.path.join(llm_dir, "train.json"))
    create_llm_qa_jsonl(valid_pairs, id2entity, id2relation, os.path.join(llm_dir, "dev.json"))
    create_llm_qa_jsonl(test_pairs, id2entity, id2relation, os.path.join(llm_dir, "test.json"))

    print("\n=== NEXT STEPS ===")
    print(f"1. Copy the generated files to the GNN-RAG directory structure:")
    print(f"   ./copy_gnnrag.sh {dataset_name} {output_dir}")

    print(f"\n2. Run the training script:")
    print(f"   sh {output_dir}/scripts/train.sh")

    print(f"\n3. After training, run the evaluation script:")
    print(f"   sh {output_dir}/scripts/evaluate.sh")

    print(f"\n4. Run retrieval augmentation (LLM rule path generation):")
    print(f"   sh {output_dir}/scripts/retrieval_augmentation.sh")

    print(f"\n5. Finally, run the LLM component:")
    print(f"   sh {output_dir}/scripts/run_llm.sh")


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Convert CSV data to knowledge graph format for GNN-RAG')

    parser.add_argument('--dataset', type=str, required=True,
                        help='Name of the dataset')

    parser.add_argument('--output', type=str, default='gnn-rag-output',
                        help='Directory to save the knowledge graph files (default: gnn-rag-output)')

    parser.add_argument('--datadir', type=str, default="data",
                        help='Name of the dataset')

    return parser.parse_args()


if __name__ == "__main__":
    try:
        # Parse command-line arguments
        args = parse_arguments()

        datadir = Path(args.datadir)
        args.csv = datadir / "csv_datasets" / args.dataset / f"{args.dataset}.csv"
        args.questions = datadir / "csv_datasets" / args.dataset / f"questions.csv"
        args.relationships = datadir / "relationships" / f"{args.dataset}.json"

        # Check if files exist
        if not os.path.exists(args.csv):
            raise FileNotFoundError(f"CSV file not found: {args.csv}")
        if not os.path.exists(args.relationships):
            raise FileNotFoundError(f"Relationships JSON file not found: {args.relationships}")
        if not os.path.exists(args.questions):
            raise FileNotFoundError(f"Questions CSV file not found: {args.questions}")

        # Convert CSV to knowledge graph with existing QA pairs
        convert_csv_to_kg_with_qa(args.csv, args.relationships, args.questions, args.output, args.dataset)

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()