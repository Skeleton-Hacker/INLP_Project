import pandas as pd
import re
import ast

def determine_answer_type(answer):
    """
    Determine the type of answer based on its content.
    
    Types:
    - BOOLEAN: True/False answers
    - NUMERIC: Single numeric values
    - LIST: Lists of items
    - TEXT: Single text values (names, entities, etc.)
    """
    if pd.isna(answer):
        return "UNKNOWN"
    
    answer_str = str(answer).strip()
    
    # Check if it's a boolean
    if answer_str.lower() in ['true', 'false']:
        return "BOOLEAN"
    
    # Check if it's a list
    if answer_str.startswith('[') and answer_str.endswith(']'):
        try:
            parsed = ast.literal_eval(answer_str)
            if isinstance(parsed, list):
                return "LIST"
        except:
            pass
    
    # Check if it's a numeric value
    try:
        float(answer_str)
        return "NUMERIC"
    except ValueError:
        pass
    
    # If not any of the above, it's a text answer
    return "TEXT"

def convert_csv_file(input_path, output_path):
    """
    Convert the CSV file by:
    1. Removing the dataset column
    2. Changing the answer column to contain the type of answer
    """
    # Read the CSV file
    df = pd.read_csv(input_path)
    
    # Create a copy of the dataframe with only the question and answer columns
    new_df = df[['question', 'answer']].copy()
    
    # Store original answers for analysis
    original_answers = new_df['answer'].copy()
    
    # Determine the type of each answer
    new_df['answer'] = original_answers.apply(determine_answer_type)
    
    # Save the new CSV file
    new_df.to_csv(output_path, index=False)
    
    print(f"Converted CSV saved to {output_path}")
    
    # Print statistics about the answer types
    types_count = new_df['answer'].value_counts()
    print("\nDistribution of answer types:")
    for type_name, count in types_count.items():
        print(f"{type_name}: {count} ({count/len(new_df)*100:.1f}%)")
    
    # Print some examples of each type
    print("\nExamples of each answer type:")
    for answer_type in types_count.index:
        examples = []
        for i, (q, a, t) in enumerate(zip(df['question'], original_answers, new_df['answer'])):
            if t == answer_type and len(examples) < 3:
                examples.append(f"Q: {q}\nOriginal A: {a}\nType: {t}\n")
        
        print(f"\n--- {answer_type} Examples ---")
        print("\n".join(examples))

if __name__ == "__main__":
    input_file = "/home/yajatr/YajatR/Sem4/INLP/Project/INLP-project/classifier/val.csv"
    output_file = "/home/yajatr/YajatR/Sem4/INLP/Project/INLP-project/classifier/val_processed.csv"
    convert_csv_file(input_file, output_file)