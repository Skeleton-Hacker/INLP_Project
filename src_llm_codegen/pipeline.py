import os
import sys
import pickle
import argparse
import pandas as pd

def load_model(model_path=None):
    if model_path is None:
        model_path = os.path.join(os.path.dirname(__file__), 'models', 'question_classifier.pkl')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Can't find model at {model_path}")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    return model

def classify_question(question, model=None):
    if model is None:
        model = load_model()
    
    question = str(question).strip()
    
    predicted_type = model.predict([question])[0]
    probabilities = model.predict_proba([question])[0]
    confidence = max(probabilities)
    prob_dict = dict(zip(model.classes_, probabilities))
    
    return {
        'question': question,
        'answer_type': predicted_type,
        'confidence': confidence,
        'class_probabilities': prob_dict
    }

def batch_classify(questions, model=None):
    if model is None:
        model = load_model()
    
    questions = [str(q).strip() for q in questions]
    
    predicted_types = model.predict(questions)
    probabilities = model.predict_proba(questions)
    
    results = []
    for i, (question, pred_type) in enumerate(zip(questions, predicted_types)):
        probs = probabilities[i]
        confidence = max(probs)
        prob_dict = dict(zip(model.classes_, probs))
        
        results.append({
            'question': question,
            'answer_type': pred_type,
            'confidence': confidence,
            'class_probabilities': prob_dict
        })
    
    return results

def process_csv(csv_file, question_col='question', model=None):
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return None
    
    if question_col not in df.columns:
        print(f"Column '{question_col}' not found in CSV. Available columns: {', '.join(df.columns)}")
        return None
    
    questions = df[question_col].fillna('').tolist()
    results = batch_classify(questions, model)
    
    df['answer_type'] = [r['answer_type'] for r in results]
    df['confidence'] = [r['confidence'] for r in results]
    
    return df

def format_result(result, verbose=False):
    output = f"Q: {result['question']}\nType: {result['answer_type']} (confidence: {result['confidence']:.2f})"
    
    if verbose:
        output += "\nClass probabilities:"
        for cls, prob in sorted(result['class_probabilities'].items(), key=lambda x: x[1], reverse=True):
            output += f"\n  {cls}: {prob:.4f}"
    
    return output

def run_interactive():
    print("Question Type Classifier")
    print("Type 'exit', 'quit', or press Ctrl+C to end the session.")
    print("Type 'verbose' to toggle detailed output.")
    print("-" * 50)
    
    model = load_model()
    verbose = False
    
    try:
        while True:
            question = input("\nEnter your question: ").strip()
            
            if question.lower() in ('exit', 'quit'):
                break
                
            if question.lower() == 'verbose':
                verbose = not verbose
                print(f"Verbose mode: {'ON' if verbose else 'OFF'}")
                continue
                
            if not question:
                continue
            
            result = classify_question(question, model)
            print("\n" + format_result(result, verbose))
            
    except KeyboardInterrupt:
        print("\nExiting...")
    
    print("\nThanks for using the Question Classifier!")

def main():
    parser = argparse.ArgumentParser(description='Classify questions by their expected answer type.')
    
    parser.add_argument('-q', '--question', type=str, help='Question to classify')
    parser.add_argument('-c', '--csv', type=str, help='CSV file containing questions')
    parser.add_argument('--col', type=str, default='question', help='Column name in CSV containing questions (default: question)')
    parser.add_argument('-o', '--output', type=str, help='Output CSV file path')
    parser.add_argument('-i', '--interactive', action='store_true', help='Run in interactive mode')
    parser.add_argument('-v', '--verbose', action='store_true', help='Show detailed output')
    parser.add_argument('-m', '--model', type=str, help='Path to model file')
    
    args = parser.parse_args()
    
    try:
        model = load_model(args.model)
    except Exception as e:
        print(f"Error loading model: {e}")
        return 1
    
    if args.interactive:
        run_interactive()
    elif args.csv:
        results_df = process_csv(args.csv, args.col, model)
        
        if results_df is not None:
            if args.output:
                try:
                    results_df.to_csv(args.output, index=False)
                    print(f"Results saved to {args.output}")
                except Exception as e:
                    print(f"Error saving results: {e}")
            else:
                print("\nClassification Results:")
                print("-" * 50)
                for _, row in results_df.iterrows():
                    print(f"Q: {row[args.col]}")
                    print(f"Type: {row['answer_type']} (confidence: {row['confidence']:.2f})")
                    print("-" * 50)
    elif args.question:
        result = classify_question(args.question, model)
        print(format_result(result, args.verbose))
    else:
        run_interactive()
    
    return 0

if __name__ == "__main__":
    sys.exit(main())