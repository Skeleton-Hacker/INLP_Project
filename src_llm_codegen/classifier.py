import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import re
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

class QuestionFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.features_seen = None
    
    def fit(self, X, y=None):
        all_features = {}
        
        for question in X:
            features = self._extract_features(question.lower())
            for feature in features:
                all_features[feature] = 1
        
        self.features_seen = sorted(list(all_features.keys()))
        return self
    
    def transform(self, X):
        if self.features_seen is None:
            raise ValueError("QuestionFeatureExtractor has not been fitted yet.")
        
        result = []
        
        for question in X:
            question_features = self._extract_features(question.lower())
            row = [1 if feature in question_features else 0 for feature in self.features_seen]
            result.append(row)
        
        return np.array(result)
    
    def _extract_features(self, question):
        features = {}
        
        numeric_patterns = [
            r"how many", r"how much", r"count of", r"number of", 
            r"total", r"sum", r"average", r"mean", r"median", 
            r"percentage", r"percent", r"ratio", r"proportion",
            r"maximum", r"minimum", r"max", r"min", r"highest", r"lowest",
            r"cost", r"price", r"value", r"amount", r"score", r"rate", 
            r"depth", r"height", r"length", r"width", r"weight", r"age"
        ]
        
        for pattern in numeric_patterns:
            if re.search(pattern, question):
                features[f"num_{pattern.replace(' ', '_')}"] = 1
        
        if question.startswith(("is ", "are ", "does ", "do ", "can ", "has ", "have ", "did ")):
            features["bool_yesno_starter"] = 1
        
        boolean_patterns = [
            r"is there", r"are there", r"does.+exist", r"do.+exist",
            r"is it", r"are they", r"can", r"could", r"would", r"should",
            r"all", r"every", r"any", r"no", r"none", r"always", r"never"
        ]
        
        for pattern in boolean_patterns:
            if re.search(pattern, question):
                features[f"bool_{pattern.replace(' ', '_')}"] = 1
        
        list_starters = [
            r"list", r"enumerate", r"name", r"specify", r"identify",
            r"what are( the)?", r"which are( the)?"
        ]
        
        for starter in list_starters:
            if re.search(f"^{starter}", question):
                features[f"list_starts_with_{starter.replace(' ', '_').replace('?', '').replace('(', '').replace(')', '')}"] = 1
        
        list_patterns = [
            r"(list|name|enumerate|give|provide|show).+top \d+",
            r"(list|name|enumerate|give|provide|show).+bottom \d+",
            r"(list|name|enumerate|give|provide|show).+\d+ (most|least)",
            r"top \d+", r"bottom \d+", r"\d+ (highest|lowest)",
            r"most common \d+", r"least common \d+",
            r"the \d+ (most|least)", r"the \d+ (highest|lowest)"
        ]
        
        for pattern in list_patterns:
            if re.search(pattern, question):
                features[f"list_{pattern.replace(' ', '_')}"] = 1
        
        if re.search(r"(what|which|who|list|name|enumerate) (are|were) the \d+", question):
            features["list_multiple_items"] = 1
        
        text_patterns = [
            r"^what is", r"^what was", r"^what's", r"^what type", r"^what kind",
            r"^which", r"^who", r"^whose", r"^where",
            r"name of", r"title of", r"called", r"referred to as",
            r"category", r"type", r"genre", r"species", r"brand", r"model"
        ]
        
        for pattern in text_patterns:
            if re.search(pattern, question):
                features[f"text_{pattern.replace(' ', '_').replace('^', 'starts_')}"] = 1
        
        question_marks = question.count('?')
        if question_marks > 0:
            features["has_question_mark"] = 1
            
        numbers = len(re.findall(r'\d+', question))
        if numbers > 0:
            features["has_numbers"] = 1
            features[f"number_count_{min(numbers, 3)}"] = 1
        
        word_count = len(question.split())
        features[f"word_count_{min(word_count//5*5, 20)}"] = 1
            
        return features

class QuestionTypeClassifier:
    def __init__(self, model_type='logistic_regression'):
        self.model_type = model_type
        
        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            stop_words='english',
            lowercase=True
        )
        
        self.feature_extractor = QuestionFeatureExtractor()
        
        if model_type == 'naive_bayes':
            self.model = MultinomialNB()
        elif model_type == 'logistic_regression':
            self.model = LogisticRegression(max_iter=1000, class_weight='balanced', C=1.0)
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        self.pipeline = Pipeline([
            ('features', FeatureUnion([
                ('text', Pipeline([
                    ('tfidf', self.tfidf)
                ])),
                ('custom', self.feature_extractor)
            ])),
            ('classifier', self.model)
        ])
        
        self.classes_ = None
    
    def fit(self, X, y):
        self.pipeline.fit(X, y)
        self.classes_ = self.pipeline.classes_
        return self
    
    def predict(self, X):
        return self.pipeline.predict(X)
    
    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)
    
    def evaluate(self, X, y):
        try:
            y_pred = self.predict(X)
            
            accuracy = accuracy_score(y, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y, y_pred, average='weighted')
            
            print(f"Metrics:")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1 Score:  {f1:.4f}")
            
            # Get standard classification report 
            report = classification_report(y, y_pred, output_dict=True)
            
            # Print modified report with accuracy instead of support
            print("\nDetailed Classification Report:")
            print(f"{'':20s} {'precision':>10s} {'recall':>10s} {'f1-score':>10s} {'accuracy':>10s}")
            print(f"{'-'*60}")
            
            # Per-class metrics
            for cls in self.classes_:
                cls_precision = report[cls]['precision']
                cls_recall = report[cls]['recall']
                cls_f1 = report[cls]['f1-score']
                
                # Calculate per-class accuracy (correct predictions for this class / total samples)
                cls_mask = (y == cls)
                cls_accuracy = accuracy_score(y[cls_mask], y_pred[cls_mask]) if any(cls_mask) else 0
                
                print(f"{cls:20s} {cls_precision:10.4f} {cls_recall:10.4f} {cls_f1:10.4f} {cls_accuracy:10.4f}")
            
            # Average metrics
            print(f"{'-'*60}")
            print(f"{'weighted avg':20s} {report['weighted avg']['precision']:10.4f} "
                  f"{report['weighted avg']['recall']:10.4f} {report['weighted avg']['f1-score']:10.4f} "
                  f"{accuracy:10.4f}")
            
            # Create confusion matrix
            cm = confusion_matrix(y, y_pred, labels=self.classes_)
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=self.classes_, yticklabels=self.classes_)
            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.title('Confusion Matrix')
            plt.tight_layout()
            
            os.makedirs('plots', exist_ok=True)
            plt.savefig(f'plots/confusion_matrix_{self.model_type}.png')
            plt.close()
            
            return accuracy, precision, recall, f1
        except Exception as e:
            print(f"Error during evaluation: {e}")
            print("Trying in-sample evaluation...")
            try:
                in_sample_pred = self.predict(X)
                print(f"In-sample accuracy: {accuracy_score(y, in_sample_pred):.4f}")
            except Exception as e2:
                print(f"In-sample evaluation also failed: {e2}")
            return None, None, None, None
    
    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, filepath):
        with open(filepath, 'rb') as f:
            return pickle.load(f)

def simple_train_test(train_df):
    filtered_df = train_df[train_df['answer'] != 'UNKNOWN']
    
    train_q, val_q, train_a, val_a = train_test_split(
        filtered_df['question'], filtered_df['answer'], 
        test_size=0.2, random_state=42, stratify=filtered_df['answer']
    )
    
    models = ['naive_bayes', 'logistic_regression', 'random_forest']
    results = {}
    
    for model_type in models:
        print(f"\n--- Training {model_type} ---")
        model = QuestionTypeClassifier(model_type=model_type)
        model.fit(train_q, train_a)
        
        try:
            accuracy, precision, recall, f1 = model.evaluate(val_q, val_a)
            if accuracy is not None:
                results[model_type] = (accuracy, precision, recall, f1)
        except Exception as e:
            print(f"Error evaluating {model_type}: {e}")
    
    if results:
        best_model_type = max(results, key=lambda k: results[k][0])  # Choose best based on accuracy
        acc, prec, rec, f1 = results[best_model_type]
        print(f"\nBest model: {best_model_type}")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        return best_model_type
    else:
        print("No model performed successfully. Defaulting to logistic_regression")
        return 'logistic_regression'

def main():
    val_file = '/home/yajatr/YajatR/Sem4/INLP/Project/INLP-project/classifier/val_processed.csv'
    train_file = '/home/yajatr/YajatR/Sem4/INLP/Project/INLP-project/classifier/train_processed.csv'
    
    if not os.path.exists(train_file):
        print(f"Error: Training file not found at {train_file}")
        return
    
    print("Loading training data...")
    train_df = pd.read_csv(train_file)
    
    print(f"Training dataset shape: {train_df.shape}")
    print("\nTraining answer type distribution:")
    print(train_df['answer'].value_counts())
    
    train_df = train_df[train_df['answer'] != 'UNKNOWN']
    print(f"After removing UNKNOWN class: {train_df.shape}")
    
    print("\nFinding the best model...")
    best_model_type = simple_train_test(train_df)
    
    print("\nTraining final model on all data...")
    best_model = QuestionTypeClassifier(model_type=best_model_type)
    best_model.fit(train_df['question'], train_df['answer'])
    
    model_dir = '/home/yajatr/YajatR/Sem4/INLP/Project/INLP-project/classifier/models'
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'question_classifier.pkl')
    best_model.save(model_path)
    print(f"Model saved to {model_path}")
    
    if os.path.exists(val_file):
        print("\nEvaluating on validation set...")
        val_df = pd.read_csv(val_file)
        
        if 'UNKNOWN' in val_df['answer'].values:
            val_df = val_df[val_df['answer'] != 'UNKNOWN']
            print("Removed UNKNOWN samples from validation set")
        
        print(f"Validation set shape: {val_df.shape}")
        print(val_df['answer'].value_counts())
        
        best_model.evaluate(val_df['question'], val_df['answer'])
    else:
        print(f"\nNo validation file found, using holdout set...")
        X_train, X_test, y_train, y_test = train_test_split(
            train_df['question'], train_df['answer'], 
            test_size=0.2, random_state=100, stratify=train_df['answer']
        )
        print(f"Holdout set size: {len(X_test)} samples")
        best_model.evaluate(X_test, y_test)

if __name__ == "__main__":
    main()