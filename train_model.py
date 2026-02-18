"""
Fake News Detection Model Training Script
Trains a machine learning model to detect fake news using a realistic dataset
"""

import pandas as pd
import numpy as np
import pickle
import re
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
print("Downloading NLTK data...")
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

class FakeNewsDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.model = LogisticRegression(max_iter=1000, random_state=42)
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """
        Text preprocessing pipeline
        """
        if pd.isna(text):
            return ""
        
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove @mentions and #hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Clean up extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for word in tokens:
            if word not in self.stop_words and len(word) > 2:
                try:
                    processed_tokens.append(self.lemmatizer.lemmatize(word))
                except Exception:
                    processed_tokens.append(word)
        
        return ' '.join(processed_tokens)
    
    def load_and_prepare_data(self):
        """
        Load datasets and prepare for training
        Uses local fake_real_news.csv dataset
        """
        print("Loading datasets...")
        
        if not os.path.exists('fake_real_news.csv'):
            raise FileNotFoundError(
                "fake_real_news.csv not found!\n"
                "Please run: python generate_dataset.py first"
            )
        
        df = pd.read_csv('fake_real_news.csv')
        print(f"✓ Loaded {len(df)} articles from fake_real_news.csv")
        
        # Combine title and text
        if 'title' in df.columns and 'text' in df.columns:
            df['content'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
        elif 'content' not in df.columns:
            if 'title' in df.columns:
                df['content'] = df['title']
            else:
                df['content'] = df['text']
        
        print(f"Dataset: {len(df)} samples  |  Fake: {len(df[df['label']==0])}  |  Real: {len(df[df['label']==1])}")
        
        return df
    
    def train(self):
        """
        Complete training pipeline
        """
        # Load data
        df = self.load_and_prepare_data()
        
        # Preprocess text
        print("\nPreprocessing text...")
        df['cleaned_text'] = df['content'].apply(self.preprocess_text)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            df['cleaned_text'], df['label'], 
            test_size=0.2, random_state=42, stratify=df['label']
        )
        
        print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")
        
        # Feature extraction
        print("\nExtracting features with TF-IDF...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Train model
        print("Training Logistic Regression model...")
        self.model.fit(X_train_tfidf, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_tfidf)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train_tfidf, y_train, cv=5)
        
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        print(f"\nTest Accuracy : {accuracy*100:.2f}%")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['Fake News', 'Real News']))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print(f"\nCross-Validation (5-fold): {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
        
        # Save model
        print("\nSaving model and vectorizer...")
        with open('model.pkl', 'wb') as f:
            pickle.dump(self.model, f)
        with open('vectorizer.pkl', 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        print("✓ Model saved successfully!")
        
        return accuracy

if __name__ == "__main__":
    print("🚀 Starting Fake News Detection Model Training\n")
    
    detector = FakeNewsDetector()
    accuracy = detector.train()
    
    print(f"\n✅ Training completed with {accuracy*100:.2f}% accuracy!")
    print("\nYou can now run the Streamlit app with: streamlit run app.py")
