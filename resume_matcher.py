import kagglehub
import pandas as pd
import os
import nltk
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download dataset
path = kagglehub.dataset_download("snehaanbhawal/resume-dataset")
csv_path = os.path.join(path, "Resume", "Resume.csv")
df = pd.read_csv(csv_path)

# Use first 50 resumes for demo
df = df.head(50)
resumes = df["Resume_str"].tolist()

# Job Description
job_description = """
Looking for a Python developer with experience in Django,
REST APIs, SQL, and machine learning.
"""

# NLP Setup
nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess(text):
    tokens = word_tokenize(str(text))
    tokens = [word.lower() for word in tokens]
    tokens = [word for word in tokens if word not in string.punctuation]
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]
    return tokens

processed_jd = preprocess(job_description)

# Jaccard Similarity
def jaccard_similarity(doc1, doc2):
    set1 = set(doc1)
    set2 = set(doc2)
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    if len(union) == 0:
        return 0
    return len(intersection) / len(union)

# Calculate Similarity
scores = []

for i, resume in enumerate(resumes):
    processed_resume = preprocess(resume)
    similarity = jaccard_similarity(processed_jd, processed_resume) * 100
    scores.append((i, similarity))

# Sort by highest similarity
scores.sort(key=lambda x: x[1], reverse=True)

print("\nTop 5 Matching Resumes:\n")

for index, score in scores[:5]:
    print(f"Resume ID: {df.iloc[index]['ID']} | "
          f"Category: {df.iloc[index]['Category']} | "
          f"Match Score: {score:.2f}%")