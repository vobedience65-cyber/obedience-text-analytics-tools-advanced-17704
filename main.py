import nltk

from nltk.tokenize import word_tokenize

from nltk.corpus import stopwords

import string

import spacy

from spacy import displacy

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

# Initialize spaCy model
nlp = spacy.load('en_core_web_sm')

# Sample text
sample_text = 'This is an example of text preprocessing.'

# Tokenize text using NLTK
tokens = word_tokenize(sample_text)

# Remove stopwords and punctuation
stop_words = set(stopwords.words('english') + list(string.punctuation))
filtered_tokens = [t for t in tokens if t not in stop_words]

# Perform stemming (optional)
tokens = nltk.stem.porter.stem(tokens)

# Initialize TF-IDF model
vectorizer = TfidfVectorizer()

# Fit vectorizer to data
vectorizer.fit(filtered_tokens)

# Transform data
tfidf_data = vectorizer.transform(filtered_tokens)

# Print TF-IDF matrix
print(tfidf_data.toarray())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(tfidf_data, target, test_size=0.2, random_state=42)

# Initialize logistic regression model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Evaluate model
accuracy = model.score(X_test, y_test)
print(f'Accuracy: {accuracy:.3f}')