import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing import clean_text

# Load dataset
df = pd.read_csv("data/tourism.csv")
df.columns = df.columns.str.strip()

# Combine and clean text
df['combined_text'] = df[['Name', 'City', 'State', 'Type', 'Best Time to visit', 'Significance']].astype(str).agg(" ".join, axis=1)
df['clean_text'] = df['combined_text'].apply(clean_text)

# Create TF-IDF matrix from cleaned text
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['clean_text'])

def get_response(user_query):
    # Clean user input
    query_clean = clean_text(user_query)
    
    # Vectorize user query
    query_vec = vectorizer.transform([query_clean])
    
    # Calculate cosine similarity between query and all places
    similarity_scores = cosine_similarity(query_vec, tfidf_matrix)
    
    # Find index of best matching place
    best_match_idx = similarity_scores.argmax()
    
    # Get place details
    place = df.iloc[best_match_idx]
    
    # Format response
    response = f"📍 *{place['Name']}* is located in {place['City']}, {place['State']}.\n"
    response += f"Type: {place['Type']}\n"
    response += f"Best Time to Visit: {place['Best Time to visit']}\n"
    response += f"Rating: {place['Google review rating']}\n"
    response += f"About: {place['Significance']}"
    
    return response
