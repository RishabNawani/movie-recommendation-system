"""
MovieRecom - Machine Learning Pipeline for Content-Based Recommendations

This script extracts movie metadata (genres, keywords, taglines, overviews),
transforms the data into numerical vectors via TF-IDF vectorization, reduces 
dimensionality using Truncated SVD, and normalizes the vectors to enable rapid
similarity computation at runtime.

Usage:
    python training/train.py --input data/tmdb_5000_movies.csv --output models --n-components 200
"""

import argparse
import ast
import json
import os
from typing import List, Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def extract_names_from_json(json_str: Any) -> List[str]:
    """
    Extracts name fields from TMDB stringified list of JSON objects.
    Example:
        '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]' 
        -> ["Action", "Adventure"]
    """
    if not isinstance(json_str, str) or not json_str.strip():
        return []
    try:
        items = ast.literal_eval(json_str)
        return [item["name"] for item in items if isinstance(item, dict) and "name" in item]
    except (ValueError, SyntaxError):
        return []


def prepare_feature_text(row: pd.Series) -> str:
    """
    Combines movie metadata fields (genres, keywords, overview, tagline)
    into a unified 'metadata soup' used for TF-IDF vectorization.
    """
    # Extract list features and format them
    genres = " ".join(genre.replace(" ", "") for genre in row.get("genres_list", []))
    keywords = " ".join(kw.replace(" ", "") for kw in row.get("keywords_list", []))
    
    # Text summaries
    overview = row.get("overview", "")
    overview = overview if isinstance(overview, str) else ""
    tagline = row.get("tagline", "")
    tagline = tagline if isinstance(tagline, str) else ""
    
    # Give slightly more weight to explicit tags (genres and keywords) by repeating them
    return f"{genres} {genres} {keywords} {keywords} {overview} {tagline}".strip()


def run_pipeline() -> None:
    parser = argparse.ArgumentParser(description="MovieRecom Machine Learning Training Pipeline")
    parser.add_argument("--input", default="data/tmdb_5000_movies.csv", help="Path to raw movie metadata CSV")
    parser.add_argument("--output", default="models", help="Directory where model artifacts will be saved")
    parser.add_argument("--n-components", type=int, default=200, help="Number of dimensions for SVD reduction")
    parser.add_argument("--max-features", type=int, default=25000, help="Vocabulary size cap for TF-IDF Vectorizer")
    parser.add_argument("--min-votes", type=int, default=0, help="Filter out movies with fewer vote counts than this threshold")
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs(args.output, exist_ok=True)
    
    print("=" * 60)
    print("   MOVIERECOM : MODEL TRAINING PIPELINE STARTED")
    print("=" * 60)
    
    # 1. Load Dataset
    print(f"[1/6] Loading source dataset from '{args.input}'...")
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found at: {args.input}")
    
    df = pd.read_csv(args.input)
    df = df.dropna(subset=["title"]).reset_index(drop=True)
    
    if args.min_votes > 0:
        initial_count = len(df)
        df = df[df["vote_count"].fillna(0) >= args.min_votes].reset_index(drop=True)
        print(f"      Filtered dataset using min-votes >= {args.min_votes}: {initial_count} -> {len(df)} movies")
        
    # 2. Extract Metadata JSON List fields
    print("[2/6] Parsing metadata collections (genres & keywords)...")
    df["genres_list"] = df["genres"].apply(extract_names_from_json)
    df["keywords_list"] = df["keywords"].apply(extract_names_from_json)
    
    # 3. Build text soup features
    print("[3/6] Building unified metadata feature soups...")
    df["soup"] = df.apply(prepare_feature_text, axis=1)
    
    # 4. TF-IDF Vectorization
    print(f"[4/6] Vectorizing text features via TF-IDF (max_features={args.max_features})...")
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=args.max_features,
        ngram_range=(1, 1),
    )
    tfidf_matrix = vectorizer.fit_transform(df["soup"])
    print(f"      TF-IDF Sparse Matrix representation: {tfidf_matrix.shape}")
    
    # 5. Dimensionality Reduction (Truncated SVD)
    # Ensure components number does not exceed feature dimension bounds
    n_components = min(args.n_components, tfidf_matrix.shape[1] - 1, tfidf_matrix.shape[0] - 1)
    print(f"[5/6] Reducing dimensions with Truncated SVD (n_components={n_components})...")
    svd_model = TruncatedSVD(n_components=n_components, random_state=42)
    reduced_features = svd_model.fit_transform(tfidf_matrix)
    
    retained_variance = svd_model.explained_variance_ratio_.sum()
    print(f"      Retained explained variance ratio: {retained_variance:.2%}")
    
    # 6. Normalize vectors for Cosine Similarity (Vector Dot Product becomes Cosine Similarity)
    print("[6/6] Normalizing vector representations...")
    normalized_vectors = normalize(reduced_features).astype(np.float32)
    
    # 7. Persist Artifacts
    print(f"\nWriting model artifacts to target directory: '{args.output}/'...")
    joblib.dump(vectorizer, os.path.join(args.output, "tfidf_vectorizer.pkl"))
    joblib.dump(svd_model, os.path.join(args.output, "svd_model.pkl"))
    np.save(os.path.join(args.output, "movie_vectors.npy"), normalized_vectors)
    
    metadata_columns = [
        "id", "title", "overview", "tagline", "release_date",
        "vote_average", "vote_count", "popularity", "runtime",
        "original_language",
    ]
    metadata_df = df[metadata_columns].copy()
    metadata_df["genres"] = df["genres_list"].apply(lambda genres: ", ".join(genres))
    metadata_df.to_parquet(os.path.join(args.output, "movie_metadata.parquet"), index=False)
    
    title_index_mapping = {title.lower(): idx for idx, title in enumerate(df["title"])}
    with open(os.path.join(args.output, "title_to_idx.json"), "w") as f:
        json.dump(title_index_mapping, f)
        
    print("\nTraining completed successfully! Saved artifacts:")
    for file_name in os.listdir(args.output):
        file_path = os.path.join(args.output, file_name)
        if os.path.isfile(file_path):
            print(f"  - {file_name:28s} {os.path.getsize(file_path) / 1024:8.1f} KB")
            
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
