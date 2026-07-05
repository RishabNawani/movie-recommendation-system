"""
MovieRecom - CLI Recommendation Inference Script

Allows running content-based similarity matching from the command line 
to find movies that share the closest vector representation.

Usage:
    python training/infer.py "Inception" --model-dir models --top-n 10
"""

import argparse
import json
import os
from typing import Optional, List, Dict, Any

import joblib
import numpy as np
import pandas as pd


class MovieRecomEngine:
    """
    Inference Engine loaded from SVD and vector arrays to query recommendations.
    """
    def __init__(self, model_dir: str = "models") -> None:
        self.model_dir = model_dir
        
        # Load precomputed models and indexing mapping
        self.vectors = np.load(os.path.join(model_dir, "movie_vectors.npy"))
        self.metadata = pd.read_parquet(os.path.join(model_dir, "movie_metadata.parquet"))
        with open(os.path.join(model_dir, "title_to_idx.json")) as f:
            self.title_to_idx = json.load(f)
            
        self._vectorizer = None
        self._svd_model = None

    def find_index(self, title: str) -> Optional[int]:
        """
        Looks up a movie title and returns its index. 
        Falls back to substring matches if exact match is not found.
        """
        title_clean = title.strip().lower()
        idx = self.title_to_idx.get(title_clean)
        
        if idx is None:
            # Fallback to substring matching
            matches = [t for t in self.title_to_idx if title_clean in t]
            if not matches:
                return None
            idx = self.title_to_idx[matches[0]]
            
        return idx

    def query_similar_movies(self, title: str, top_n: int = 10) -> Optional[pd.DataFrame]:
        """
        Computes cosine similarities between the target movie vector and the database
        to return the top matches.
        """
        target_idx = self.find_index(title)
        if target_idx is None:
            return None
            
        target_vector = self.vectors[target_idx]
        
        # Cosine similarity since vector representations are L2-normalized: 
        # cosine_sim(A, B) = A . B / (||A|| * ||B||) = A . B
        similarity_scores = self.vectors @ target_vector
        
        # Rank scores descendingly
        ranked_indices = np.argsort(-similarity_scores)
        
        # Filter out target movie and crop to top_n
        filtered_ranked_indices = [i for i in ranked_indices if i != target_idx][:top_n]
        
        # Fetch metadata
        recommended_df = self.metadata.iloc[filtered_ranked_indices].copy()
        recommended_df["similarity"] = similarity_scores[filtered_ranked_indices]
        
        return recommended_df


def main() -> None:
    parser = argparse.ArgumentParser(description="MovieRecom CLI Recommendation Helper")
    parser.add_argument("title", type=str, help="Title of the movie to match")
    parser.add_argument("--model-dir", default="models", help="Directory where model artifacts reside")
    parser.add_argument("--top-n", type=int, default=10, help="Number of recommendation matches to retrieve")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model_dir):
        print(f"Error: Model directory '{args.model_dir}' not found. Please run training pipeline first.")
        return
        
    engine = MovieRecomEngine(args.model_dir)
    results = engine.query_similar_movies(args.title, args.top_n)
    
    if results is None:
        print(f"Could not find any match or similar titles for '{args.title}' in the indexing database.")
    else:
        target_movie_title = engine.metadata.iloc[engine.find_index(args.title)]["title"]
        print(f"\nRecommendations matching DNA of movie: '{target_movie_title}'")
        print("=" * 70)
        print(f"{'Similarity':12s} | {'Movie Title':40s} | {'Genres'}")
        print("-" * 70)
        for _, row in results.iterrows():
            similarity_pct = f"{row['similarity'] * 100:.1f}%"
            title = row['title']
            genres = row['genres'] if isinstance(row['genres'], str) else ""
            print(f"{similarity_pct:12s} | {title:40.40s} | {genres}")
        print("=" * 70)


if __name__ == "__main__":
    main()
