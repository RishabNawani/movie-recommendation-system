"""
MovieRecom - Movie Recommendation Web Application

A Flask web server that handles:
- Home / Search page
- Similar movie suggestions page based on high-dimensional vector matches
- REST API endpoint for autocomplete suggestions
- Health status dashboard API

Designed to run seamlessly using precomputed model vectors and TF-IDF data.
"""

import json
import os
import logging
from typing import Optional, Dict, Any, List

import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, url_for

# Application Configurations
MODEL_DIR = os.environ.get("MODEL_DIR", "./models")
TOP_N = int(os.environ.get("TOP_N", 15))
SERVER_PORT = int(os.environ.get("PORT", 8000))

app = Flask(__name__)

# Set up logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MovieRecom")


class MovieRecomEngine:
    """
    Core engine handling metadata indexing and vector similarity calculations.
    """
    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        self.vectors: Optional[np.ndarray] = None
        self.metadata: Optional[pd.DataFrame] = None
        self.title_to_idx: Optional[Dict[str, int]] = None
        self.loaded = False

    def load_model(self) -> None:
        """Loads numpy vectors, parquet metadata, and mapping files into memory."""
        logger.info(f"Initializing MovieRecom engine from directory: {self.model_dir}")
        try:
            self.vectors = np.load(os.path.join(self.model_dir, "movie_vectors.npy"))
            self.metadata = pd.read_parquet(os.path.join(self.model_dir, "movie_metadata.parquet"))
            
            with open(os.path.join(self.model_dir, "title_to_idx.json"), "r") as f:
                self.title_to_idx = json.load(f)
                
            self.loaded = True
            logger.info(f"Loaded database index successfully. Total indexed films: {len(self.metadata)}")
        except Exception as error:
            logger.error(f"Failed to load engine assets: {str(error)}")
            self.loaded = False

    def get_total_count(self) -> int:
        return len(self.metadata) if self.loaded and self.metadata is not None else 0

    def query_recommendations(self, target_idx: int, top_n: int = TOP_N) -> pd.DataFrame:
        """
        Computes cosine similarities between the target index vector and the remaining database.
        Returns a DataFrame of metadata containing similarity percentages.
        """
        if not self.loaded or self.vectors is None or self.metadata is None:
            raise RuntimeError("MovieRecom Engine is not loaded.")
            
        target_vector = self.vectors[target_idx]
        
        # Calculate dot products (equivalent to cosine similarity as vectors are L2-normalized)
        similarity_scores = self.vectors @ target_vector
        
        # Rank similarity values in descending order
        ranked_indices = np.argsort(-similarity_scores)
        
        # Omit the target movie itself
        filtered_ranked_indices = [idx for idx in ranked_indices if idx != target_idx][:top_n]
        
        recommended_df = self.metadata.iloc[filtered_ranked_indices].copy()
        recommended_df["similarity"] = similarity_scores[filtered_ranked_indices]
        return recommended_df

    def find_movie_index(self, query: str) -> Optional[int]:
        """
        Looks up the movie database by title. Performs exact case-insensitive matches 
        first, and falls back to matching sub-phrases if needed.
        """
        if not self.loaded or self.title_to_idx is None:
            return None
            
        query_cleaned = query.strip().lower()
        if query_cleaned in self.title_to_idx:
            return self.title_to_idx[query_cleaned]
            
        # Fallback: Find matching substrings
        possible_matches = [title for title in self.title_to_idx if query_cleaned in title]
        if possible_matches:
            # Pick the shortest matching title (heuristically most specific)
            best_match = min(possible_matches, key=len)
            return self.title_to_idx[best_match]
            
        return None

    def search_titles(self, query: str, limit: int = 10) -> List[str]:
        """
        Finds matching film titles starting with or containing query.
        Results are sorted: matches starting with query first, then by popularity.
        """
        if not self.loaded or self.title_to_idx is None or self.metadata is None:
            return []
            
        q = query.strip().lower()
        if not q:
            return []
            
        matches = [title for title in self.title_to_idx if q in title]
        
        def ranking_key(title: str) -> tuple:
            idx = self.title_to_idx[title]
            starts_with = 0 if title.startswith(q) else 1
            popularity = -float(self.metadata.iloc[idx]["popularity"] or 0)
            return (starts_with, popularity)
            
        matches.sort(key=ranking_key)
        
        # Return official formatted titles (with proper casing) from metadata
        titles = [self.metadata.iloc[self.title_to_idx[title]]["title"] for title in matches[:limit]]
        return titles


# Instantiate and bootstrap the engine
engine = MovieRecomEngine(MODEL_DIR)
engine.load_model()


# ---------------------------------------------------------------------------
# HTTP Routing Declarations
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    """Handles home rendering and search form submissions."""
    if request.method == "POST":
        search_query = request.form.get("movie", "").strip()
        idx = engine.find_movie_index(search_query)
        if idx is None:
            return render_template("error.html", query=search_query), 404
        return redirect(url_for("movie_detail", idx=idx))
        
    return render_template("index.html", total_movies=engine.get_total_count())


@app.route("/movie/<int:idx>")
def movie_detail(idx: int):
    """Retrieves metadata and recommendation matches for a specific movie index."""
    if not engine.loaded or engine.metadata is None:
        return render_template("error.html", query="Database Offline"), 500
        
    total_records = len(engine.metadata)
    if idx < 0 or idx >= total_records:
        return render_template("error.html", query="Invalid movie ID"), 404
        
    movie = engine.metadata.iloc[idx]
    recommendations_df = engine.query_recommendations(idx, TOP_N)
    
    return render_template(
        "results.html",
        movie=movie,
        recommendations=recommendations_df.to_dict(orient="records")
    )


@app.route("/api/search/")
def api_search():
    """Autocomplete REST endpoint returning matching titles in JSON format."""
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"movies": [], "count": 0})
        
    matched_titles = engine.search_titles(query, limit=10)
    return jsonify({
        "movies": matched_titles,
        "count": len(matched_titles)
    })


@app.route("/api/health/")
def api_health():
    """Health check endpoint validating model initialization and database state."""
    return jsonify({
        "status": "healthy" if engine.loaded else "offline",
        "movies_loaded": engine.get_total_count(),
        "model_dir": engine.model_dir,
        "model_loaded": engine.loaded
    })


if __name__ == "__main__":
    logger.info(f"Starting MovieRecom web server on port {SERVER_PORT}...")
    app.run(debug=True, host="0.0.0.0", port=SERVER_PORT)
