---
title: MovieRecom
emoji: 🎬
colorFrom: green
colorTo: blue
sdk: docker
app_file: app.py
pinned: false
tags:
  - machine-learning
  - recommendation-system
  - python
  - flask
---

# 🎬 MovieRecom — Movie Recommendation System

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/PYTHON-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://flask.palletsprojects.com/"><img src="https://img.shields.io/badge/FLASK-APP-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/LICENSE-MIT-yellow?style=for-the-badge" alt="License"></a>
  <a href="https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata"><img src="https://img.shields.io/badge/DATASET-TMDB_5K-green?style=for-the-badge" alt="Dataset"></a>
</p>

<p align="center">
  <strong>AI-Powered Content-Based Movie Recommendation System</strong>
</p>

---

## 📝 Overview

**MovieRecom** is an intelligent, content-based movie recommendation system designed to trace the thematic and narrative DNA of films. Instead of relying on collaborative filtering (user history) or simple exact category matching, MovieRecom combines film genres, keywords, taglines, and plot descriptions, converting them into vector representations. By comparing these vectors in a reduced latent semantic space, the system retrieves recommendations that share high-fidelity concepts in under 50ms.

The system features a fully automated Python machine learning pipeline alongside a premium, glassmorphic dark-theme web interface built on Flask, providing a clean, responsive, and completely self-contained recommendation engine.

---

## ✨ Features

- **Semantic DNA Matching**: Combines genres, taglines, plot summaries, and search keywords into a metadata soup, vectorizing terms to match conceptual themes rather than literal titles.
- **Sub-50ms Recommendation Lookup**: Uses Truncated SVD (Dimensionality Reduction) to transform sparse high-dimensional data into dense, L2-normalized concept coordinates for rapid cosine similarity evaluations.
- **Responsive Autocomplete**: Debounced, prefix-sorted search suggestions driven by a Flask REST API and ranked by film popularity.
- **Local & Offline Execution**: Zero dependencies on external cloud APIs or paid keys (e.g. OpenAI or TMDB APIs). Runs completely on your own machine.
- **Dual Interface Modes**:
  - A beautiful, modern Glassmorphic web dashboard.
  - A terminal-based CLI tool for quick matching and testing.

---

## 🛠️ Tech Stack

- **Backend Web Server**: Python, Flask (3.0.3)
- **Data Engineering & Analysis**: Pandas, NumPy, PyArrow (for Parquet metadata storage)
- **Machine Learning Pipeline**: Scikit-Learn
  - `TfidfVectorizer` (for text feature term frequency extraction)
  - `TruncatedSVD` (for concept dimensionality reduction / Latent Semantic Analysis)
  - `normalize` (L2 normalization for fast matrix dot-product similarity lookup)
- **Persistence**: Joblib (for model saving)
- **Frontend Presentation**: HTML5, Vanilla CSS3 (Glassmorphism Dark theme design system), Vanilla JavaScript (ES6+ debounced autocomplete suggestions)

---

## 📊 Dataset Details

The system is trained on the popular **TMDB 5000 Movie Dataset**, which captures rich metadata for 4,800+ films:
- **Genres**: Action, Adventure, Science Fiction, Drama, Romance, etc. (Parsed from JSON strings).
- **Keywords**: Specific search tags and narrative tropes (e.g. *time travel*, *superhero*, *dystopia*).
- **Tagline**: Promotional short phrases representing the film's hook.
- **Overview**: Full textual plot synopses of the movie's storyline.
- **Metrics**: Popularity ranking, runtime, release date, average ratings (`vote_average`), and rating counts (`vote_count`).

During training, we build a **Metadata Feature Soup** by merging the genres, keywords, tagline, and plot overview for each film. Genres and keywords are repeated to give them higher conceptual weights.

---

## 🚀 Getting Started

Follow these instructions to set up, build, and run the MovieRecom project locally on your machine.

### ⚙️ Prerequisites

Before installing the project, make sure you have the following installed on your local environment:
- **Python 3.9+** (Verify with `python --version`)
- **pip** (Python package installer)
- **Virtual environment tool** (e.g. `venv` or `virtualenv`)

### 📥 Installation

#### 1. Setup Local Directory
Extract the repository folder, and navigate to the project directory in your terminal:
```bash
cd movie-recommendation-system
```

#### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install Package Dependencies
Install the required packages listed in the requirements file:
```bash
pip install -r requirements.txt
```

#### 4. Run the Machine Learning Pipeline
Pre-process the raw TMDB CSV and train the SVD vector indices:
```bash
python training/train.py --input data/tmdb_5000_movies.csv --output models
```

#### 5. Launch the Web Application
Start the local Flask development server:
```bash
python app.py
```
Open **[http://localhost:8000](http://localhost:8000)** in your web browser.

---

## 🧠 How It Works

MovieRecom processes movie metadata using text vectorization and dimensionality reduction techniques:

```
[TMDB Movie Dataset]
        │
        ▼
[Metadata Feature Soup] (Genres + Keywords + Tagline + Overview)
        │
        ▼
[TF-IDF Vectorizer] (Extracts sparse vocabulary weights)
        │
        ▼
[Truncated SVD (200 Dim)] (Reduces dimensions and extracts latent concepts)
        │
        ▼
[L2 Normalization] (Normalizes vector length for fast cosine evaluation)
        │
        ▼
[Runtime Dot Product] ──► Cosine Similarity matches in <50ms
```

1. **Feature Soup Builder**: Genres and plot keywords are repeated to give them higher conceptual weights relative to free text overviews.
2. **TF-IDF Vectorization**: Analyzes individual word relevance across the database, excluding common English stop words.
3. **SVD Dimensionality Reduction**: Reduces the sparse vocabulary matrix to 200 latent features. This improves matching on semantic concepts rather than literal keyword matches, and saves computing time and storage compared to a full $O(N^2)$ similarity matrix.
4. **Normalized Dot Product**: The vectors are L2-normalized, making the standard matrix dot product ($A \cdot B$) mathematically equivalent to their Cosine Similarity.

---

## 📂 Repository Structure

```
MovieRecom/
├── app.py                     # Flask web app (routes + API endpoints)
├── requirements.txt           # Package dependencies
├── LICENSE                    # MIT License
├── README.md                  # Project documentation
├── data/
│   └── tmdb_5000_movies.csv   # Raw movie metadata CSV
├── training/
│   ├── train.py               # ML training pipeline script
│   └── infer.py               # CLI similarity matching utility
├── models/                    # Generated trained assets
│   ├── tfidf_vectorizer.pkl
│   ├── svd_model.pkl
│   ├── movie_vectors.npy
│   ├── movie_metadata.parquet
│   └── title_to_idx.json
├── templates/                 # Jinja2 HTML templates
│   ├── base.html
│   ├── index.html
│   ├── results.html
│   └── error.html
└── static/                    # Frontend styling and logic
    ├── style.css              # Cyberpunk Glassmorphic stylesheet
    └── script.js              # Autocomplete script
```

---

## 💻 CLI Matcher Usage

You can test recommendations directly from the terminal without launching the web server:
```bash
python training/infer.py "Inception" --model-dir models --top-n 10
```

---

## 🔌 API Endpoints Reference

| Endpoint | Method | Response | Description |
|---|---|---|---|
| `/` | GET | HTML | Render homepage search field |
| `/` | POST | Redirect | Process movie form submission and redirect to results page |
| `/movie/<idx>` | GET | HTML | Render similarity recommendations for specified movie ID |
| `/api/search/?q=` | GET | JSON | Autocomplete results: `{"movies": [...], "count": N}` |
| `/api/health/` | GET | JSON | Health status: `{"status", "movies_loaded", "model_dir"}` |

---

## ⚙️ Custom Datasets & Settings

To retrain the model on your own movie dataset, place a `.csv` file containing `title`, `genres`, `keywords`, `overview`, `tagline`, `vote_average`, `vote_count` inside the data directory, then run:

```bash
python training/train.py --input data/your_dataset.csv --output models_v2 --n-components 300
```
Then start the application pointing to the newly generated model folder:
```bash
$env:MODEL_DIR="./models_v2"  # Windows PowerShell
python app.py
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🤝 Acknowledgements

- **TMDB 5000 Movie Dataset**: Special thanks to the creators and curators of the Kaggle dataset.
- **Open Source Machine Learning Ecosystem**: Heartfelt gratitude to the creators and maintainers of the Python machine learning stack (specifically `scikit-learn`, `pandas`, `numpy`, and `joblib`) that powers the core engine.
- **Web & Core Utilities**: Thanks to the developers of `Flask` and the broader open-source community for making accessible frameworks and utility libraries.
- **Latent Semantic Analysis**: Inspired by standard LSA/LSI methodologies used in text indexing and semantic search algorithms.
 
  
 