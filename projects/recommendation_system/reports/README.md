_Spotify Track Recommendation System_

---
**Project Overview**

This project builds a content-based music recommendation system using audio feature embeddings extracted from the Spotify Tracks dataset.

The goal is to recommend acoustically similar tracks based on numerical audio descriptors and genre-aware nearest-neighbor retrieval.

The project focuses on building a production-style machine learning pipeline with modular preprocessing, baseline retrieval modeling, tuning, evaluation, feature importance analysis and inference orchestration.

The dataset contains more than 113,000 Spotify tracks with metadata, genre labels and audio signal descriptors.


---

**Problem Statement**

Music recommendation is a similarity retrieval task where tracks must be matched based on latent acoustic properties rather than explicit target labels.

Unlike classical supervised learning, recommendation quality depends on feature-space geometry and neighborhood consistency.

The dataset contains track-level descriptors such as:
1. popularity
2. duration
3. danceability
4. energy
5. loudness
6. speechiness
7. acousticness
8. instrumentalness
9. liveness
10. valence
11. tempo
12. musical key
13. time signature
14. explicit content flag
15. genre label

Metadata columns preserved for inference:
1. track name
2. artist
3. album name
4. track id 

The recommendation engine uses these metadata fields to produce human-readable recommendations.

---

**Tech Stack**

1. Python
2. Pandas
3. NumPy
4. Scikit-learn
5. YAML configuration

---

**ML Workflow**
1. EDA (Exploratory Data Analysis)
2. Feature Separation (metadata / features / genre)
3. Preprocessing Pipeline
4. Baseline Recommendation Model
5. Evaluation Metrics
6. Hyperparameter Tuning
7. Feature Importance Analysis
8. Inference Layer

---

**Key Business Insight**

The strongest recommendation signals come from listener-facing musical characteristics:
1. popularity strongly influences neighborhood grouping
2. danceability and valence dominate perceived similarity
3. tempo contributes strongly to local audio structure
4. acousticness separates organic vs synthetic tracks

This suggests that perceptual listening features drive recommendation quality more than raw harmonic metadata. 

---

**How to Run**

1. cd projects/recommendation_system
2. python -m train - full orchestration pipeline
3. python -m inference.py - generate recommendations

---

**Inference Example**

The recommendation dataset is limited to tracks present in the working Spotify sample, so exact title matching is required.

To make inference reproducible, use one of the following example tracks:

1. Blinding Lights
2. Shape of You
3. Believer
4. Levitating
5. bad guy