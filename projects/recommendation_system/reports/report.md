_Technical Report - Spotify Recommendation System_

---
**Dataset Summary**

The working dataset contains 113,999 Spotify tracks with audio descriptors, metadata fields and genre annotations. 

Structure:
1. 15 numerical audio features
2. 1 categorical genre column
3. 4 metadata columns

Metadata was intentionally preserved because recommendation systems requires user-readable outputs.

---

**EDA Findings**

Main observations:

1. audio features show heterogeneous distributions
2. popularity is highly skewed
3. tempo and loudness exhibit wide variance
4. several features are bounded within normalized ranges
5. genre distribution is imbalanced across classes

Because recommendation depends on feature geometry, numerical scaling was required before retrieval modeling.

---

**Preprocessing Decisions**

Several preprocessing strategies were applied:
1. numerical features standardized using StandardScaler
2. genre encoded using one-hot encoding
3. metadata excluded from feature-space training
4. preprocessing artifacts saved separately for inference reuse

A unified ColumnTransformer was used to prevent feature leakage and maintain reproducibility.

---

**Baseline Modeling**

A nearest-neighbor baseline was selected using cosine similarity.

Model choice:

1. KNeighbors Recommender

Reasoning:

1. nearest-neighbor retrieval provides interpretable local similarity
2. cosine distance is suitable for normalized audio descriptors
3. model scales well as first retrieval baseline

Full pairwise similarity matrix was intentionally avoided because of quadratic memory growth.

---

**Evaluation Metrics**

Recommendation quality was evaluated using surrogate retrieval metrics.

Primary metrics:

1. Genre Consistency Score
2. Diversity Score

Genre consistency estimates how often retrieved neighbors preserve genre locality.

Diversity measures average neighbor spread.

Evaluation was performed on sampled subsets for computational efficiency.

---
**Hyperparameter Tuning**

The following parameters were explored:

1. n_neighbors
2. metric
3. algorithm

Best configuration selected via recommendation metric comparison.

This allows model selection without supervised labels.

---

**Feature Importance**

Permutation importance was applied by feature perturbation and metric degradation.

Top influential features:

1. popularity
2. danceability
3. valence
4. tempo
5. acousticness

Interpretation:

1. listener preference signal strongly affects neighborhood structure
2. rhythmic properties dominate retrieval clusters
3. emotional signal (valence) strongly shapes recommendation neighborhoods
4. harmonic metadata contributes less than perceptual features

Low-impact features:

1. key
2. time signature
3. mode

This indicates that local recommendation neighborhoods rely more on perceived sound texture than symbolic music theory descriptors.

---

**Inference Layer**

inference retrieves nearest tracks for arbitrary input songs.

Pipeline:
1. locate track
2. transform feature vector
3. query nearest neighbors
4. return metadata-rich recommendations

Returned fields:
1. track name
2. artist
3. album
4. genre
5. similarity score

---

**Final Conclusion**

The final system demonstrates a complete modular recommendation workflow:
1. scalable preprocessing
2. interpretable retrieval baseline
3. surrogate metric evaluation
4. hyperparameter tuning
5. explainability through permutation importance
6. reproducible inference pipeline

This architecture is production-ready for future extension into approximate nearest-neighbor retrieval or hybrid recommendation systems.