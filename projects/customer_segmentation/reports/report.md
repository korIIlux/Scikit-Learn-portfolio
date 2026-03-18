_Technical Report - Customer Segmentation_

---

**Dataset Summary**

Initial dataset: 1,067,371 transactions  
Features: 8 key transactional features + Invoice metadata  
After cleaning, removing outliers, and aggregating to customer level: 5,837 customers × 9 features (including log-transformed RFM metrics)  

Observations:

1. Missing Customer IDs were removed  
2. Country information was excluded due to imbalance  
3. Log-transformations applied to Monetary, Frequency, TotalItems, UniqueProducts, AvgBasketValue, AvgItemsPerOrder  
4. Recency and ActiveMonths retained original scale  

---
**EDA and Preprocessing**

Key steps:

1. Removed outliers and noise to focus on meaningful patterns  
2. Computed RFM metrics per customer  
3. Aggregated transaction-level data to customer-level features  
4. Log-transformed skewed features to stabilize variance  

---
**Baseline Clustering Models**

Three models were tested:

1. KMeans (n_clusters=4)  
2. Agglomerative Clustering (n_clusters=3–7, linkage=average / complete / ward)  
3. DBSCAN (eps=0.8, min_samples=10)  

**Evaluation Metrics**:

Silhouette Score  
Davies-Bouldin Score  
Calinski-Harabasz Score  

**Results**:

Agglomerative Clustering (average linkage, n_clusters=3) had the best balance between Silhouette and Davies-Bouldin metrics.  
Complete linkage produced less interpretable clusters despite high Calinski-Harabasz values. 

---

**Hyperparameter Tuning**

- Explored "n_clusters" from 3 to 7  
- Explored linkage options: average, complete, ward  
- Selected parameters: **average linkage, n_clusters=3**  

---

**Business Implications**

1. **Cluster 1** should be prioritized for loyalty programs and premium offerings  
2. **Cluster 2** requires reactivation campaigns or retention offers  
3. **Cluster 0** presents growth potential through upselling and cross-selling  
4. Understanding RFM-driven clusters enables targeted marketing and better resource allocation  

---
**Conclusion**

Agglomerative Clustering (average linkage, 3 clusters) was selected as the final model due to:

1. Highest interpretability of customer segments  
2. Strong clustering metrics (Silhouette & Davies-Bouldin)  
3. Clear actionable insights for marketing and retention strategies  

The final production pipeline allows scalable inference and supports ongoing business decision-making.