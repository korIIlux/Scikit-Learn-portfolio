_Customer Segmentation_

---

**Project Overview**

This project segments retail customers based on behavioral features using unsupervised learning models built with scikit-learn.

The aim is to identify distinct customer groups, understand their purchasing behavior, and support business strategies like targeted marketing and retention.

---
**Problem Statement**

Understanding customer segments is critical for retail businesses to optimize marketing, improve customer retention and increase revenue.

The dataset contains transactional and behavioral features such as:

1. Recency (days since last purchase)
2. Cancellation Ratio
3. Active Months
4. Monetary (log-transformed)
5. Frequency (log-transformed)
6. Total Items Purchased (log-transformed)
7. Unique Products Purchased (log-transformed)
8. Average Basket Value (log-transformed)
9. Average Items per Order (log-transformed)

No explicit target variable is available; segmentation is performed via clustering.

---
**Tech Stack**

1. Python  
2. Pandas & NumPy  
3. Matplotlib
4. Scikit-Learn  

---
**ML Workflow**

1. EDA (Exploratory Data Analysis)  
2. Data Cleaning and Preprocessing (RFM, log-transformations, outlier removal)  
3. Baseline Clustering Models Comparison (KMeans, Agglomerative, DBSCAN)  
4. Hyperparameter Tuning  
5. Cluster Profiling and Visualization (PCA / t-SNE)  
6. Final Pipeline Export  

---
**Models Tested**

1. KMeans  
2. Agglomerative Clustering  
3. DBSCAN  

Final selected model: Agglomerative Clustering (average linkage, n_clusters=3)

---
**Final Insights**

Cluster characteristics:

1. **Cluster 0 ("Light Buyers")** - small, occasional purchases, moderate cancellation.  
2. **Cluster 1 ("Loyal High-Spenders")** – frequent, high-value customers with minimal cancellations.  
3. **Cluster 2 ("At-Risk / Churned")** – rare, inconsistent buyers, high cancellation ratio.

---

**How to Run**

1. python -m projects.customer_segmentation.train – train pipeline and save model  
2. python -m projects.customer_segmentation.evaluate – evaluate clustering, calculate metrics, and generate cluster profiling

---

**Key Business Insight**

1. Marketing campaigns can target **Cluster 1** for loyalty programs.  
2. **Cluster 2** may require reactivation strategies or churn prevention offers.  
3. **Cluster 0** represents potential growth customers for upselling initiatives.