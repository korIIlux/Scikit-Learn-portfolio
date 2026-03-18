from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def evaluate_clustering(X_scaled, labels):
    results = {}
    if len(set(labels)) > 1:
        results['silhouette'] = silhouette_score(X_scaled, labels)
        results['davies_bouldin'] = davies_bouldin_score(X_scaled, labels)
        results['calinski_harabasz'] = calinski_harabasz_score(X_scaled, labels)
    else:
        results['silhouette'] = None
        results['davies_bouldin'] = None
        results['calinski_harabasz'] = None
    return results