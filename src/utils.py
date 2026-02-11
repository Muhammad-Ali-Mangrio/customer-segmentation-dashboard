# src/utils.py
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score
import joblib

def get_numeric_columns(df):
    return df.select_dtypes(include=["int64", "float64"]).columns.tolist()


def build_preprocessor(df, numeric_cols=None, cat_cols=None, impute_strategy='median'):
    if numeric_cols is None:
        numeric_cols = get_numeric_columns(df)
    if cat_cols is None:
        cat_cols = [c for c in df.columns if c not in numeric_cols]
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy=impute_strategy)),
        ('scaler', StandardScaler())
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipe, numeric_cols),
        ('cat', cat_pipe, cat_cols)
    ], remainder='drop')
    return preprocessor

def rfm_features(df, date_col='last_purchase_date', monetary_col='monetary_value', customer_id_col='customer_id', reference_date=None):
    """
    Compute simple RFM if you have transactions aggregated per customer with last_purchase_date, frequency, monetary.
    If you only have aggregated columns, return those.
    This is a helper that expects 'last_purchase_date' as datetime or string.
    """
    df_copy = df.copy()
    if date_col in df_copy.columns:
        df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors='coerce')
        if reference_date is None:
            reference_date = df_copy[date_col].max() + pd.Timedelta(days=1)
        df_copy['recency'] = (reference_date - df_copy[date_col]).dt.days
    # ensure frequency and monetary exist if present
    if 'frequency' not in df_copy.columns:
        # fallback: if no frequency, fill 1
        df_copy['frequency'] = df_copy.get('frequency', 1)
    if monetary_col in df_copy.columns:
        df_copy['monetary'] = df_copy[monetary_col]
    else:
        df_copy['monetary'] = df_copy.get('monetary', 0)
    return df_copy

def cluster_customers(df, numeric_cols, n_clusters=4, random_state=42, search_k=False, k_min=2, k_max=8):
    """
    Preprocess numeric columns, optionally search best k by silhouette, then run KMeans.
    Returns: df_with_clusters, preprocessor, kmeans, Z_scaled
    """
    X = df[numeric_cols].copy()
    imputer = SimpleImputer(strategy='median')
    X_imp = imputer.fit_transform(X)
    scaler = StandardScaler()
    Z = scaler.fit_transform(X_imp)

    best_k = n_clusters
    if search_k:
        sil_scores = {}
        for k in range(k_min, k_max+1):
            if k < 2: continue
            km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            labels = km.fit_predict(Z)
            try:
                sil = silhouette_score(Z, labels)
            except:
                sil = np.nan
            sil_scores[k] = sil
        # choose best silhouette
        valid = {k: v for k, v in sil_scores.items() if not np.isnan(v)}
        if valid:
            best_k = max(valid, key=lambda kk: valid[kk])

    kmeans = KMeans(n_clusters=best_k, random_state=random_state, n_init=20)
    labels = kmeans.fit_predict(Z)
    df_out = df.copy().reset_index(drop=True)
    df_out['cluster'] = labels
    return df_out, {'imputer': imputer, 'scaler': scaler, 'kmeans': kmeans, 'Z': Z, 'best_k': best_k}

def compute_pca(Z, n_components=2, random_state=42):
    pca = PCA(n_components=n_components, random_state=random_state)
    Z2 = pca.fit_transform(Z)
    return Z2, pca

def cluster_profiles(df, numeric_cols):
    prof = df.groupby('cluster')[numeric_cols].mean().reset_index()
    return prof

def assign_promotion_zone_by_rules(df, method='cluster_to_zone', cluster_to_zone_map=None):
    """
    Map clusters -> promotion zones, or use RFM quantiles rules.
    method options:
     - 'cluster_to_zone': map clusters via provided dict (default map if none)
     - 'rfm_quantiles': use recency/frequency/monetary quantiles to assign zones
    Returns df with 'promotion_zone' column values in {'high','medium','low','loyal'} and 'in_zone' binary.
    """
    df2 = df.copy()
    if method == 'cluster_to_zone':
        if cluster_to_zone_map is None:
            # default heuristic: cluster 0 -> loyal, 1 -> high, 2 -> medium, 3 -> low (user should adjust)
            unique_clusters = sorted(df2['cluster'].unique())
            # produce a simple default mapping if clusters count equals 4
            cluster_to_zone_map = {}
            for i, c in enumerate(unique_clusters):
                if i == 0:
                    cluster_to_zone_map[c] = 'loyal'
                elif i == 1:
                    cluster_to_zone_map[c] = 'high'
                elif i == 2:
                    cluster_to_zone_map[c] = 'medium'
                else:
                    cluster_to_zone_map[c] = 'low'
        df2['promotion_zone'] = df2['cluster'].map(cluster_to_zone_map).fillna('low')
    elif method == 'rfm_quantiles':
        # require recency, frequency, monetary in df
        for col in ['recency','frequency','monetary']:
            if col not in df2.columns:
                raise ValueError(f"Column {col} required for rfm_quantiles method")
        # example: high = freq top 25% & monetary top 25% & recency bottom 25%
        q_r = df2['recency'].quantile(0.25)
        q_f = df2['frequency'].quantile(0.75)
        q_m = df2['monetary'].quantile(0.75)
        def rule(row):
            if (row['frequency'] >= q_f) and (row['monetary'] >= q_m) and (row['recency'] <= q_r):
                return 'high'
            if (row['frequency'] >= row['frequency'].median()) or (row['monetary'] >= row['monetary'].median()):
                return 'medium'
            if (row['frequency'] < row['frequency'].median()) and (row['monetary'] < row['monetary'].median()):
                return 'low'
            return 'medium'
        df2['promotion_zone'] = df2.apply(rule, axis=1)
    else:
        raise ValueError("Unknown method")
    # binary flag: in_zone (1 if high or medium)
    df2['in_zone'] = df2['promotion_zone'].apply(lambda x: 1 if x in ('high','medium') else 0)
    return df2

def save_model(obj, path):
    joblib.dump(obj, path)

def load_model(path):
    return joblib.load(path)
