"""
data_preprocessing.py
=====================
Dataset : IBM "Telco Customer Churn" (7,043 customers, 19 usable features).
Target  : Churn (Yes=1 / No=0), ~26.5 % positive  -> class imbalance.
Missing : TotalCharges has 11 blank strings (new customers with tenure == 0)
          -> real missing values; we also inject more in the robustness test.

LEAKAGE POLICY (the most important part for the defense)
--------------------------------------------------------
1. The stratified hold-out test set is created FIRST and saved to disk.
2. EVERY data-dependent step (imputation statistics, outlier fences, scaling
   mean/std, one-hot categories, feature selection, PCA, SMOTE) lives inside a
   scikit-learn / imbalanced-learn *Pipeline*. When cross-validation calls
   `pipeline.fit(X_train_fold)`, those statistics are learned from the training
   fold ONLY and merely *applied* to the validation fold.
3. SMOTE is a *sampler*: imblearn's Pipeline applies it during fit() only and
   never during predict()/transform(), so validation/test rows are never
   resampled.
4. customerID is dropped (a unique identifier, no generalisable signal).
"""
import urllib.request

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

TARGET = "Churn"
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
# SeniorCitizen is stored as 0/1 but it is a category, not a quantity.
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES   # 19 raw features


# 1. Loading + cleaning
def load_raw_data() -> pd.DataFrame:
    """Read the CSV (download it if missing) and apply deterministic cleaning."""
    if not config.DATA_RAW.exists():
        config.DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset from {config.DATA_URL}")
        urllib.request.urlretrieve(config.DATA_URL, config.DATA_RAW)

    df = pd.read_csv(config.DATA_RAW)
    df = df.drop(columns=["customerID"])
    # TotalCharges contains blank strings " " -> coerce to NaN (true missing values)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def get_train_test_split():
    """
    Fixed STRATIFIED hold-out split (80/20, seed 42).
    stratify=y keeps the 26.5 % churn rate in both parts.
    The test set must not be used for any decision until the final evaluation.
    """
    df = load_raw_data()
    X, y = df[ALL_FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE,
                            stratify=y, random_state=config.SEED)


# 2. Data audit: missing values, outliers, imbalance, leakage (report material)
def data_audit(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Investigations required by the brief. Uses TRAINING data only."""
    out = {}
    out["n_rows_features"] = X_train.shape
    out["missing_per_column"] = X_train.isna().sum()[lambda s: s > 0]
    out["class_balance"] = y_train.value_counts(
        normalize=True).rename("proportion")
    out["duplicated_rows"] = int(X_train.duplicated().sum())

    # Outliers: Tukey fences  [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
    rows = []
    for c in NUMERIC_FEATURES:
        q1, q3 = X_train[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((X_train[c] < lo) | (X_train[c] > hi)).sum())
        rows.append({"feature": c, "lower_fence": lo, "upper_fence": hi,
                     "n_outliers": n_out, "skew": X_train[c].skew()})
    out["outliers"] = pd.DataFrame(rows).set_index("feature")

    out["leakage"] = leakage_audit(X_train, y_train)
    return out


def leakage_audit(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """
    Leakage heuristic: a feature that *alone* predicts the label almost
    perfectly (AUC ~ 1.0 or ~ 0.0) is suspicious (it may be computed from the
    label or only known after the outcome).
    * numeric features : single-feature ROC-AUC
    * categorical      : AUC of the per-category churn rate (target encoding;
                         optimistic because it is evaluated in-sample -> only
                         a screening tool, thresholds: > 0.90 would be a red flag)
    Result for Telco: max single-feature AUC ~ 0.74 (Contract) -> no direct leakage.
    Note: TotalCharges ~ tenure * MonthlyCharges (collinearity, not leakage).
    """
    from sklearn.metrics import roc_auc_score
    rows = []
    for c in X.columns:
        if c in NUMERIC_FEATURES:
            v = X[c].fillna(X[c].median())
        else:
            rate = y.groupby(X[c]).mean()
            v = X[c].map(rate)
        rows.append({"feature": c, "single_feature_auc": roc_auc_score(y, v)})
    res = pd.DataFrame(rows).set_index("feature")
    res["abs_signal"] = (res["single_feature_auc"] - 0.5).abs()
    return res.sort_values("abs_signal", ascending=False)


# 3. Custom transformer: outlier handling by winsorising (clipping)
class IQRClipper(BaseEstimator, TransformerMixin):
    """
    Winsorise each numeric column to the Tukey fences learned in fit():
        lower = Q1 - k*IQR ,  upper = Q3 + k*IQR ,  IQR = Q3 - Q1
    Values beyond a fence are CLIPPED to the fence (not deleted -> no row loss).
    Because fit() is only called on training folds, the fences never see
    validation/test data (leakage-free). NaN pass through (imputed earlier).
    """

    def __init__(self, k: float = 1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.k * iqr
        self.upper_ = q3 + self.k * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def mi_score(X, y):
    """
    Mutual-information score (module-level so pipelines stay picklable).
    After the ColumnTransformer the first len(NUMERIC_FEATURES) columns are
    continuous and every following column is a 0/1 dummy, so we tell
    mutual_info_classif which columns are discrete (faster + more accurate).
    """
    discrete = np.arange(X.shape[1]) >= len(NUMERIC_FEATURES)
    return mutual_info_classif(X, y, discrete_features=discrete, random_state=config.SEED)


# 4. Preprocessing / full pipeline factories

def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    """
    numeric     : median impute -> IQR winsorise -> (optional) StandardScaler
    categorical : most-frequent impute -> one-hot (unknown categories ignored)

    StandardScaler:  z = (x - mean_train) / std_train
    -> every numeric feature gets mean 0 / variance 1, so distance-based models
       (KNN, SVM-RBF) are not dominated by TotalCharges (range 0..8684) over
       0/1 dummies. scale=False is used in the raw-vs-scaled experiment.
    """
    num_steps = [("impute", SimpleImputer(strategy="median")),
                 ("clip", IQRClipper(k=1.5))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    numeric = SkPipeline(num_steps)
    categorical = SkPipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES),
         ("cat", categorical, CATEGORICAL_FEATURES)],
        verbose_feature_names_out=False)


def build_pipeline(clf, scale: bool = True, reducer: str | None = None,
                   n_components: int | float | None = None, balance: bool = True):
    """
    Full leakage-safe pipeline:
        preprocess -> [feature selection | PCA] -> [SMOTE] -> classifier

    reducer = None   : use all (~43 one-hot) features
              "kbest": SelectKBest(mutual_info_classif, k=n_components)
                       MI(X;Y) = sum p(x,y) log[p(x,y)/(p(x)p(y))] ; keeps the k
                       features with highest estimated mutual information with y
              "pca"  : PCA(n_components) -> orthogonal directions of max variance
    balance = True   : SMOTE creates synthetic minority samples by interpolating
                       between a minority point and one of its k nearest minority
                       neighbours:  x_new = x + u*(x_nn - x), u ~ U(0,1).
                       Applied ONLY while fitting (inside each training fold).
    """
    steps = [("prep", build_preprocessor(scale))]
    if reducer == "kbest":
        steps.append(("select", SelectKBest(mi_score, k=n_components)))
    elif reducer == "pca":
        steps.append(
            ("pca", PCA(n_components=n_components, random_state=config.SEED)))
    if balance:
        steps.append(("smote", SMOTE(random_state=config.SEED)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def get_feature_names(fitted_pipeline) -> list:
    """Names of the transformed columns after the preprocessing step."""
    return list(fitted_pipeline.named_steps["prep"].get_feature_names_out())


if __name__ == "__main__":
    Xtr, Xte, ytr, yte = get_train_test_split()
    print("Train", Xtr.shape, "Test", Xte.shape)
    for k, v in data_audit(Xtr, ytr).items():
        print(f"\n--- {k} ---\n{v}")
