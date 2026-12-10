"""
config.py -- single source of truth for paths, seeds and the COST OF ERROR.

Everything random in the project uses SEED = 42 (train/test split, CV folds,
SMOTE, tree/forest, noise injection) so every number in the report is reproducible.
"""
from pathlib import Path

SEED = 42

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")
ARTIFACTS = ROOT / "artifacts"
FIG_DIR = ROOT / "reports" / "figures"
TAB_DIR = ROOT / "reports" / "tables"
LOG_FILE = ROOT / "reports" / "experiment_log_auto.txt"
for _d in (ARTIFACTS, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Problem definition
# ----------------------------------------------------------------------------
# DECISION   : which customers should the retention team contact this month?
# USER       : a telecom retention-campaign manager.
# POSITIVE   : Churn == "Yes" (class 1, ~26.5 % of customers -> imbalanced).
#
# COST OF ERROR (explicit, documented assumption -- change here, everything follows):
#   False Negative (FN) = a churner we did NOT flag. We lose the customer.
#       Approx. lost margin ~ 500 currency units  -> COST_FN = 500
#   False Positive (FP) = a loyal customer we flagged. We spend a retention
#       offer / call on someone who would have stayed -> COST_FP = 50
#   TP / TN carry no extra cost in this simplified model (the retention offer
#   for a TP is ignored; it is the same order as COST_FP and would only shift
#   the optimal threshold slightly).
#   => an FN is 10x worse than an FP, so the optimal threshold is expected to
#      be BELOW 0.5 (we accept more false alarms to catch more churners).
#   Bayes-optimal threshold for calibrated probabilities:
#       t* = COST_FP / (COST_FP + COST_FN) = 50 / 550 ~ 0.091
#   (in practice we search the threshold on validation data, because our
#    scores are NOT calibrated -- SMOTE shifts class priors).
COST_FN = 500.0
COST_FP = 50.0

TEST_SIZE = 0.20        # fixed stratified hold-out
CV_FOLDS = 5            # StratifiedKFold used everywhere inside training data

N_JOBS = -1             # parallel CV folds / grid search (-1 = all cores)

# Optional manual override of the automatic (lowest validation cost) model choice,
# e.g. FORCE_MODEL = "Logistic Regression" (names as in src/models.py). None = automatic.
FORCE_MODEL = None
