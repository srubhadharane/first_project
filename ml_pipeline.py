# %% [markdown]
# # Airline Passenger Satisfaction — End-to-End ML Pipeline
#
# Organized into numbered Jupyter-style cells (`# %%`) covering Steps 1–11.

# %%
# ==============================================================================
# Step 1: Import Libraries & Set Reproducibility Seed
# ==============================================================================
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so charts save cleanly to PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import xgboost
from xgboost import XGBClassifier

# Suppress noisy convergence/future warnings during exploration & training
warnings.filterwarnings("ignore")

# Fix random seed so every split, model, and evaluation is 100% reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Define project directories relative to the repository root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EDA_DIR = PROJECT_ROOT / "eda_charts"
MODELS_DIR = PROJECT_ROOT / "models"

print("Step 1 complete: All required libraries imported successfully!")
print(f"  RANDOM_STATE : {RANDOM_STATE}")
print(f"  pandas       : {pd.__version__}")
print(f"  numpy        : {np.__version__}")
print(f"  matplotlib   : {matplotlib.__version__}")
print(f"  seaborn      : {sns.__version__}")
print(f"  scikit-learn : {sklearn.__version__}")
print(f"  xgboost      : {xgboost.__version__}")
print(f"  joblib       : {joblib.__version__}")

# Detect CSV dataset in data/ or project root
def find_dataset_csv() -> Path:
    """Locate the dataset CSV in data/ first, then fall back to the project root."""
    expected = DATA_DIR / "airline_passenger_satisfaction.csv"
    if expected.exists():
        return expected
    data_csvs = sorted(DATA_DIR.glob("*.csv")) if DATA_DIR.exists() else []
    if data_csvs:
        return data_csvs[0]
    root_csvs = sorted(PROJECT_ROOT.glob("*.csv"))
    if root_csvs:
        return root_csvs[0]
    raise FileNotFoundError("No CSV dataset found in data/ or project root.")


# %%
# ==============================================================================
# Step 2: Load Dataset
# ==============================================================================
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

csv_path = find_dataset_csv()
df = pd.read_csv(csv_path)

print(f"\nStep 2 complete: Loaded dataset from {csv_path}")
print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("\nColumn dtypes:")
print(df.dtypes)
print("\nFirst 5 rows (df.head()):")
print(df.head())


# %%
# ==============================================================================
# Step 3: Initial Data Exploration
# ==============================================================================
print("\n" + "=" * 70)
print("Step 3: Initial Data Exploration")
print("=" * 70)

print("\n--- df.info() ---")
df.info()

print("\n--- df.describe() ---")
print(df.describe().T)

print("\n--- Missing Values per Column ---")
missing = df.isnull().sum()
print(missing[missing > 0])

print("\n--- Duplicate Rows ---")
print(f"Exact duplicate rows: {df.duplicated().sum()}")
print(f"Duplicate rows (excluding ID): {df.drop(columns=['ID']).duplicated().sum()}")

print("\n--- Target Column ('Satisfaction') Value Counts & Balance ---")
target_counts = df["Satisfaction"].value_counts(dropna=False)
target_pct = df["Satisfaction"].value_counts(normalize=True, dropna=False) * 100
print(pd.DataFrame({"count": target_counts, "percent": target_pct.round(2)}))

print("\n--- Unique Values of Categorical Columns ---")
cat_cols = df.select_dtypes(include="object").columns.tolist()
for col in cat_cols:
    print(f"  {col}: {df[col].unique().tolist()}")

print("\n--- Rating Columns (0-5) Zero Counts & Min/Max ---")
rating_cols = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]
for col in rating_cols:
    zeros = (df[col] == 0).sum()
    print(
        f"  {col:42s} | min={df[col].min()} max={df[col].max()} | zeros={zeros:5d} ({zeros/len(df)*100:.2f}%)"
    )


# %%
# ==============================================================================
# Step 4: Data Cleaning
# ==============================================================================
print("\n" + "=" * 70)
print("Step 4: Data Cleaning")
print("=" * 70)

df_clean = df.copy()

# 1. Impute missing values in 'Arrival Delay' using the median.
# Justification: Arrival Delay is strongly right-skewed (median = 0.0 min,
# mean = 15.09 min, max = 1584 min). Median imputation avoids skewing typical
# on-time flights with extreme delay outliers.
arrival_delay_median = float(df_clean["Arrival Delay"].median())
missing_before = int(df_clean["Arrival Delay"].isnull().sum())
df_clean["Arrival Delay"] = df_clean["Arrival Delay"].fillna(arrival_delay_median)
print(
    f"Imputed {missing_before} missing 'Arrival Delay' values with median = {arrival_delay_median:.1f}"
)

# 2. Drop pure identifier column ('ID') because row IDs carry no predictive signal
# and would cause models to memorize arbitrary survey order.
if "ID" in df_clean.columns:
    df_clean = df_clean.drop(columns=["ID"])
    print("Dropped identifier column: 'ID'")

# 3. Drop exact duplicate rows (checked after removing ID so true duplicates are caught)
rows_before = len(df_clean)
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
rows_dropped = rows_before - len(df_clean)
print(f"Dropped {rows_dropped} duplicate rows. Remaining rows: {len(df_clean):,}")

# 4. Zeros in 0-5 service-rating columns:
# Justification: In this Kaggle airline survey, 0 means "Not Applicable" (e.g.,
# passenger did not use in-flight Wi-Fi or online booking), NOT missing data or
# a rating worse than 1. Dropping zeros would discard >10% of rows, and median
# imputation would fabricate service usage. We keep 0 as-is so tree-based models
# can naturally separate "Not Applicable (0)" from ratings 1-5.
print("Retained 0 values in 0-5 rating columns as 'Not Applicable' indicator.")
print(f"Total remaining NaNs in cleaned dataset: {int(df_clean.isnull().sum().sum())}")


# %%
# ==============================================================================
# Step 5: Exploratory Data Analysis (EDA)
# ==============================================================================
print("\n" + "=" * 70)
print("Step 5: Exploratory Data Analysis (Saving PNGs to eda_charts/)")
print("=" * 70)

EDA_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")

# Chart 1: Target distribution count plot
fig, ax = plt.subplots(figsize=(7, 5))
order = ["Neutral or Dissatisfied", "Satisfied"]
sns.countplot(data=df_clean, x="Satisfaction", order=order, hue="Satisfaction", legend=False, ax=ax)
for patch in ax.patches:
    count = int(patch.get_height())
    pct = count / len(df_clean) * 100
    ax.annotate(
        f"{count:,}\n({pct:.1f}%)",
        (patch.get_x() + patch.get_width() / 2, count),
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
ax.set_title("Passenger Satisfaction Distribution", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Satisfaction")
ax.set_ylabel("Number of Passengers")
ax.set_ylim(0, df_clean["Satisfaction"].value_counts().max() * 1.15)
plt.tight_layout()
fig.savefig(EDA_DIR / "01_target_distribution.png", dpi=150)
plt.close(fig)

# Chart 2: Satisfaction rate by Class, Type of Travel, Customer Type, and Gender
df_eda = df_clean.copy()
df_eda["Satisfied_Flag"] = (df_eda["Satisfaction"] == "Satisfied").astype(int)

cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, col in zip(axes.flat, cat_features):
    rates = (
        df_eda.groupby(col, as_index=False)["Satisfied_Flag"]
        .mean()
        .sort_values("Satisfied_Flag", ascending=False)
    )
    rates["Satisfied_Pct"] = rates["Satisfied_Flag"] * 100
    sns.barplot(data=rates, x=col, y="Satisfied_Pct", hue=col, legend=False, ax=ax)
    for patch in ax.patches:
        val = patch.get_height()
        ax.annotate(
            f"{val:.1f}%",
            (patch.get_x() + patch.get_width() / 2, val + 1.2),
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 100)
fig.suptitle("Passenger Satisfaction Rate Across Categorical Segments", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(EDA_DIR / "02_satisfaction_by_categoricals.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Chart 3: Distribution plots for Age and Flight Distance vs Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(
    data=df_clean,
    x="Age",
    hue="Satisfaction",
    bins=30,
    kde=True,
    stat="density",
    common_norm=False,
    ax=axes[0],
)
axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Age (years)")

sns.histplot(
    data=df_clean,
    x="Flight Distance",
    hue="Satisfaction",
    bins=35,
    kde=True,
    stat="density",
    common_norm=False,
    ax=axes[1],
)
axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Flight Distance (miles)")
plt.tight_layout()
fig.savefig(EDA_DIR / "03_age_distance_distributions.png", dpi=150)
plt.close(fig)

# Chart 4: Correlation heatmap of all numeric features (including binary target)
numeric_df = df_eda.select_dtypes(include=[np.number])
corr_matrix = numeric_df.corr()
fig, ax = plt.subplots(figsize=(15, 12))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    annot_kws={"size": 7},
    linewidths=0.4,
    ax=ax,
)
ax.set_title("Correlation Heatmap of Numeric Features & Target", fontsize=14, fontweight="bold", pad=12)
plt.tight_layout()
fig.savefig(EDA_DIR / "04_correlation_heatmap.png", dpi=150)
plt.close(fig)

# Chart 5: Satisfaction rate vs each of the 14 service-rating columns (0-5)
fig, axes = plt.subplots(4, 4, figsize=(18, 15))
for ax, col in zip(axes.flat, rating_cols):
    rating_rates = df_eda.groupby(col, as_index=False)["Satisfied_Flag"].mean()
    rating_rates["Satisfied_Pct"] = rating_rates["Satisfied_Flag"] * 100
    sns.barplot(data=rating_rates, x=col, y="Satisfied_Pct", color="#3b82f6", ax=ax)
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating (0 = N/A, 1–5)")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 105)
# Hide the 2 unused subplot slots in the 4x4 grid (14 rating columns -> 16 slots)
for unused_ax in axes.flat[len(rating_cols):]:
    unused_ax.set_visible(False)
fig.suptitle("Average Satisfaction Rate (%) by Service Rating (0–5)", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(EDA_DIR / "05_service_ratings_vs_satisfaction.png", dpi=150, bbox_inches="tight")
plt.close(fig)

saved_eda = sorted(p.name for p in EDA_DIR.glob("*.png"))
print(f"Saved EDA charts: {saved_eda}")


# %%
# ==============================================================================
# Step 6: Feature Engineering & Encoding
# ==============================================================================
print("\n" + "=" * 70)
print("Step 6: Feature Engineering & Encoding")
print("=" * 70)

# Encode target explicitly so 1 always means 'Satisfied' and 0 means 'Neutral or Dissatisfied'
TARGET_MAPPING = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
y = df_clean["Satisfaction"].map(TARGET_MAPPING).astype(int)
X_raw = df_clean.drop(columns=["Satisfaction"]).copy()

# Encoding strategy:
# - Binary categorical columns ('Gender', 'Customer Type', 'Type of Travel') each
#   have exactly 2 values, so LabelEncoder maps them cleanly to 0/1 without adding
#   redundant columns or introducing ordinal distortion.
# - Multi-class column 'Class' ('Business', 'Economy', 'Economy Plus') has 3 values
#   whose alphabetical order does not match cabin tier order, so we use One-Hot
#   Encoding (via pandas/OneHotEncoder-style fixed categories) so linear models do
#   not assume false numeric spacing.
binary_cat_cols = ["Gender", "Customer Type", "Type of Travel"]
label_encoders = {}
for col in binary_cat_cols:
    le = LabelEncoder()
    X_raw[col] = le.fit_transform(X_raw[col])
    label_encoders[col] = le
    mapping = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
    print(f"  LabelEncoded '{col}': {mapping}")

# One-hot encode 'Class' with fixed category order for deterministic inference
class_categories = sorted(df_clean["Class"].unique().tolist())
for cls_name in class_categories:
    X_raw[f"Class_{cls_name}"] = (X_raw["Class"] == cls_name).astype(int)
X_encoded = X_raw.drop(columns=["Class"])
print(f"  OneHotEncoded 'Class' into columns: {[f'Class_{c}' for c in class_categories]}")

FEATURE_COLUMNS = X_encoded.columns.tolist()
print(f"Total encoded features: {len(FEATURE_COLUMNS)}")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
encoders_bundle = {
    "target_mapping": TARGET_MAPPING,
    "inverse_target_mapping": {v: k for k, v in TARGET_MAPPING.items()},
    "label_encoders": label_encoders,
    "class_categories": class_categories,
    "arrival_delay_median": arrival_delay_median,
}
joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
joblib.dump(FEATURE_COLUMNS, MODELS_DIR / "feature_columns.joblib")
print("Saved encoders.joblib and feature_columns.joblib to models/")


# %%
# ==============================================================================
# Step 7: Train-Test Split (80/20 Stratified)
# ==============================================================================
print("\n" + "=" * 70)
print("Step 7: Train-Test Split (80/20 Stratified)")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)
print(f"X_train shape: {X_train.shape}, y_train satisfied rate: {y_train.mean():.4f}")
print(f"X_test shape : {X_test.shape}, y_test satisfied rate : {y_test.mean():.4f}")


# %%
# ==============================================================================
# Step 8: Feature Scaling
# ==============================================================================
print("\n" + "=" * 70)
print("Step 8: Feature Scaling (StandardScaler fit on train only)")
print("=" * 70)

# Fit scaler ONLY on X_train to prevent test-set data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
print("Fitted StandardScaler on X_train and saved models/scaler.joblib")


# %%
# ==============================================================================
# Step 9: Model Building
# ==============================================================================
print("\n" + "=" * 70)
print("Step 9: Model Building (4 Classifiers)")
print("=" * 70)

# Hyperparameters are chosen to prevent overfitting (e.g., bounded tree depth and
# minimum leaf samples for Decision Tree & Random Forest; subsampling and learning
# rate regularization for XGBoost) while capturing non-linear interactions.
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=RANDOM_STATE,
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=20,
        min_samples_split=40,
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
}

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train_scaled, y_train)
print("All 4 models trained successfully!")


# %%
# ==============================================================================
# Step 10: Model Evaluation, Generalization Check & Comparison
# ==============================================================================
print("\n" + "=" * 70)
print("Step 10: Model Evaluation & Comparison")
print("=" * 70)

results = []
roc_data = {}

for name, model in models.items():
    # Evaluate on BOTH train and test sets to verify there is no overfitting/underfitting
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    y_test_prob = model.predict_proba(X_test_scaled)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred)
    rec = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_prob)
    cm = confusion_matrix(y_test, y_test_pred)

    results.append(
        {
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Overfit Gap": round(train_acc - test_acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1 Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
        }
    )

    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    roc_data[name] = (fpr, tpr, roc_auc)

    print(f"\n--- {name} ---")
    print(f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | Gap: {train_acc - test_acc:+.4f}")
    print("Confusion Matrix (rows=Actual [0,1], cols=Predicted [0,1]):")
    print(cm)
    print("Classification Report:")
    print(
        classification_report(
            y_test,
            y_test_pred,
            target_names=["Neutral or Dissatisfied", "Satisfied"],
        )
    )

comparison_df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
print("\n=== Model Comparison Summary ===")
print(comparison_df.to_string(index=False))

best_row = comparison_df.iloc[0]
best_model_name = best_row["Model"]
best_model = models[best_model_name]
print(
    f"\nWINNER (Highest Test Accuracy): {best_model_name} "
    f"(Test Accuracy = {best_row['Test Accuracy']:.4f}, F1 = {best_row['F1 Score']:.4f}, ROC-AUC = {best_row['ROC-AUC']:.4f})"
)

# Grouped bar chart of Test Accuracy, F1 Score, and ROC-AUC
plot_df = comparison_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "F1 Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", ax=ax)
for patch in ax.patches:
    val = patch.get_height()
    if val > 0:
        ax.annotate(
            f"{val:.3f}",
            (patch.get_x() + patch.get_width() / 2, val + 0.004),
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=45,
        )
ax.set_title("Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold", pad=12)
ax.set_ylabel("Score")
ax.set_ylim(0.80, 1.03)
ax.legend(title="Metric", loc="lower right")
plt.tight_layout()
fig.savefig(EDA_DIR / "06_model_comparison.png", dpi=150)
plt.close(fig)

# Bonus ROC Curves comparison chart
fig, ax = plt.subplots(figsize=(8, 6))
for name, (fpr, tpr, auc_val) in roc_data.items():
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance")
ax.set_title("ROC Curves — All Four Classifiers", fontsize=14, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
plt.tight_layout()
fig.savefig(EDA_DIR / "07_roc_curves.png", dpi=150)
plt.close(fig)


# %%
# ==============================================================================
# Step 11: Feature Importance & Model Persistence
# ==============================================================================
print("\n" + "=" * 70)
print("Step 11: Feature Importance & Artifact Persistence")
print("=" * 70)

rf_model = models["Random Forest"]

def get_feature_importance_df(clf, feature_names):
    """Extract normalized feature importances from tree or linear estimators."""
    if hasattr(clf, "feature_importances_"):
        scores = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        scores = np.abs(clf.coef_[0])
        scores = scores / scores.sum()
    else:
        raise ValueError("Model does not expose feature importances.")
    return (
        pd.DataFrame({"Feature": feature_names, "Importance": scores})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

best_imp_df = get_feature_importance_df(best_model, FEATURE_COLUMNS)
rf_imp_df = get_feature_importance_df(rf_model, FEATURE_COLUMNS)

print(f"\nTop 10 Features — {best_model_name} (Winner):")
print(best_imp_df.head(10).to_string(index=False))

print("\nTop 10 Features — Random Forest (Comparison):")
print(rf_imp_df.head(10).to_string(index=False))

# Plot top 12 features for the winning model and Random Forest side by side
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
sns.barplot(data=best_imp_df.head(12), x="Importance", y="Feature", color="#10b981", ax=axes[0])
axes[0].set_title(f"Top 12 Features — {best_model_name} (Winner)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Relative Importance")

sns.barplot(data=rf_imp_df.head(12), x="Importance", y="Feature", color="#3b82f6", ax=axes[1])
axes[1].set_title("Top 12 Features — Random Forest (Comparison)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Relative Importance")

plt.tight_layout()
fig.savefig(EDA_DIR / "08_feature_importance.png", dpi=150)
plt.close(fig)

# Persist the winning model + metadata alongside scaler, encoders, and feature list
joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
model_metadata = {
    "best_model_name": best_model_name,
    "metrics": best_row.to_dict(),
    "comparison_table": comparison_df.to_dict(orient="records"),
    "top_features": best_imp_df.head(10).to_dict(orient="records"),
}
joblib.dump(model_metadata, MODELS_DIR / "model_metadata.joblib")

print("\nPersisted artifacts in models/:")
for artifact in sorted(MODELS_DIR.glob("*.joblib")):
    print(f"  - {artifact.name} ({artifact.stat().st_size / 1024:.1f} KB)")

