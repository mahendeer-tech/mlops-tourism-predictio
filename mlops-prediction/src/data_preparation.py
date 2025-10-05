import os
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier
from datasets import Dataset, load_dataset
from huggingface_hub import HfApi, login
import joblib
import warnings

warnings.filterwarnings("ignore")

# ---------------- CONFIG ---------------- #
CONFIG_PATH = '../config.yaml'  # adjust relative path as needed

if not os.path.exists(CONFIG_PATH):
    raise FileNotFoundError(f"Config not found: {CONFIG_PATH}. Create config.yaml in repo root.")

with open(CONFIG_PATH, 'r') as f:
    config = yaml.safe_load(f)

RAW_DATA_PATH = config.get('raw_data_path')
OUTPUT_DIR = config.get('output_dir', 'output')
TARGET_COL = config.get('target_col', 'ProdTaken')
DROP_COLS = config.get('drop_cols', [])
TEST_SIZE = config.get('test_size', 0.2)
RANDOM_STATE = config.get('random_state', 42)
HF_DATASET_REPO = config.get('hf_dataset_repo', "yourusername/VisitWithUs_MLOps")
HF_MODEL_REPO = config.get('hf_model_repo', "yourusername/wellness-tourism-model")
FEATURES = config.get('features', 'auto')
HF_TOKEN = config.get('hf_token', None)  # optional: store token in config

# ---------------- STEP 1: DATA LOADING & CLEANING ---------------- #
def load_local_data():
    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(f"Raw data not found: {RAW_DATA_PATH}.")
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"Loaded raw shape: {df.shape}")
    return df

def clean_data(df):
    print("\nMissing values before clean:\n", df.isnull().sum())
    df = df.drop_duplicates()
    existing_drops = [c for c in DROP_COLS if c in df.columns]
    if existing_drops:
        df = df.drop(columns=existing_drops)
        print(f"Dropped columns: {existing_drops}")
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target '{TARGET_COL}' not found in columns.")
    cat_cols = df.select_dtypes(include=['object']).columns
    if len(cat_cols) > 0:
        print("\nCategorical summary post-clean:\n", df[cat_cols].describe().T)
    print(f"Cleaned data shape: {df.shape}")
    return df

def split_data(df):
    feature_cols = FEATURES if FEATURES != 'auto' else [c for c in df.columns if c not in DROP_COLS + [TARGET_COL]]
    X = df[feature_cols]
    y = df[TARGET_COL]
    if len(y.unique()) < 2:
        raise ValueError(f"Target '{TARGET_COL}' has insufficient unique values: {y.unique()}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # Save splits
    X_train.to_csv(os.path.join(OUTPUT_DIR, "X_train.csv"), index=False)
    y_train.to_csv(os.path.join(OUTPUT_DIR, "y_train.csv"), index=False)
    X_test.to_csv(os.path.join(OUTPUT_DIR, "X_test.csv"), index=False)
    y_test.to_csv(os.path.join(OUTPUT_DIR, "y_test.csv"), index=False)
    print(f"Train/Test splits saved in '{OUTPUT_DIR}'")
    return X_train, X_test, y_train, y_test

def load_hf_dataset():
    print("Loading dataset from Hugging Face...")
    ds_train = load_dataset(HF_DATASET_REPO, split="train")
    ds_test = load_dataset(HF_DATASET_REPO, split="test")
    train_df = ds_train.to_pandas()
    test_df = ds_test.to_pandas()
    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test

# ---------------- STEP 2: MODEL TRAINING ---------------- #
def train_model(X_train, y_train):
    model = XGBClassifier(
        objective='binary:logistic',
        random_state=RANDOM_STATE,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1],
        'subsample': [0.8, 1.0]
    }
    grid = GridSearchCV(model, param_grid, scoring='f1', cv=3, verbose=1, n_jobs=-1)
    grid.fit(X_train, y_train)
    print("\nBest hyperparameters:", grid.best_params_)
    return grid.best_estimator_, grid.best_params_

# ---------------- STEP 3: EVALUATION ---------------- #
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print("\n--- Evaluation Metrics ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------------- STEP 4: HF MODEL UPLOAD ---------------- #
def upload_model_hf(model, model_repo=HF_MODEL_REPO, token=HF_TOKEN):
    if not token:
        print("HF token not set. Skipping model upload.")
        return
    local_path = "best_model.joblib"
    joblib.dump(model, local_path)
    login(token=token)
    api = HfApi()
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo="best_model.joblib",
        repo_id=model_repo,
        repo_type="model"
    )
    print(f"Model uploaded to HF: {model_repo}")

# ---------------- MAIN ---------------- #
if __name__ == "__main__":
    # Choose source: local CSV or HF dataset
    if RAW_DATA_PATH and os.path.exists(RAW_DATA_PATH):
        df = load_local_data()
        df_clean = clean_data(df)
        X_train, X_test, y_train, y_test = split_data(df_clean)
    else:
        X_train, X_test, y_train, y_test = load_hf_dataset()

    best_model, best_params = train_model(X_train, y_train)
    evaluate_model(best_model, X_test, y_test)
    upload_model_hf(best_model)








# import os
# import yaml
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from datasets import Dataset, push_to_hub  # For optional HF upload
# import warnings
# warnings.filterwarnings('ignore')

# # Load config from YAML
# CONFIG_PATH = '../config.yaml'  # Relative from scripts/ to root
# if not os.path.exists(CONFIG_PATH):
#     raise FileNotFoundError(f"Config not found: {CONFIG_PATH}. Create config.yaml in repo root.")

# with open(CONFIG_PATH, 'r') as f:
#     config = yaml.safe_load(f)

# # Extract config values
# RAW_DATA_PATH = config['raw_data_path']
# OUTPUT_DIR = config['output_dir']
# TARGET_COL = config['target_col']
# DROP_COLS = config['drop_cols']
# TEST_SIZE = config['test_size']
# RANDOM_STATE = config['random_state']
# HF_REPO = config['hf_repo']  # Optional; check if provided

# def load_data():
#     """Load raw data from local CSV."""
#     if not os.path.exists(RAW_DATA_PATH):
#         raise FileNotFoundError(f"Raw data not found: {RAW_DATA_PATH}. Ensure tourism.csv is in data/.")
    
#     df = pd.read_csv(RAW_DATA_PATH)
#     print(f"Loaded raw shape: {df.shape}")
#     print("Columns:", df.columns.tolist())
#     return df

# def clean_data(df):
#     """Clean: Drop dups, unnecessary cols, check missing."""
#     print("\nMissing values before clean:\n", df.isnull().sum())
    
#     # Drop duplicates
#     initial_rows = len(df)
#     df_clean = df.drop_duplicates(keep='first')
#     print(f"Dropped {initial_rows - len(df_clean)} duplicates. New shape: {df_clean.shape}")
    
#     # Drop unnecessary columns if they exist
#     existing_drops = [col for col in DROP_COLS if col in df_clean.columns]
#     if existing_drops:
#         df_clean = df_clean.drop(columns=existing_drops)
#         print(f"Dropped columns: {existing_drops}")
    
#     # Check target exists
#     if TARGET_COL not in df_clean.columns:
#         raise ValueError(f"Target '{TARGET_COL}' not found. Available: {df_clean.columns.tolist()}")
    
#     # Categorical summary if any object cols
#     cat_cols = df_clean.select_dtypes(include=['object']).columns
#     if len(cat_cols) > 0:
#         print("\nCategorical Summary Post-Clean:")
#         print(df_clean[cat_cols].describe().T)
    
#     print(f"Final clean shape: {df_clean.shape}")
#     return df_clean

# def split_and_save(df_clean):
#     """Split stratified, save X/y separately for explicit features/target."""
#     # Define features from config (auto-infer if 'auto')
#     if config['features'] == 'auto':
#         all_cols = set(df_clean.columns)
#         drop_set = set(DROP_COLS + [TARGET_COL])
#         feature_cols = list(all_cols - drop_set)
#         print(f"Auto-inferred features: {feature_cols}")
#     else:
#         feature_cols = config['features']
#         missing_feats = [f for f in feature_cols if f not in df_clean.columns]
#         if missing_feats:
#             raise ValueError(f"Missing features in data: {missing_feats}")
    
#     # Extract X and y
#     X = df_clean[feature_cols]
#     y = df_clean[TARGET_COL]
    
#     # Check if stratification possible
#     if len(y.unique()) < 2:
#         raise ValueError(f"Target '{TARGET_COL}' has insufficient unique values: {y.unique()}")
    
#     # Split
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
#     )
    
#     # Ensure output dir exists
#     os.makedirs(OUTPUT_DIR, exist_ok=True)
    
#     # Save separate files
#     X_train.to_csv(os.path.join(OUTPUT_DIR, 'X_train.csv'), index=False)
#     y_train.to_csv(os.path.join(OUTPUT_DIR, 'y_train.csv'), index=False)
#     X_test.to_csv(os.path.join(OUTPUT_DIR, 'X_test.csv'), index=False)
#     y_test.to_csv(os.path.join(OUTPUT_DIR, 'y_test.csv'), index=False)
    
#     # Optional: Save combined for convenience
#     train_df = X_train.copy()
#     train_df[TARGET_COL] = y_train
#     test_df = X_test.copy()
#     test_df[TARGET_COL] = y_test
#     train_df.to_csv(os.path.join(OUTPUT_DIR, 'train.csv'), index=False)
#     test_df.to_csv(os.path.join(OUTPUT_DIR, 'test.csv'), index=False)
    
#     print(f"Saved explicit splits: X_train/y_train (shapes: {X_train.shape}/{y_train.shape})")
#     print(f"Saved explicit splits: X_test/y_test (shapes: {X_test.shape}/{y_test.shape})")
#     print(f"Target balance in train:\n{y_train.value_counts(normalize=True).round(3)}")
    
#     return X_train, y_train, X_test, y_test

# def upload_to_hf(train_df, test_df):
#     """Optional: Upload splits to HF dataset repo."""
#     if not HF_REPO or HF_REPO == 'yourusername/VisitWithUs_MLOps':  # Skip if default/placeholder
#         print("\nSkipping HF upload: Set 'hf_repo' in config.yaml.")
#         return
    
#     print("\nUploading to HF (ensure HF_TOKEN is set)...")
#     train_ds = Dataset.from_pandas(train_df)
#     test_ds = Dataset.from_pandas(test_df)
    
#     train_ds.push_to_hub(HF_REPO, split="train")
#     test_ds.push_to_hub(HF_REPO, split="test")
#     print("Upload complete!")

# if __name__ == "__main__":
#     # Main pipeline
#     df = load_data()
#     df_clean = clean_data(df)
#     train_df, test_df = split_and_save(df_clean)
    
#     # Optional upload (uncomment to enable)
#     # upload_to_hf(train_df, test_df)
    
#     print("\nData preparation complete! Ready for modeling.")