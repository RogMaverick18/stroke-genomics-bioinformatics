!pip install -q tensorflow scikit-learn==1.2.2 xgboost matplotlib seaborn
!pip install -q imbalanced-learn==0.10.1
!pip install -q shap

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
import gc  # For garbage collection
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

# Enable mixed precision for faster training
try:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print("Mixed precision enabled")
except:
    print("Mixed precision not available")

# Set paths for Kaggle
DATA_DIR = "/kaggle/input/megastroke/MEGASTROKE"

# Memory-efficient function to load and combine MEGASTROKE files
def load_megastroke_data(data_dir, sample_frac=0.05):  # Sample ONLY 5% to save memory
    all_data = []
    
    # Get all files with .out extension
    file_paths = glob.glob(os.path.join(data_dir, "*.out"))
    
    for file_path in file_paths:
        # Extract stroke type and population from filename
        filename = os.path.basename(file_path)
        parts = filename.split('.')
        stroke_type = parts[1] + '.' + parts[2]
        population = parts[3]
        
        # Use efficient dtypes to reduce memory
        dtype_dict = {
            'MarkerName': 'category',
            'Allele1': 'category',
            'Allele2': 'category', 
            'Freq1': 'float32',
            'Effect': 'float32',
            'StdErr': 'float32',
            'P-value': 'float64'  # Keep P-value as float64 for precision
        }
        
        # Load with efficient dtypes and sample
        df = pd.read_csv(file_path, sep='\s+', dtype=dtype_dict)
        df = df.sample(frac=sample_frac, random_state=42)
        
        # Add type information
        df['StrokeType'] = stroke_type
        df['Population'] = population
        
        all_data.append(df)
        
        # Force garbage collection
        gc.collect()
    
    # Combine all dataframes
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Loaded {len(file_paths)} files with {len(combined_df)} sampled SNPs")
    
    # Clear temporary data
    del all_data
    gc.collect()
    
    return combined_df

# Load data
print("Loading MEGASTROKE data (sampled to save memory)...")
megastroke_df = load_megastroke_data(DATA_DIR)

# Define stroke-associated SNPs (using p-value threshold)
P_VALUE_THRESHOLD = 5e-8  # Genome-wide significance threshold
megastroke_df['StrokeAssociated'] = (megastroke_df['P-value'] < P_VALUE_THRESHOLD).astype('int8')

# Check class distribution
print("\nStroke-associated SNPs distribution:")
print(megastroke_df['StrokeAssociated'].value_counts())
print(megastroke_df['StrokeAssociated'].value_counts(normalize=True).map(lambda x: f"{x:.2%}"))

# Process data in chunks to save memory
# Convert Allele1 and Allele2 to one-hot encoding
print("\nPerforming feature engineering...")
categorical_features = ['Allele1', 'Allele2']
df_encoded = pd.get_dummies(megastroke_df, columns=categorical_features, drop_first=True)

# Create additional features
df_encoded['LogPValue'] = -np.log10(df_encoded['P-value']).astype('float32')
df_encoded['AbsEffect'] = np.abs(df_encoded['Effect']).astype('float32')
df_encoded['EffectSignificance'] = (df_encoded['Effect'] / df_encoded['StdErr']).astype('float32')
df_encoded['EffectFreqProduct'] = (df_encoded['Effect'] * df_encoded['Freq1']).astype('float32')

# One-hot encode stroke type and population
df_encoded = pd.get_dummies(df_encoded, columns=['StrokeType', 'Population'])

# Prepare features and target
drop_cols = ['MarkerName', 'P-value']
X = df_encoded.drop(columns=drop_cols + ['StrokeAssociated']).astype('float32')
y = df_encoded['StrokeAssociated']

# Create a version of features without P-value derived features
print("\nCreating leak-free feature set...")
leakage_features = ['LogPValue']  # Features directly derived from P-value
X_noleak = X.drop(columns=leakage_features)
print(f"Original features: {X.shape[1]}, Leak-free features: {X_noleak.shape[1]}")

# Release memory
del megastroke_df, df_encoded
gc.collect()

# MEMORY OPTIMIZATION: Special train-test split with less SMOTE
# First use stratified sampling to get a smaller but balanced subset
positive_indices = np.where(y == 1)[0]
negative_indices = np.where(y == 0)[0]

# Sample negative examples to reduce dataset size but maintain all positive examples
SUBSAMPLE_SIZE = min(len(negative_indices), 10000)  # Keep at most 10k negatives
sampled_negative_indices = np.random.choice(negative_indices, size=SUBSAMPLE_SIZE, replace=False)
combined_indices = np.concatenate([positive_indices, sampled_negative_indices])

# Create a smaller balanced dataset from these indices
X_small = X.iloc[combined_indices]
X_noleak_small = X_noleak.iloc[combined_indices]
y_small = y.iloc[combined_indices]

print(f"\nCreated smaller balanced dataset for analysis:")
print(f"Original dataset: {len(y)} samples")
print(f"Smaller dataset: {len(y_small)} samples with {sum(y_small)} positive cases")
print(f"Class distribution in smaller dataset:")
print(pd.Series(y_small).value_counts(normalize=True).map(lambda x: f"{x:.2%}"))

# Now do proper train-test split on this smaller dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_small, y_small, test_size=0.2, random_state=42, stratify=y_small
)

X_noleak_train, X_noleak_test, _, _ = train_test_split(
    X_noleak_small, y_small, test_size=0.2, random_state=42, stratify=y_small
)

# Release memory but keep copies for feature names
X_copy = X.iloc[:100].copy()  # Just keep enough for column names
X_noleak_copy = X_noleak.iloc[:100].copy()
del X, X_noleak, X_small, X_noleak_small
gc.collect()

# Scale numerical features for both feature sets
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype('float32')
X_test_scaled = scaler.transform(X_test).astype('float32')

scaler_noleak = StandardScaler()
X_noleak_train_scaled = scaler_noleak.fit_transform(X_noleak_train).astype('float32')
X_noleak_test_scaled = scaler_noleak.transform(X_noleak_test).astype('float32')

# Handle class imbalance with SMOTE for both feature sets if still needed
print("\nApplying SMOTE if needed for final balancing...")
if sum(y_train == 1) / len(y_train) < 0.4:  # Apply SMOTE only if still quite imbalanced
    smote = SMOTE(random_state=42) 
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    X_noleak_train_resampled, y_noleak_train_resampled = smote.fit_resample(X_noleak_train_scaled, y_train)
else:
    # If already reasonably balanced, skip SMOTE
    X_train_resampled, y_train_resampled = X_train_scaled, y_train
    X_noleak_train_resampled, y_noleak_train_resampled = X_noleak_train_scaled, y_train

# Prep tensors for later use
X_train_tensor = tf.convert_to_tensor(X_train_resampled[:1000], dtype=tf.float32)  # Just enough for SHAP
X_test_tensor = tf.convert_to_tensor(X_test_scaled[:100], dtype=tf.float32)        # Just enough for SHAP

print(f"\nData shapes after memory-efficient preprocessing:")
print(f"X_train: {X_train_resampled.shape}, y_train: {y_train_resampled.shape}")
print(f"X_test: {X_test_scaled.shape}, y_test: {y_test.shape}")
print(f"X_noleak_train: {X_noleak_train_resampled.shape}, y_noleak_train: {y_noleak_train_resampled.shape}")

# Free memory
del X_train, y_train, X_noleak_train
gc.collect()

# First enable GPU memory growth to avoid memory fragmentation
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # Currently, memory growth needs to be the same across GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("Memory growth enabled on GPUs")
    except RuntimeError as e:
        # Memory growth must be set before GPUs have been initialized
        print(e)

# Configure TensorFlow for performance
tf.config.optimizer.set_jit(True)  # Enable XLA (Accelerated Linear Algebra)
print("XLA acceleration enabled")

# Define callbacks for later use
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6),
]

# =========================== MEMORY-EFFICIENT DL MODELS ===========================
# Functions for the DL models need to be defined BEFORE cross-validation

# Function to create MLP model
def create_mlp_model(input_dim):
    model = Sequential([
        Dense(128, activation='relu', input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
        jit_compile=True  # Use XLA compilation for speed
    )
    return model

# Function to create residual network
def create_deep_residual_network(input_dim):
    inputs = Input(shape=(input_dim,))
    
    # First block
    x = Dense(256, activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    
    # Residual block 1
    block_1 = Dense(128, activation='relu')(x)
    block_1 = BatchNormalization()(block_1)
    block_1 = Dropout(0.4)(block_1)
    block_1 = Dense(128, activation='relu')(block_1)
    block_1 = BatchNormalization()(block_1)
    
    # Add skip connection
    x = Concatenate()([x, block_1])
    
    # Residual block 2
    x = Dense(64, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    
    # Final prediction
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
        jit_compile=True
    )
    return model

# Function to create wide & deep model
def create_wide_and_deep_model(input_dim):
    # Input layer
    inputs = Input(shape=(input_dim,))
    
    # Wide path (linear model)
    wide = Dense(16)(inputs)
    
    # Deep path (DNN)
    deep = Dense(128, activation='relu')(inputs)
    deep = BatchNormalization()(deep)
    deep = Dropout(0.4)(deep)
    deep = Dense(64, activation='relu')(deep)
    deep = BatchNormalization()(deep)
    deep = Dropout(0.3)(deep)
    deep = Dense(32, activation='relu')(deep)
    deep = BatchNormalization()(deep)
    
    # Combine wide and deep paths
    combined = Concatenate()([wide, deep])
    
    # Output layer
    outputs = Dense(1, activation='sigmoid')(combined)
    
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
        jit_compile=True
    )
    return model

# Define the model functions dictionary
dl_model_functions = {
    "Simple MLP": create_mlp_model,
    "Deep Residual Network": create_deep_residual_network, 
    "Wide & Deep Network": create_wide_and_deep_model
}

# =========================== MEMORY-EFFICIENT CROSS-VALIDATION ===========================
print("\nPerforming memory-efficient cross-validation...")

# Import needed for cloning estimators
from sklearn.base import clone

# Define ML models
ml_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

# Store results
ml_scores = {}
ml_trained_models = {}
cv_results = {}
dl_cv_results = {}

# Create a smaller subset for cross-validation to save memory
MAX_CV_SIZE = 8000  # Maximum samples for cross-validation
if len(X_train_resampled) > MAX_CV_SIZE:
    print(f"\nSubsampling data for cross-validation (using {MAX_CV_SIZE} samples)...")
    # Ensure class balance
    positive_indices = np.where(y_train_resampled == 1)[0]
    negative_indices = np.where(y_train_resampled == 0)[0]
    
    # Get equal numbers of each class if possible
    n_each_class = min(len(positive_indices), len(negative_indices), MAX_CV_SIZE // 2)
    
    sampled_positive = np.random.choice(positive_indices, size=n_each_class, replace=False)
    sampled_negative = np.random.choice(negative_indices, size=n_each_class, replace=False)
    cv_indices = np.concatenate([sampled_positive, sampled_negative])
    
    # Create CV datasets
    X_cv = X_train_resampled[cv_indices]
    # Convert to numpy array to avoid pandas indexing issues
    y_cv = y_train_resampled[cv_indices] if isinstance(y_train_resampled, np.ndarray) else y_train_resampled.to_numpy()[cv_indices]
    X_noleak_cv = X_noleak_train_resampled[cv_indices]
else:
    X_cv = X_train_resampled
    # Convert to numpy array to avoid pandas indexing issues
    y_cv = y_train_resampled if isinstance(y_train_resampled, np.ndarray) else y_train_resampled.to_numpy()
    X_noleak_cv = X_noleak_train_resampled

print(f"Cross-validation data shape: {X_cv.shape}")

# Define cross-validation strategy - use fewer folds to save memory
cv_folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# Run cross-validation for ML models
for name, model in ml_models.items():
    print(f"\n🔹 Cross-validating: {name}")
    
    # Cross-validation with all features
    print("With all features...")
    roc_aucs = []
    fold = 1
    
    for train_idx, val_idx in cv_folds.split(X_cv, y_cv):
        print(f"Fold {fold}/3...")
        X_fold_train, X_fold_val = X_cv[train_idx], X_cv[val_idx]
        y_fold_train, y_fold_val = y_cv[train_idx], y_cv[val_idx]  # Works now with numpy array
        
        # Create a fresh model clone for each fold
        fold_model = clone(model)
        fold_model.fit(X_fold_train, y_fold_train)
        
        # Evaluate
        y_fold_pred = fold_model.predict_proba(X_fold_val)[:, 1]
        fold_auc = roc_auc_score(y_fold_val, y_fold_pred)
        roc_aucs.append(fold_auc)
        
        print(f"  Fold {fold} AUC: {fold_auc:.4f}")
        fold += 1
        
        # Clear memory
        del fold_model, X_fold_train, X_fold_val
        gc.collect()
    
    # Store cross-validation results
    cv_results[name] = {'test_roc_auc': np.array(roc_aucs)}
    
    print(f"Mean CV AUC: {np.mean(roc_aucs):.4f} ± {np.std(roc_aucs):.4f}")
    
    # Cross-validation with leak-free features
    print("\nWith leak-free features...")
    roc_aucs_noleak = []
    fold = 1
    
    for train_idx, val_idx in cv_folds.split(X_noleak_cv, y_cv):
        print(f"Fold {fold}/3...")
        X_fold_train, X_fold_val = X_noleak_cv[train_idx], X_noleak_cv[val_idx]
        y_fold_train, y_fold_val = y_cv[train_idx], y_cv[val_idx]  # Works now with numpy array
        
        # Create a fresh model clone for each fold
        fold_model = clone(model)
        fold_model.fit(X_fold_train, y_fold_train)
        
        # Evaluate
        y_fold_pred = fold_model.predict_proba(X_fold_val)[:, 1]
        fold_auc = roc_auc_score(y_fold_val, y_fold_pred)
        roc_aucs_noleak.append(fold_auc)
        
        print(f"  Fold {fold} AUC: {fold_auc:.4f}")
        fold += 1
        
        # Clear memory
        del fold_model, X_fold_train, X_fold_val
        gc.collect()
    
    # Store cross-validation results
    cv_results[f"{name} (No Leak)"] = {'test_roc_auc': np.array(roc_aucs_noleak)}
    
    print(f"Mean CV AUC (No Leak): {np.mean(roc_aucs_noleak):.4f} ± {np.std(roc_aucs_noleak):.4f}")
    
    # Compare performance with and without leakage features
    auc_diff = np.mean(roc_aucs) - np.mean(roc_aucs_noleak)
    print(f"\nAUC difference (with vs. without P-value features): {auc_diff:.4f}")
    if auc_diff > 0.05:
        print("⚠️ Significant performance drop without P-value features!")
        print("This suggests the model was relying heavily on the leaked information.")

# For DL models, just do cross-validation on one model to save memory
dl_cv_results = {}
dl_models_to_cv = ["Simple MLP"]  # Only cross-validate the simplest model

for model_name in dl_models_to_cv:
    print(f"\n🔹 Cross-validating: {model_name}")
    model_fn = dl_model_functions[model_name]
    
    # Initialize dictionary for this model with empty dictionaries for regular and noleak results
    dl_cv_results[model_name] = {}
    
    # Cross-validation with all features
    print("With all features...")
    roc_aucs = []
    fold = 1
    
    # Define mini-callbacks for CV (fewer epochs/patience)
    cv_callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6),
    ]
    
    for train_idx, val_idx in cv_folds.split(X_cv, y_cv):
        print(f"Fold {fold}/3...")
        X_fold_train, X_fold_val = X_cv[train_idx], X_cv[val_idx]
        y_fold_train, y_fold_val = y_cv[train_idx], y_cv[val_idx]  # Works now with numpy array
        
        # Create a fresh model for this fold
        input_dim = X_fold_train.shape[1]
        fold_model = model_fn(input_dim)
        
        # Train with validation data from this fold
        fold_model.fit(
            X_fold_train, y_fold_train,
            validation_data=(X_fold_val, y_fold_val),
            epochs=5,  # Fewer epochs for CV
            batch_size=2048,
            callbacks=cv_callbacks,
            verbose=0
        )
        
        # Evaluate
        y_fold_pred = fold_model.predict(X_fold_val, verbose=0).flatten()
        fold_auc = roc_auc_score(y_fold_val, y_fold_pred)
        roc_aucs.append(fold_auc)
        
        print(f"  Fold {fold} AUC: {fold_auc:.4f}")
        fold += 1
        
        # Clear memory
        del fold_model, X_fold_train, X_fold_val
        tf.keras.backend.clear_session()
        gc.collect()
    
    # Store results - modified to use the initialized dictionary
    dl_cv_results[model_name]['regular'] = np.array(roc_aucs)
    
    print(f"Mean CV AUC: {np.mean(roc_aucs):.4f} ± {np.std(roc_aucs):.4f}")
    
    # Cross-validation with leak-free features
    print("\nWith leak-free features...")
    roc_aucs_noleak = []
    fold = 1
    
    for train_idx, val_idx in cv_folds.split(X_noleak_cv, y_cv):
        print(f"Fold {fold}/3...")
        X_fold_train, X_fold_val = X_noleak_cv[train_idx], X_noleak_cv[val_idx]
        y_fold_train, y_fold_val = y_cv[train_idx], y_cv[val_idx]  # Works now with numpy array
        
        # Create a fresh model for this fold
        input_dim = X_fold_train.shape[1]
        fold_model = model_fn(input_dim)
        
        # Train with validation data from this fold
        fold_model.fit(
            X_fold_train, y_fold_train,
            validation_data=(X_fold_val, y_fold_val),
            epochs=5,  # Fewer epochs for CV
            batch_size=2048,
            callbacks=cv_callbacks,
            verbose=0
        )
        
        # Evaluate
        y_fold_pred = fold_model.predict(X_fold_val, verbose=0).flatten()
        fold_auc = roc_auc_score(y_fold_val, y_fold_pred)
        roc_aucs_noleak.append(fold_auc)
        
        print(f"  Fold {fold} AUC: {fold_auc:.4f}")
        fold += 1
        
        # Clear memory
        del fold_model, X_fold_train, X_fold_val
        tf.keras.backend.clear_session()
        gc.collect()
    
    # Store results in the format expected by the summary section, modified to use the initialized dictionary
    dl_cv_results[model_name]['noleak'] = np.array(roc_aucs_noleak)
    
    print(f"Mean CV AUC (No Leak): {np.mean(roc_aucs_noleak):.4f} ± {np.std(roc_aucs_noleak):.4f}")
    
    # Compare performance with and without leakage features
    auc_diff = np.mean(roc_aucs) - np.mean(roc_aucs_noleak)
    print(f"\nAUC difference (with vs. without P-value features): {auc_diff:.4f}")
    if auc_diff > 0.05:
        print("⚠️ Significant performance drop without P-value features!")
        print("This suggests the model was relying heavily on the leaked information.")

# Visualize cross-validation results
plt.figure(figsize=(12, 6))
model_names = []
cv_means = []
cv_stds = []
cv_noleak_means = []
cv_noleak_stds = []

for name in ml_models.keys():
    model_names.append(name)
    cv_means.append(cv_results[name]['test_roc_auc'].mean())
    cv_stds.append(cv_results[name]['test_roc_auc'].std())
    cv_noleak_means.append(cv_results[f"{name} (No Leak)"]['test_roc_auc'].mean())
    cv_noleak_stds.append(cv_results[f"{name} (No Leak)"]['test_roc_auc'].std())

# Add DL model if available
for name in dl_cv_results.keys():
    model_names.append(name)
    cv_means.append(np.mean(dl_cv_results[name]['regular']))
    cv_stds.append(np.std(dl_cv_results[name]['regular']))
    cv_noleak_means.append(np.mean(dl_cv_results[name]['noleak']))
    cv_noleak_stds.append(np.std(dl_cv_results[name]['noleak']))

x = np.arange(len(model_names))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
rects1 = ax.bar(x - width/2, cv_means, width, yerr=cv_stds, label='All Features', color='#3498db')
rects2 = ax.bar(x + width/2, cv_noleak_means, width, yerr=cv_noleak_stds, label='No P-value Features', color='#2ecc71')

ax.set_ylabel('ROC AUC Score')
ax.set_title('Cross-Validation Results by Model')
ax.set_xticks(x)
ax.set_xticklabels(model_names)
ax.legend()
ax.set_ylim([0.5, 1.0])
ax.grid(axis='y', alpha=0.3)

# Add a horizontal line at 0.5 (random guessing)
ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.show()

# Now proceed with the full model training on the complete dataset
print("\nCross-validation complete. Now training final models on full dataset...")

# For each model, train on both regular and leak-free features
for name, model in ml_models.items():
    print(f"\n🔹 Model: {name}")
    
    # Regular features model
    print("Training with all features...")
    model.fit(X_train_resampled, y_train_resampled)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    test_auc = roc_auc_score(y_test, y_prob)
    print(f"Test ROC-AUC (regular features): {test_auc:.4f}")
    print("\nClassification Report (regular features):")
    print(classification_report(y_test, y_pred))
    ml_scores[name] = test_auc
    ml_trained_models[name] = model
    
    # Save prediction data for plotting
    if name == "Logistic Regression":
        lr_fpr, lr_tpr, _ = roc_curve(y_test, y_prob)
    else:  # XGBoost
        xgb_fpr, xgb_tpr, _ = roc_curve(y_test, y_prob)
    
    # Leak-free features model
    print("\nTraining with leak-free features...")
    noleak_model = type(model)(**model.get_params())  # Clone to get a fresh model
    noleak_model.fit(X_noleak_train_resampled, y_noleak_train_resampled)
    y_pred_noleak = noleak_model.predict(X_noleak_test_scaled)
    y_prob_noleak = noleak_model.predict_proba(X_noleak_test_scaled)[:, 1]
    test_auc_noleak = roc_auc_score(y_test, y_prob_noleak)
    print(f"Test ROC-AUC (leak-free features): {test_auc_noleak:.4f}")
    print("\nClassification Report (leak-free features):")
    print(classification_report(y_test, y_pred_noleak))
    ml_scores[f"{name} (No Leak)"] = test_auc_noleak
    ml_trained_models[f"{name} (No Leak)"] = noleak_model
    
    # Save prediction data for leak-free models
    if name == "Logistic Regression":
        lr_noleak_fpr, lr_noleak_tpr, _ = roc_curve(y_test, y_prob_noleak)
    else:  # XGBoost
        xgb_noleak_fpr, xgb_noleak_tpr, _ = roc_curve(y_test, y_prob_noleak)
    
    # Show feature importance for XGBoost right away
    if name == "XGBoost":
        print("\nFeature importance analysis:")
        importances = model.feature_importances_
        feature_importance = pd.DataFrame({
            'Feature': X_copy.columns,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        print("Top 10 most important features:")
        print(feature_importance.head(10))
        
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Importance', y='Feature', data=feature_importance.head(15))
        plt.title(f'Feature Importance - {name}', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        if 'LogPValue' in feature_importance.head(5)['Feature'].values:
            print("\n⚠️ WARNING: LogPValue is among the top features!")
            print("This confirms data leakage - the model is using information directly derived from the target definition.")

# Memory-efficient training for DL models
dl_models = {}
dl_scores = {}

# Train each model type
for model_name, model_fn in dl_model_functions.items():
    print(f"\n🔹 Deep Learning Model: {model_name}")
    
    # Regular features model
    print("Training with all features...")
    model = model_fn(X_train_resampled.shape[1])
    
    # Do a small validation split to check for overfitting
    history = model.fit(
        X_train_resampled, y_train_resampled,
        validation_split=0.1,  # 10% validation
        epochs=10,
        batch_size=4096,
        callbacks=callbacks,
        verbose=1
    )
    
    y_prob = model.predict(X_test_scaled, batch_size=8192, verbose=1).flatten()
    y_pred = (y_prob > 0.5).astype(int)
    test_auc = roc_auc_score(y_test, y_prob)
    print(f"Test ROC-AUC: {test_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    dl_scores[model_name] = test_auc
    dl_models[model_name] = model
    
    # Save ROC curve data
    if model_name == "Simple MLP":
        mlp_fpr, mlp_tpr, _ = roc_curve(y_test, y_prob)
    elif model_name == "Deep Residual Network":
        resnet_fpr, resnet_tpr, _ = roc_curve(y_test, y_prob)
    else:  # Wide & Deep
        widedeep_fpr, widedeep_tpr, _ = roc_curve(y_test, y_prob)
    
    # Plot training history
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{model_name} - Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['auc'], label='Training AUC')
    if 'val_auc' in history.history:
        plt.plot(history.history['val_auc'], label='Validation AUC')
    plt.title(f'{model_name} - AUC Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # Train with leak-free features
    print("\nTraining with leak-free features...")
    noleak_model = model_fn(X_noleak_train_resampled.shape[1])
    
    history_noleak = noleak_model.fit(
        X_noleak_train_resampled, y_noleak_train_resampled,
        validation_split=0.1,
        epochs=10,
        batch_size=4096,
        callbacks=callbacks,
        verbose=1
    )
    
    y_prob_noleak = noleak_model.predict(X_noleak_test_scaled, batch_size=8192, verbose=1).flatten()
    y_pred_noleak = (y_prob_noleak > 0.5).astype(int)
    test_auc_noleak = roc_auc_score(y_test, y_prob_noleak)
    print(f"Test ROC-AUC (No Leak): {test_auc_noleak:.4f}")
    print("\nClassification Report (No Leak):")
    print(classification_report(y_test, y_pred_noleak))
    dl_scores[f"{model_name} (No Leak)"] = test_auc_noleak
    dl_models[f"{model_name} (No Leak)"] = noleak_model
    
    # Save ROC curve data for leak-free models
    if model_name == "Simple MLP":
        mlp_noleak_fpr, mlp_noleak_tpr, _ = roc_curve(y_test, y_prob_noleak)
    elif model_name == "Deep Residual Network":
        resnet_noleak_fpr, resnet_noleak_tpr, _ = roc_curve(y_test, y_prob_noleak)
    else:  # Wide & Deep
        widedeep_noleak_fpr, widedeep_noleak_tpr, _ = roc_curve(y_test, y_prob_noleak)
    
    # Compare training histories
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='All Features - Training')
    plt.plot(history.history['val_loss'], label='All Features - Validation')
    plt.plot(history_noleak.history['loss'], label='No Leak - Training', linestyle='--')
    plt.plot(history_noleak.history['val_loss'], label='No Leak - Validation', linestyle='--')
    plt.title(f'{model_name} - Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['auc'], label='All Features - Training')
    if 'val_auc' in history.history:
        plt.plot(history.history['val_auc'], label='All Features - Validation')
    plt.plot(history_noleak.history['auc'], label='No Leak - Training', linestyle='--')
    if 'val_auc' in history_noleak.history:
        plt.plot(history_noleak.history['val_auc'], label='No Leak - Validation', linestyle='--')
    plt.title(f'{model_name} - AUC Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # Clear memory
    del model, noleak_model, history, history_noleak
    tf.keras.backend.clear_session()
    gc.collect()

# =========================== RESULTS VISUALIZATION ===========================
# Combine all scores
all_scores = {**ml_scores, **dl_scores}

# Compare model performance
plt.figure(figsize=(14, 8))
bar_colors = []
for model_name in all_scores.keys():
    if "(No Leak)" in model_name:
        bar_colors.append('#2ecc71')  # Green for no-leak models
    elif model_name in ml_models:
        bar_colors.append('#3498db')  # Blue for ML models
    else:
        bar_colors.append('#e74c3c')  # Red for DL models

plt.bar(all_scores.keys(), all_scores.values(), color=bar_colors)
plt.title("Model Performance Comparison (ROC-AUC)", fontsize=16)
plt.ylabel("ROC-AUC Score")
plt.ylim(0.5, 1.0)
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#3498db', label='ML Models (All Features)'),
    Patch(facecolor='#e74c3c', label='DL Models (All Features)'),
    Patch(facecolor='#2ecc71', label='Models without P-value Features')
]
plt.legend(handles=legend_elements, loc='upper right')
plt.tight_layout()
plt.show()

# ROC curve comparison - focusing on model types and feature sets
plt.figure(figsize=(14, 10))

# Plot for ML models
plt.plot(lr_fpr, lr_tpr, linestyle='-', linewidth=2, color='#3498db', 
         label=f'LR - All Features (AUC = {ml_scores["Logistic Regression"]:.4f})')
plt.plot(lr_noleak_fpr, lr_noleak_tpr, linestyle='--', linewidth=2, color='#3498db',
         label=f'LR - No Leak (AUC = {ml_scores["Logistic Regression (No Leak)"]:.4f})')

plt.plot(xgb_fpr, xgb_tpr, linestyle='-', linewidth=2, color='#9b59b6',
         label=f'XGBoost - All Features (AUC = {ml_scores["XGBoost"]:.4f})')
plt.plot(xgb_noleak_fpr, xgb_noleak_tpr, linestyle='--', linewidth=2, color='#9b59b6',
         label=f'XGBoost - No Leak (AUC = {ml_scores["XGBoost (No Leak)"]:.4f})')

# Plot for DL models (only one example to avoid cluttering)
plt.plot(mlp_fpr, mlp_tpr, linestyle='-', linewidth=2, color='#e74c3c',
         label=f'MLP - All Features (AUC = {dl_scores["Simple MLP"]:.4f})')
plt.plot(mlp_noleak_fpr, mlp_noleak_tpr, linestyle='--', linewidth=2, color='#e74c3c',
         label=f'MLP - No Leak (AUC = {dl_scores["Simple MLP (No Leak)"]:.4f})')

# Random guess line
plt.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random Guess')

plt.xlabel('False Positive Rate', fontsize=14)
plt.ylabel('True Positive Rate', fontsize=14)
plt.title('ROC Curves: Impact of Removing P-value Features', fontsize=16)
plt.legend(loc='lower right', fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Feature importance for best model (if it's XGBoost)
best_model_name = max(all_scores, key=all_scores.get)
print(f"\nBest model: {best_model_name} (ROC-AUC: {all_scores[best_model_name]:.4f})")

if "XGBoost" in best_model_name and "(No Leak)" not in best_model_name:
    best_model = ml_trained_models["XGBoost"]
    
    importances = best_model.feature_importances_
    feature_importance = pd.DataFrame({
        'Feature': X_copy.columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=feature_importance.head(15))
    plt.title(f'Feature Importance - {best_model_name}', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # Check if LogPValue is a top feature
    if 'LogPValue' in feature_importance.head(5)['Feature'].values:
        print("\n⚠️ WARNING: LogPValue is among the top features!")
        print("This confirms data leakage - the model is using information directly derived from the target definition.")

# Summary of CV results
print("\n=========================== CROSS-VALIDATION SUMMARY ===========================")
print("ML Models CV Results:")
for model_name in ml_models.keys():
    reg_auc = cv_results[model_name]['test_roc_auc'].mean()
    reg_std = cv_results[model_name]['test_roc_auc'].std()
    noleak_auc = cv_results[f"{model_name} (No Leak)"]['test_roc_auc'].mean()
    noleak_std = cv_results[f"{model_name} (No Leak)"]['test_roc_auc'].std()
    auc_diff = reg_auc - noleak_auc
    
    print(f"\n{model_name}:")
    print(f"  All features:   AUC = {reg_auc:.4f} ± {reg_std:.4f}")
    print(f"  No leak:        AUC = {noleak_auc:.4f} ± {noleak_std:.4f}")
    print(f"  AUC Difference: {auc_diff:.4f}")
    if auc_diff > 0.05:
        print(f"  ⚠️ Significant performance drop without P-value features!")

print("\nDL Models CV Results:")
for model_name in dl_cv_results.keys():
    reg_auc = np.mean(dl_cv_results[model_name]['regular'])
    reg_std = np.std(dl_cv_results[model_name]['regular'])
    noleak_auc = np.mean(dl_cv_results[model_name]['noleak'])
    noleak_std = np.std(dl_cv_results[model_name]['noleak'])
    auc_diff = reg_auc - noleak_auc
    
    print(f"\n{model_name}:")
    print(f"  All features:   AUC = {reg_auc:.4f} ± {reg_std:.4f}")
    print(f"  No leak:        AUC = {noleak_auc:.4f} ± {noleak_std:.4f}")
    print(f"  AUC Difference: {auc_diff:.4f}")
    if auc_diff > 0.05:
        print(f"  ⚠️ Significant performance drop without P-value features!")