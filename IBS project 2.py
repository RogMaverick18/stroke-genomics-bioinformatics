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
from sklearn.model_selection import train_test_split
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
except:
    print("Mixed precision not available")

# Set paths for Kaggle
DATA_DIR = "/kaggle/input/megastroke/MEGASTROKE"

# Memory-efficient function to load and combine MEGASTROKE files
def load_megastroke_data(data_dir, sample_frac=0.2):  # Sample 20% to save memory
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

# Release memory
del megastroke_df, df_encoded
gc.collect()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Release memory
X_copy = X.copy()  # Keep a copy for feature names
del X
gc.collect()

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype('float32')
X_test_scaled = scaler.transform(X_test).astype('float32')

# Handle class imbalance with SMOTE
print("\nApplying SMOTE to balance classes...")
# Use more memory-efficient implementation for SMOTE
smote = SMOTE(random_state=42) 
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

# Prep tensors for later use
X_train_tensor = tf.convert_to_tensor(X_train_resampled[:1000], dtype=tf.float32)  # Just enough for SHAP
X_test_tensor = tf.convert_to_tensor(X_test_scaled[:100], dtype=tf.float32)        # Just enough for SHAP

print(f"\nData shapes after preprocessing:")
print(f"X_train: {X_train_resampled.shape}, y_train: {y_train_resampled.shape}")
print(f"X_test: {X_test_scaled.shape}, y_test: {y_test.shape}")

# Free memory
del X_train, y_train
gc.collect()

# Process ML models one by one to save memory
print("\nTraining ML models...")

# Define ML models (just 2 as baseline)
ml_models = {}
ml_scores = {}

# Logistic Regression
print("\n🔹 Model: Logistic Regression")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_resampled, y_train_resampled)
y_pred = lr_model.predict(X_test_scaled)
y_prob = lr_model.predict_proba(X_test_scaled)[:, 1]
test_auc = roc_auc_score(y_test, y_prob)
ml_scores["Logistic Regression"] = test_auc
ml_models["Logistic Regression"] = lr_model

print(f"Test ROC-AUC: {test_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save prediction data for plotting
lr_fpr, lr_tpr, _ = roc_curve(y_test, y_prob)

# XGBoost
print("\n🔹 Model: XGBoost")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train_resampled, y_train_resampled)
y_pred = xgb_model.predict(X_test_scaled)
y_prob = xgb_model.predict_proba(X_test_scaled)[:, 1]
test_auc = roc_auc_score(y_test, y_prob)
ml_scores["XGBoost"] = test_auc
ml_models["XGBoost"] = xgb_model

print(f"Test ROC-AUC: {test_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save prediction data for plotting
xgb_fpr, xgb_tpr, _ = roc_curve(y_test, y_prob)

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

# Better callbacks for faster training
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6),
]

# Process DL models one by one
print("\nTraining DL models...")
dl_models = {}
dl_scores = {}

# Clear previous TF session
tf.keras.backend.clear_session()
gc.collect()

# 1. Simple Feed-Forward Neural Network (MLP)
print("\n🔹 Deep Learning Model: Simple MLP")
def create_mlp_model(input_dim):
    # Same architecture, just optimized compilation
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
        # Enable mixed precision
        jit_compile=True  # Use XLA compilation for speed
    )
    return model

mlp_model = create_mlp_model(X_train_resampled.shape[1])
mlp_model.summary()

# Train with GPU-optimized settings
history = mlp_model.fit(
    X_train_resampled, y_train_resampled,
    validation_split=0.1,  # Reduce validation set to 10% for speed
    epochs=10,            # Reduce max epochs - early stopping will catch good models
    batch_size=4096,      # Larger batch size for P100 - helps GPU utilization
    callbacks=callbacks,
    verbose=1,            # Show progress bar
    use_multiprocessing=True,
    workers=4             # Parallel data loading
)

y_prob = mlp_model.predict(X_test_scaled, batch_size=8192, verbose=1).flatten()
y_pred = (y_prob > 0.5).astype(int)
test_auc = roc_auc_score(y_test, y_prob)
dl_scores["Simple MLP"] = test_auc
dl_models["Simple MLP"] = mlp_model

print(f"Test ROC-AUC: {test_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save prediction data for plotting
mlp_fpr, mlp_tpr, _ = roc_curve(y_test, y_prob)

# Plot training history
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Simple MLP - Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['auc'], label='Training AUC')
if 'val_auc' in history.history:
    plt.plot(history.history['val_auc'], label='Validation AUC')
plt.title('Simple MLP - AUC Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('AUC')
plt.legend()
plt.tight_layout()
plt.show()

# Clear memory
del mlp_model, history
tf.keras.backend.clear_session()
gc.collect()

# 2. Deep Neural Network with Residual Connections
print("\n🔹 Deep Learning Model: Deep Residual Network")
def create_deep_residual_network(input_dim):
    # Keep same architecture, optimize compilation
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
        jit_compile=True  # XLA compilation for speed
    )
    return model

resnet_model = create_deep_residual_network(X_train_resampled.shape[1])
resnet_model.summary()

# Train with GPU-optimized settings
history = resnet_model.fit(
    X_train_resampled, y_train_resampled,
    validation_split=0.1,  # Reduced validation split
    epochs=10,             # Reduced epochs
    batch_size=4096,       # Increased batch size for P100
    callbacks=callbacks,
    verbose=1,
    use_multiprocessing=True,
    workers=4
)

y_prob = resnet_model.predict(X_test_scaled, batch_size=8192, verbose=1).flatten()
y_pred = (y_prob > 0.5).astype(int)
test_auc = roc_auc_score(y_test, y_prob)
dl_scores["Deep Residual Network"] = test_auc
dl_models["Deep Residual Network"] = resnet_model

print(f"Test ROC-AUC: {test_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save prediction data for plotting
resnet_fpr, resnet_tpr, _ = roc_curve(y_test, y_prob)

# Plot training history
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Deep Residual Network - Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['auc'], label='Training AUC')
if 'val_auc' in history.history:
    plt.plot(history.history['val_auc'], label='Validation AUC')
plt.title('Deep Residual Network - AUC Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('AUC')
plt.legend()
plt.tight_layout()
plt.show()

# Clear memory
del resnet_model, history
tf.keras.backend.clear_session()
gc.collect()

# 3. Wide & Deep Network
print("\n🔹 Deep Learning Model: Wide & Deep Network")
def create_wide_and_deep_model(input_dim):
    # Keep architecture, optimize compilation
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
        jit_compile=True  # XLA compilation
    )
    return model

widedeep_model = create_wide_and_deep_model(X_train_resampled.shape[1])
widedeep_model.summary()

# Train with GPU-optimized batch size
history = widedeep_model.fit(
    X_train_resampled, y_train_resampled,
    validation_split=0.1,
    epochs=10,
    batch_size=4096,  # Larger batch size for P100
    callbacks=callbacks,
    verbose=1,
    use_multiprocessing=True,
    workers=4
)

y_prob = widedeep_model.predict(X_test_scaled, batch_size=8192, verbose=1).flatten()
y_pred = (y_prob > 0.5).astype(int)
test_auc = roc_auc_score(y_test, y_prob)
dl_scores["Wide & Deep Network"] = test_auc
dl_models["Wide & Deep Network"] = widedeep_model

print(f"Test ROC-AUC: {test_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save prediction data for plotting
widedeep_fpr, widedeep_tpr, _ = roc_curve(y_test, y_prob)

# Plot training history
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Wide & Deep Network - Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['auc'], label='Training AUC')
if 'val_auc' in history.history:
    plt.plot(history.history['val_auc'], label='Validation AUC')
plt.title('Wide & Deep Network - AUC Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('AUC')
plt.legend()
plt.tight_layout()
plt.show()

# Combine all scores
all_scores = {**ml_scores, **dl_scores}

# Compare model performance
plt.figure(figsize=(10, 6))
bar_colors = ['#3498db' if model_name in ml_models else '#e74c3c' for model_name in all_scores.keys()]
plt.bar(all_scores.keys(), all_scores.values(), color=bar_colors)
plt.title("Model Performance Comparison (ROC-AUC)")
plt.ylabel("ROC-AUC Score")
plt.ylim(0.5, 1.0)
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#3498db', label='ML Models'),
    Patch(facecolor='#e74c3c', label='DL Models')
]
plt.legend(handles=legend_elements)
plt.show()

# Select best model
best_model_name = max(all_scores, key=all_scores.get)
print(f"\nBest model: {best_model_name} (ROC-AUC: {all_scores[best_model_name]:.4f})")

# Feature importance for best model (if it's an ML model)
if best_model_name in ml_models:
    best_model = ml_models[best_model_name]
    
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        feature_importance = pd.DataFrame({
            'Feature': X_copy.columns,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=feature_importance.head(15))
        plt.title(f'Feature Importance - {best_model_name}')
        plt.tight_layout()
        plt.show()
    
    # Get predictions for confusion matrix
    if best_model_name == "Logistic Regression":
        y_prob = lr_model.predict_proba(X_test_scaled)[:, 1]
    else:  # XGBoost
        y_prob = xgb_model.predict_proba(X_test_scaled)[:, 1]
elif best_model_name in dl_models:
    best_model = dl_models[best_model_name]
    
    # SHAP values for feature importance in DL models (using pre-prepared tensors)
    try:
        import shap
        explainer = shap.DeepExplainer(best_model, X_train_tensor)
        shap_values = explainer.shap_values(X_test_tensor)
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test[:100], feature_names=X_copy.columns, show=False)
        plt.title(f'SHAP Feature Importance - {best_model_name}')
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"SHAP analysis not available: {e}")
    
    # Get predictions
    y_prob = best_model.predict(X_test_scaled, verbose=0).flatten()

# Confusion matrix for best model
y_pred = (y_prob > 0.5).astype(int)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title(f'Confusion Matrix - {best_model_name}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# ROC curve comparison
plt.figure(figsize=(10, 8))

# Plot for each model using saved curves
plt.plot(lr_fpr, lr_tpr, linestyle='--', linewidth=1.5, label=f'Logistic Regression (AUC = {ml_scores["Logistic Regression"]:.4f})')
plt.plot(xgb_fpr, xgb_tpr, linestyle='--', linewidth=1.5, label=f'XGBoost (AUC = {ml_scores["XGBoost"]:.4f})')
plt.plot(mlp_fpr, mlp_tpr, linestyle='-', linewidth=2, label=f'Simple MLP (AUC = {dl_scores["Simple MLP"]:.4f})')
plt.plot(resnet_fpr, resnet_tpr, linestyle='-', linewidth=2, label=f'Deep Residual Network (AUC = {dl_scores["Deep Residual Network"]:.4f})')
plt.plot(widedeep_fpr, widedeep_tpr, linestyle='-', linewidth=2, label=f'Wide & Deep Network (AUC = {dl_scores["Wide & Deep Network"]:.4f})')

# Random guess line
plt.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random Guess')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves for All Models')
plt.legend()
plt.grid(alpha=0.3)
plt.show()