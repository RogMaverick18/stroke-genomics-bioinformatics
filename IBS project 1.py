!pip install -q tensorflow scikit-learn xgboost matplotlib seaborn
!pip install -U scikit-learn imbalanced-learn
!pip install -q shap

# Uninstall any existing incompatible versions first
!pip uninstall -y torch-scatter torch-sparse torch-geometric
# Install compatible versions using the official PyG wheel index
!pip install -q torch-scatter -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
!pip install -q torch-sparse -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
!pip install -q torch-geometric
# Install torch-cluster compatible with torch 2.6.0 + cu124
!pip install -q torch-cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, precision_recall_curve
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import plot_model
import shap
import warnings
warnings.filterwarnings('ignore')

# Enable mixed precision for faster training
try:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
except:
    print("Mixed precision not available")

# Set paths for Kaggle
DATA_DIR = "/kaggle/input/megastroke/MEGASTROKE"

# Function to load and combine all MEGASTROKE files
def load_megastroke_data(data_dir):
    all_data = []
    
    # Get all files with .out extension
    file_paths = glob.glob(os.path.join(data_dir, "*.out"))
    
    for file_path in file_paths:
        # Extract stroke type and population from filename
        filename = os.path.basename(file_path)
        parts = filename.split('.')
        stroke_type = parts[1] + '.' + parts[2]  # e.g., 1.AS, 2.AIS, etc.
        population = parts[3]  # EUR or TRANS
        
        # Load data
        df = pd.read_csv(file_path, sep='\s+')
        
        # Add stroke type and population columns
        df['StrokeType'] = stroke_type
        df['Population'] = population
        
        all_data.append(df)
    
    # Combine all dataframes
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Loaded {len(file_paths)} files with {len(combined_df)} total SNPs")
    return combined_df

# Load data
print("Loading MEGASTROKE data...")
megastroke_df = load_megastroke_data(DATA_DIR)

# Display basic info
print("\nDataset overview:")
print(megastroke_df.info())
print("\nSample data:")
print(megastroke_df.head())

# Define stroke-associated SNPs (using p-value threshold)
P_VALUE_THRESHOLD = 5e-8  # Genome-wide significance threshold
megastroke_df['StrokeAssociated'] = (megastroke_df['P-value'] < P_VALUE_THRESHOLD).astype(int)

# Check class distribution
print("\nStroke-associated SNPs distribution:")
print(megastroke_df['StrokeAssociated'].value_counts())
print(megastroke_df['StrokeAssociated'].value_counts(normalize=True).map(lambda x: f"{x:.2%}"))

# Feature engineering
# Convert Allele1 and Allele2 to one-hot encoding
categorical_features = ['Allele1', 'Allele2']
df_encoded = pd.get_dummies(megastroke_df, columns=categorical_features, drop_first=True)

# Create additional features
df_encoded['LogPValue'] = -np.log10(df_encoded['P-value'])
df_encoded['AbsEffect'] = np.abs(df_encoded['Effect'])
df_encoded['EffectSignificance'] = df_encoded['Effect'] / df_encoded['StdErr']
df_encoded['EffectFreqProduct'] = df_encoded['Effect'] * df_encoded['Freq1']

# One-hot encode stroke type and population
df_encoded = pd.get_dummies(df_encoded, columns=['StrokeType', 'Population'])

# Prepare features and target
drop_cols = ['MarkerName', 'P-value']
X = df_encoded.drop(columns=drop_cols + ['StrokeAssociated'])
y = df_encoded['StrokeAssociated']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert to tensors for deep learning
X_train_tensor = tf.convert_to_tensor(X_train_scaled, dtype=tf.float32)
X_test_tensor = tf.convert_to_tensor(X_test_scaled, dtype=tf.float32)
y_train_tensor = tf.convert_to_tensor(y_train.values, dtype=tf.float32)
y_test_tensor = tf.convert_to_tensor(y_test.values, dtype=tf.float32)

# Handle class imbalance with SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print(f"\nData shapes after preprocessing:")
print(f"X_train: {X_train_resampled.shape}, y_train: {y_train_resampled.shape}")
print(f"X_test: {X_test_scaled.shape}, y_test: {y_test.shape}")

# Define ML models (just 2 as baseline)
ml_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

# Train and evaluate ML models
ml_scores = {}

for name, model in ml_models.items():
    print(f"\n🔹 Model: {name}")
    
    # Train on the resampled dataset
    model.fit(X_train_resampled, y_train_resampled)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    # Performance metrics
    test_auc = roc_auc_score(y_test, y_prob)
    ml_scores[name] = test_auc
    
    print(f"Test ROC-AUC: {test_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

# Define a simple callback list for all DL models
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]

# 1. Simple Feed-Forward Neural Network (MLP)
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
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    return model

# 2. Deep Neural Network with Residual Connections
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
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    return model

# 3. Wide & Deep Network (specialized for tabular data)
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
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    return model

# Dictionary to store DL models
dl_models = {
    "Simple MLP": create_mlp_model(X_train_resampled.shape[1]),
    "Deep Residual Network": create_deep_residual_network(X_train_resampled.shape[1]),
    "Wide & Deep Network": create_wide_and_deep_model(X_train_resampled.shape[1])
}

# Train and evaluate DL models
dl_scores = {}
dl_histories = {}

for name, model in dl_models.items():
    print(f"\n🔹 Deep Learning Model: {name}")
    model.summary()
    
    # Train model
    history = model.fit(
        X_train_resampled, y_train_resampled,
        validation_split=0.2,
        epochs=20,
        batch_size=256,
        callbacks=callbacks,
        verbose=2
    )
    
    dl_histories[name] = history
    
    # Evaluate
    y_prob = model.predict(X_test_scaled, verbose=0).flatten()
    y_pred = (y_prob > 0.5).astype(int)
    
    # Performance metrics
    test_auc = roc_auc_score(y_test, y_prob)
    dl_scores[name] = test_auc
    
    print(f"Test ROC-AUC: {test_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot training history
    plt.figure(figsize=(12, 5))
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{name} - Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot AUC
    plt.subplot(1, 2, 2)
    plt.plot(history.history['auc'], label='Training AUC')
    plt.plot(history.history['val_auc'], label='Validation AUC')
    plt.title(f'{name} - AUC Over Epochs')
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
            'Feature': X.columns,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=feature_importance.head(15))
        plt.title(f'Feature Importance - {best_model_name}')
        plt.tight_layout()
        plt.show()
    
    # Get predictions
    y_prob = best_model.predict_proba(X_test_scaled)[:, 1]
elif best_model_name in dl_models:
    best_model = dl_models[best_model_name]
    
    # SHAP values for feature importance in DL models
    try:
        # Take a subset for SHAP analysis (for speed)
        explainer = shap.DeepExplainer(best_model, X_train_tensor[:1000])
        shap_values = explainer.shap_values(X_test_tensor[:100])
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test[:100], feature_names=X.columns, show=False)
        plt.title(f'SHAP Feature Importance - {best_model_name}')
        plt.tight_layout()
        plt.show()
    except:
        print("SHAP analysis not available")
    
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
from sklearn.metrics import roc_curve

# Plot for each model
for name, model in {**ml_models, **dl_models}.items():
    if name in ml_models:
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:  # DL model
        y_prob = model.predict(X_test_scaled, verbose=0).flatten()
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    
    linestyle = '-' if name in dl_models else '--'
    linewidth = 2 if name in dl_models else 1.5
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.4f})', linestyle=linestyle, linewidth=linewidth)

# Random guess line
plt.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random Guess')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves for All Models')
plt.legend()
plt.grid(alpha=0.3)
plt.show()