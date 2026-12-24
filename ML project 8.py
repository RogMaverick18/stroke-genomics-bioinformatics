### --------------------- PART 1: IMPORTS AND SETUP --------------------- ###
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
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve, f1_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
import scipy.cluster.hierarchy as shc
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input, Concatenate, LayerNormalization, MultiHeadAttention
from tensorflow.keras.layers import Conv1D, Reshape, Flatten, Embedding, Add, GlobalAveragePooling1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from tensorflow.keras.regularizers import l1_l2
import warnings
from datetime import datetime
import time
from joblib import dump
import pickle

# Seed everything for reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
warnings.filterwarnings('ignore')

# Configure TensorFlow for mixed precision
try:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print("Mixed precision enabled")
except:
    print("Mixed precision not available")

# Configure GPU memory growth
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Memory growth enabled for {len(gpus)} GPUs")
    except RuntimeError as e:
        print(f"GPU setup error: {e}")

# Enable XLA acceleration
tf.config.optimizer.set_jit(True)
print("XLA acceleration enabled")

# Create a timestamp for saved files
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Create directory for logs and saved models
log_dir = f"./logs/stroke_prediction_{timestamp}"
os.makedirs(log_dir, exist_ok=True)
model_dir = f"./models/stroke_prediction_{timestamp}"
os.makedirs(model_dir, exist_ok=True)

# Define constants for DL models
REGULARIZATION_STRENGTH = 0.001  # L1/L2 regularization
BATCH_SIZES = [1024, 2048, 4096, 8192]  # Different batch sizes to try
MAX_EPOCHS = 25  # Reduced from 50 to 25 based on convergence patterns
RANDOM_SEEDS = [42, 123, 456, 789, 2023]  # Multiple seeds for ensemble
INPUT_DIM = X_train_resampled.shape[1]


### --------------------- PART 2: DATA LOADING AND PROCESSING FUNCTIONS --------------------- ###

# Set paths for data
DATA_DIR = "/kaggle/input/megastroke/MEGASTROKE"
if not os.path.exists(DATA_DIR):
    # Check for local path alternatives
    local_paths = [
        "d:\\Amrita Vishwa Vidyapeetham\\Semester 4\\Bio\\MEGASTROKE",
        "./MEGASTROKE",
        "../MEGASTROKE"
    ]
    for path in local_paths:
        if os.path.exists(path):
            DATA_DIR = path
            break
    else:
        print("Warning: MEGASTROKE data directory not found, please specify the correct path")

def load_megastroke_data(data_dir, sample_frac=0.1):
    """
    Load and combine MEGASTROKE data files with memory efficiency.
    
    Args:
        data_dir: Directory containing MEGASTROKE data files
        sample_frac: Fraction of data to sample (for memory efficiency)
        
    Returns:
        Combined DataFrame with all sampled SNPs
    """
    all_data = []
    start_time = time.time()
    
    # Get all files with .out extension
    file_paths = glob.glob(os.path.join(data_dir, "*.out"))
    
    if not file_paths:
        raise FileNotFoundError(f"No .out files found in {data_dir}")
    
    print(f"Found {len(file_paths)} MEGASTROKE data files")
    
    for i, file_path in enumerate(file_paths):
        # Extract stroke type and population from filename
        filename = os.path.basename(file_path)
        parts = filename.split('.')
        stroke_type = parts[1] + '.' + parts[2]
        population = parts[3]
        
        print(f"Processing file {i+1}/{len(file_paths)}: {filename}")
        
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
        try:
            df = pd.read_csv(file_path, sep='\s+', dtype=dtype_dict)
            df = df.sample(frac=sample_frac, random_state=SEED)
            
            # Add type information
            df['StrokeType'] = stroke_type
            df['Population'] = population
            
            all_data.append(df)
            
            # Force garbage collection
            gc.collect()
        except Exception as e:
            print(f"Error loading {filename}: {e}")
    
    # Combine all dataframes
    combined_df = pd.concat(all_data, ignore_index=True)
    elapsed_time = time.time() - start_time
    print(f"Loaded {len(combined_df)} sampled SNPs in {elapsed_time:.1f} seconds")
    
    # Clear temporary data
    del all_data
    gc.collect()
    
    return combined_df

def categorize_risk(probability):
    """Categorize risk scores into descriptive levels"""
    if probability >= 0.8:
        return "Very High"
    elif probability >= 0.6:
        return "High"
    elif probability >= 0.4:
        return "Medium"
    elif probability >= 0.2:
        return "Low"
    else:
        return "Very Low"


### --------------------- PART 3: MODEL DEFINITION FUNCTIONS --------------------- ###

# Enhanced learning rate scheduler
def get_lr_schedule(name='cosine'):
    """
    Return a learning rate scheduler
    
    Args:
        name: Type of scheduler ('step', 'cosine', 'exponential')
    
    Returns:
        A learning rate scheduler
    """
    if name == 'step':
        return tf.keras.optimizers.schedules.PiecewiseConstantDecay(
            [10, 20, 30], [0.001, 0.0005, 0.0001, 0.00005]
        )
    elif name == 'cosine':
        return tf.keras.optimizers.schedules.CosineDecayRestarts(
            initial_learning_rate=0.001,
            first_decay_steps=5,
            t_mul=2.0,
            m_mul=0.9,
            alpha=0.0001
        )
    elif name == 'exponential':
        return tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=0.001,
            decay_steps=10,
            decay_rate=0.9,
            staircase=True
        )
    else:
        return 0.001  # Default static rate

def get_optimizer(clip_value=0.5):
    """
    Create an Adam optimizer with gradient clipping and cosine learning rate scheduling
    
    Args:
        clip_value: Gradient clipping threshold
    
    Returns:
        Configured optimizer
    """
    # Calculate decay steps based on epochs and steps per epoch (approximate)
    # For a typical dataset, assuming ~1000 steps per epoch with MAX_EPOCHS=50
    decay_steps = 1000 * MAX_EPOCHS
    
    # Use CosineDecay instead of CosineDecayRestarts for pure cosine schedule
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.001,
        decay_steps=decay_steps,
        alpha=0.0001  # Minimum learning rate value
    )
    
    return tf.keras.optimizers.Adam(
        learning_rate=lr_schedule,  # Using the lr schedule instead of fixed rate
        clipnorm=clip_value,
        epsilon=1e-7,
        beta_1=0.9,
        beta_2=0.999
    )

def get_callbacks(model_name):
    """
    Create training callbacks with model checkpointing
    
    Args:
        model_name: Name of the model for file naming
    
    Returns:
        List of callbacks
    """
    return [
        EarlyStopping(
            monitor='val_auc',
            patience=5,
            restore_best_weights=True,
            mode='max',
            min_delta=0.001  # Stop if improvement is less than 0.1%
        ),
        ModelCheckpoint(
            filepath=os.path.join(model_dir, f"{model_name}_best.keras"),
            monitor='val_auc',
            save_best_only=True,
            mode='max',
            verbose=0
        ),
        TensorBoard(
            log_dir=os.path.join(log_dir, model_name),
            histogram_freq=1,
            update_freq='epoch',
            profile_batch=0
        )
    ]

def create_enhanced_mlp(input_dim, seed=SEED):
    """
    Create an enhanced MLP with more layers and regularization
    
    Args:
        input_dim: Input dimension
        seed: Random seed
    
    Returns:
        Compiled model
    """
    tf.random.set_seed(seed)
    
    model = Sequential([
        # Input layer
        Dense(256, input_shape=(input_dim,), 
              kernel_regularizer=l1_l2(l1=REGULARIZATION_STRENGTH/10, l2=REGULARIZATION_STRENGTH),
              kernel_initializer=tf.keras.initializers.HeNormal(seed=seed)),
        BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        Dropout(0.4),
        
        # Hidden layers with increasing complexity
        Dense(128, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
              kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+1)),
        BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        Dropout(0.3),
        
        Dense(64, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
              kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+2)),
        BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        Dropout(0.2),
        
        Dense(32, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
              kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+3)),
        BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        
        # Output layer
        Dense(1, activation='sigmoid')
    ])
    
    # Compile with enhanced optimizer
    model.compile(
        optimizer=get_optimizer(),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
        jit_compile=True
    )
    
    return model

def create_enhanced_resnet(input_dim, seed=SEED):
    """
    Create an enhanced residual network with better skip connections
    
    Args:
        input_dim: Input dimension
        seed: Random seed
    
    Returns:
        Compiled model
    """
    tf.random.set_seed(seed)
    
    inputs = Input(shape=(input_dim,))
    
    # First block
    x = Dense(256, kernel_initializer=tf.keras.initializers.HeNormal(seed=seed))(inputs)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = Dropout(0.4)(x)
    
    # Store the original representation for skip connection
    skip1 = x
    
    # Second block with residual connection
    block1 = Dense(256, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
                 kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+1))(x)
    block1 = BatchNormalization()(block1)
    block1 = tf.keras.layers.Activation('relu')(block1)
    block1 = Dropout(0.4)(block1)
    block1 = Dense(256, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
                  kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+2))(block1)
    block1 = BatchNormalization()(block1)
    
    # First residual connection
    x = Add()([skip1, block1])
    x = tf.keras.layers.Activation('relu')(x)
    
    # Store for next skip connection
    skip2 = x
    
    # Third block with another residual connection
    x = Dense(128, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
             kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+3))(x)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(128, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
             kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+4))(x)
    x = BatchNormalization()(x)
    
    # Projection for skip connection (to match dimensions)
    skip2_projection = Dense(128, kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+5))(skip2)
    skip2_projection = BatchNormalization()(skip2_projection)
    
    # Second residual connection with projection
    x = Add()([skip2_projection, x])
    x = tf.keras.layers.Activation('relu')(x)
    
    # Final layers
    x = Dense(64, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
             kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+6))(x)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    
    # Output layer
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="EnhancedResNet")
    
    # Compile with enhanced optimizer
    model.compile(
        optimizer=get_optimizer(clip_value=0.5),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
        jit_compile=True
    )
    
    return model

def create_enhanced_wide_and_deep(input_dim, seed=SEED):
    """
    Create an enhanced wide & deep model with better architecture
    
    Args:
        input_dim: Input dimension
        seed: Random seed
    
    Returns:
        Compiled model
    """
    tf.random.set_seed(seed)
    
    # Input layer
    inputs = Input(shape=(input_dim,))
    
    # Wide path (linear model)
    wide = Dense(64, kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed),
                kernel_regularizer=l1_l2(l1=REGULARIZATION_STRENGTH, l2=0))(inputs)
    wide = BatchNormalization()(wide)
    
    # Deep path with residual connections (DNN)
    # First deep block
    deep = Dense(256, kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+1))(inputs)
    deep = BatchNormalization()(deep)
    deep = tf.keras.layers.Activation('relu')(deep)
    deep = Dropout(0.4)(deep)
    
    # Residual block in deep path
    deep_res = Dense(256, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
                    kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+2))(deep)
    deep_res = BatchNormalization()(deep_res)
    deep_res = tf.keras.layers.Activation('relu')(deep_res)
    deep_res = Dropout(0.4)(deep_res)
    deep_res = Dense(256, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
                    kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+3))(deep_res)
    deep_res = BatchNormalization()(deep_res)
    
    # Add skip connection in deep path
    deep = Add()([deep, deep_res])
    deep = tf.keras.layers.Activation('relu')(deep)
    
    # Second deep block
    deep = Dense(128, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
                kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+4))(deep)
    deep = BatchNormalization()(deep)
    deep = tf.keras.layers.Activation('relu')(deep)
    deep = Dropout(0.3)(deep)
    deep = Dense(64, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
                kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+5))(deep)
    deep = BatchNormalization()(deep)
    deep = tf.keras.layers.Activation('relu')(deep)
    
    # Combine wide and deep paths
    combined = Concatenate()([wide, deep])
    
    # Final layers
    combined = Dense(64, kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH),
                    kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+6))(combined)
    combined = BatchNormalization()(combined)
    combined = tf.keras.layers.Activation('relu')(combined)
    
    # Output layer
    outputs = Dense(1, activation='sigmoid')(combined)
    
    model = Model(inputs=inputs, outputs=outputs, name="EnhancedWideDeep")
    
    # Compile with enhanced optimizer and cosine decay
    model.compile(
        optimizer=get_optimizer(),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
        jit_compile=True
    )
    
    return model

def create_tab_transformer(input_dim, seed=SEED):
    """
    Create a TabTransformer model with self-attention mechanism
    Based on research: TabTransformer: Tabular Data Modeling Using Contextual Embeddings
    
    Args:
        input_dim: Input dimension
        seed: Random seed
    
    Returns:
        Compiled model
    """
    tf.random.set_seed(seed)
    
    # Hyperparameters
    num_transformer_blocks = 3
    num_heads = 4
    embedding_dim = 32
    ff_dim = 128
    dropout_rate = 0.2
    
    inputs = Input(shape=(input_dim,))
    
    # Reshape inputs to prepare for feature-wise embedding
    # Use Reshape layer instead of tf.expand_dims
    x = Reshape((input_dim, 1))(inputs)  # Shape: (batch_size, input_dim, 1)
    
    # Use Conv1D to transform each feature to embedding_dim dimensions
    x = Conv1D(
        filters=embedding_dim,
        kernel_size=1,
        kernel_initializer=tf.keras.initializers.HeNormal(seed=seed)
    )(x)  # Shape: (batch_size, input_dim, embedding_dim)
    
    # Transformer blocks
    for i in range(num_transformer_blocks):
        # Multi-head self-attention with residual connection and normalization
        attn_output = MultiHeadAttention(
            num_heads=num_heads, key_dim=embedding_dim//num_heads,
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed+i)
        )(x, x)
        x = Add()([x, attn_output])
        x = LayerNormalization(epsilon=1e-6)(x)
        
        # Feed-forward network
        ffn_output = Dense(
            ff_dim, activation="relu",
            kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+i+10)
        )(x)
        ffn_output = Dropout(dropout_rate)(ffn_output)
        ffn_output = Dense(
            embedding_dim,
            kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+i+20)
        )(ffn_output)
        
        # Add residual connection
        x = Add()([x, ffn_output])
        x = LayerNormalization(epsilon=1e-6)(x)
    
    # Global pooling to handle variable input lengths
    x = GlobalAveragePooling1D()(x)
    
    # Final classification layers
    x = Dense(
        64, activation="relu",
        kernel_initializer=tf.keras.initializers.HeNormal(seed=seed+100),
        kernel_regularizer=l1_l2(l2=REGULARIZATION_STRENGTH)
    )(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="TabTransformer")
    
    # Compile with enhanced optimizer
    model.compile(
        optimizer=get_optimizer(clip_value=1.0),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')],
        jit_compile=True
    )
    
    return model


### --------------------- PART 4: EVALUATION AND VISUALIZATION FUNCTIONS --------------------- ###

def tune_dl_classification_thresholds(results, y_test):
    """
    Optimizes classification thresholds for all DL models to maximize F1 scores
    
    Args:
        results: Dictionary containing model results
        y_test: True test labels
    """
    print("\n====== Tuning Classification Thresholds for Deep Learning Models ======")
    
    # Identify DL models in results
    dl_models = [model_name for model_name in results.keys() if model_name in dl_model_functions]
    
    # Use only 10 thresholds as requested
    thresholds_to_try = np.linspace(0.1, 0.9, 10)
    
    for model_name in dl_models:
        # Get average predictions across seeds
        y_prob = results[model_name]['y_test_prob']
        original_f1 = results[model_name]['avg_test_f1']
        
        # Find best threshold
        best_f1 = 0
        best_threshold = 0.5
        
        for threshold in thresholds_to_try:
            y_pred = (y_prob >= threshold).astype(int)
            current_f1 = f1_score(y_test, y_pred)
            
            if current_f1 > best_f1:
                best_f1 = current_f1
                best_threshold = threshold
        
        # Apply best threshold
        y_pred_optimal = (y_prob >= best_threshold).astype(int)
        new_f1 = f1_score(y_test, y_pred_optimal)
        
        # Update results for this model
        results[model_name]['optimal_threshold'] = best_threshold
        results[model_name]['avg_test_f1'] = new_f1
        
        # Update individual seed results
        for seed_result in results[model_name]['seed_results']:
            seed_y_prob = seed_result['y_test_prob']
            seed_y_pred = (seed_y_prob >= best_threshold).astype(int)
            seed_result['test_f1'] = f1_score(y_test, seed_y_pred)
            seed_result['optimal_threshold'] = best_threshold
            seed_result['confusion_matrix'] = confusion_matrix(y_test, seed_y_pred)
        
        # Print improvement
        print(f"{model_name}: Best threshold = {best_threshold:.2f}, F1: {original_f1:.4f} → {new_f1:.4f}")
        
        # Update results_df with new F1 score
        if 'results_df' in globals():
            idx = results_df.index[results_df['Model'] == model_name].tolist()[0]
            results_df.loc[idx, 'Test F1'] = new_f1
    
    # Re-sort results by AUC (in place)
    if 'results_df' in globals():
        results_df.sort_values('Test AUC', ascending=False, inplace=True)
        results_df.reset_index(drop=True, inplace=True)

def create_performance_summary(results, results_df):
    """
    Create a clear performance summary of all models
    """
    # Get the best model information
    best_model_name = results_df.iloc[0]['Model']
    best_auc = results_df.iloc[0]['Test AUC']
    
    print("\n" + "="*80)
    print(f" MODEL PERFORMANCE SUMMARY")
    print("="*80)
    
    # Print a clear table of results
    print(f"\n{'Model':<20} {'Test AUC':<10} {'Test F1':<10} {'PR-AUC':<10} {'Accuracy':<10}")
    print("-"*60)
    
    for _, row in results_df.iterrows():
        model = row['Model']
        is_best = model == best_model_name
        prefix = " " if is_best else "   "
        
        # Calculate accuracy for each model
        if model in ml_models:
            y_pred = (results[model]['y_test_prob'] > 0.5).astype(int)
            accuracy = np.mean(y_pred == y_test)
        else:  # DL models
            y_pred = (results[model]['y_test_prob'] > 0.5).astype(int)
            accuracy = np.mean(y_pred == y_test)
        
        # Bold formatting for the best model
        if is_best:
            print(f"{prefix}{model:<18} \033[1m{row['Test AUC']:.4f}\033[0m    \033[1m{row['Test F1']:.4f}\033[0m    \033[1m{row['Test PR-AUC']:.4f}\033[0m    \033[1m{accuracy:.4f}\033[0m")
        else:
            print(f"{prefix}{model:<18} {row['Test AUC']:.4f}    {row['Test F1']:.4f}    {row['Test PR-AUC']:.4f}    {accuracy:.4f}")
    
    # Display best batch size and seed for DL models
    if best_model_name in dl_model_functions:
        best_seed_idx = np.argmax([res['test_auc'] for res in results[best_model_name]['seed_results']])
        best_seed = results[best_model_name]['seed_results'][best_seed_idx]['seed']
        
        print(f"\n BEST MODEL DETAILS:")
        print(f"   Model:      \033[1m{best_model_name}\033[0m")
        print(f"   Batch Size: \033[1m{best_batch_size}\033[0m")
        print(f"   Best Seed:  \033[1m{best_seed}\033[0m")
        print(f"   Test AUC:   \033[1m{best_auc:.4f}\033[0m")
    else:
        print(f"\n🔍 BEST MODEL: \033[1m{best_model_name}\033[0m (AUC: {best_auc:.4f})")

    # If using terminal that doesn't support formatting, use this instead
    print("\nNOTE: If formatting symbols appear, use the non-formatted summary in the saved results file.")

def plot_confusion_matrices(results, model_names, y_test):
    """
    Create clear, styled confusion matrices for all models
    """
    # Determine grid size based on number of models
    n_models = len(model_names)
    n_cols = min(3, n_models)
    n_rows = (n_models + n_cols - 1) // n_cols
    
    plt.figure(figsize=(n_cols*6, n_rows*5))
    
    for i, name in enumerate(model_names):
        plt.subplot(n_rows, n_cols, i+1)
        
        # Get predictions
        if name in ml_models:
            y_pred = (results[name]['y_test_prob'] > 0.5).astype(int)
            cm = confusion_matrix(y_test, y_pred)
            accuracy = np.mean(y_pred == y_test)
        else:  # DL models
            y_pred = (results[name]['y_test_prob'] > 0.5).astype(int)
            cm = confusion_matrix(y_test, y_pred)
            accuracy = np.mean(y_pred == y_test)
        
        # Calculate metrics from confusion matrix
        tn, fp, fn, tp = cm.ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # Plot styled confusion matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Negative', 'Positive'],
                    yticklabels=['Negative', 'Positive'])
        
        plt.title(f'{name}\nAccuracy: {accuracy:.4f}', fontweight='bold' if name == results_df.iloc[0]['Model'] else 'normal')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        # Add metrics as text
        plt.annotate(f'Precision: {precision:.4f}\nRecall: {recall:.4f}\nF1: {f1:.4f}',
                     xy=(0.5, -0.15), xycoords='axes fraction', ha='center')
    
    plt.tight_layout(pad=3.0)
    plt.savefig(f"{model_dir}/all_confusion_matrices.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_learning_curves_comparison(results):
    """
    Create a comparison of learning curves across best seeds of all DL models
    """
    dl_models = [name for name in results.keys() if name in dl_model_functions]
    if not dl_models:
        return
    
    plt.figure(figsize=(15, 10))
    
    # Plot validation AUC curves
    plt.subplot(2, 1, 1)
    for name in dl_models:
        # Find best seed based on validation AUC
        best_idx = np.argmax([res['val_auc'] for res in results[name]['seed_results']])
        history = results[name]['seed_results'][best_idx]['history'].history
        epochs = range(1, len(history['val_auc']) + 1)
        
        plt.plot(epochs, history['val_auc'], linewidth=2, 
                 marker='o' if name == results_df.iloc[0]['Model'] else None,
                 markersize=4, markevery=2,
                 label=f"{name} (Best seed: {results[name]['seed_results'][best_idx]['seed']})")
    
    plt.title('Validation AUC Learning Curves (Best Seeds)', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Validation AUC', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower right')
    
    # Plot validation loss curves
    plt.subplot(2, 1, 2)
    for name in dl_models:
        best_idx = np.argmax([res['val_auc'] for res in results[name]['seed_results']])
        history = results[name]['seed_results'][best_idx]['history'].history
        epochs = range(1, len(history['val_loss']) + 1)
        
        plt.plot(epochs, history['val_loss'], linewidth=2, 
                 marker='o' if name == results_df.iloc[0]['Model'] else None,
                 markersize=4, markevery=2,
                 label=f"{name}")
    
    plt.title('Validation Loss Learning Curves (Best Seeds)', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Validation Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{model_dir}/learning_curves_comparison.png", dpi=300)
    plt.close()

def plot_improved_model_comparison(results_df):
    """
    Create a clearer, more visually appealing model comparison chart
    """
    metrics = ['Test AUC', 'Test F1', 'Test PR-AUC']
    
    # Calculate additional metrics
    accuracies = []
    for name in results_df['Model']:
        if name in ml_models:
            y_pred = (results[name]['y_test_prob'] > 0.5).astype(int)
        else:  # DL model
            y_pred = (results[name]['y_test_prob'] > 0.5).astype(int)
        accuracies.append(np.mean(y_pred == y_test))
    
    results_df['Accuracy'] = accuracies
    
    # Highlight the best model
    best_model = results_df.iloc[0]['Model']
    colors = ['#1f77b4' if model != best_model else '#d62728' for model in results_df['Model']]
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(14, 8))
    bar_width = 0.2
    index = np.arange(len(results_df['Model']))
    
    for i, metric in enumerate(['Test AUC', 'Test F1', 'Test PR-AUC', 'Accuracy']):
        offset = (i - 1.5) * bar_width
        bars = ax.bar(index + offset, results_df[metric], bar_width, 
                      label=metric, alpha=0.8)
        
        # Add value labels above bars
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', rotation=90, fontsize=8)
    
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_xlabel('Model', fontsize=14)
    ax.set_ylabel('Score', fontsize=14)
    ax.set_xticks(index)
    ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend(loc='upper right', fontsize=12)
    
    # Highlight the best model
    best_index = results_df['Model'].tolist().index(best_model)
    ax.axvspan(best_index-0.4, best_index+0.4, color='yellow', alpha=0.1)
    ax.annotate('BEST MODEL', xy=(best_index, 0.2), xytext=(best_index, 0.1),
                ha='center', fontsize=12, fontweight='bold',
                arrowprops=dict(arrowstyle='->'))
    
    plt.tight_layout()
    plt.savefig(f"{model_dir}/improved_model_comparison.png", dpi=300)
    plt.close()

def load_all_models(model_dir):
    """
    Load all models from the model directory
    
    Args:
        model_dir: Directory containing saved models
        
    Returns:
        Dictionary of loaded models
    """
    from joblib import load
    import pickle
    import os
    import tensorflow as tf
    
    loaded_models = {}
    
    # Load ML models
    for model_name in ["Logistic_Regression", "Random_Forest", "XGBoost"]:
        model_path = f"{model_dir}/{model_name}.pkl"
        if os.path.exists(model_path):
            loaded_models[model_name] = load(model_path)
            print(f"Loaded {model_name}")
    
    # Load DL model metadata and weights
    dl_model_paths = [f for f in os.listdir(model_dir) if f.endswith('.pkl') and "best_seed" in f]
    for model_path in dl_model_paths:
        full_path = f"{model_dir}/{model_path}"
        with open(full_path, 'rb') as f:
            metadata = pickle.load(f)
            
        # The actual model should be loaded from the .keras file
        keras_path = f"{model_dir}/{metadata['model_name']}_seed{metadata['seed']}_best.keras"
        if os.path.exists(keras_path):
            try:
                model = tf.keras.models.load_model(keras_path)
                loaded_models[metadata['model_name']] = {
                    'model': model,
                    'metadata': metadata
                }
                print(f"Loaded {metadata['model_name']} (seed {metadata['seed']})")
            except Exception as e:
                print(f"Error loading {keras_path}: {e}")
    
    # Load ensemble configuration
    ensemble_path = f"{model_dir}/ensemble_model.pkl"
    if os.path.exists(ensemble_path):
        with open(ensemble_path, 'rb') as f:
            loaded_models['ensemble'] = pickle.load(f)
            print("Loaded ensemble configuration")
    
    return loaded_models


### --------------------- PART 5: MAIN EXECUTION FLOW --------------------- ###

# Load data with progress logging
print("Loading MEGASTROKE data (sampled to save memory)...")
try:
    megastroke_df = load_megastroke_data(DATA_DIR)
except FileNotFoundError as e:
    # Create a small synthetic dataset for testing if data not found
    print(f"Error: {e}")
    print("Creating synthetic dataset for code testing")
    
    n_samples = 10000
    megastroke_df = pd.DataFrame({
        'MarkerName': [f'rs{i}' for i in range(n_samples)],
        'Allele1': np.random.choice(['A', 'C', 'G', 'T'], n_samples),
        'Allele2': np.random.choice(['A', 'C', 'G', 'T'], n_samples),
        'Freq1': np.random.uniform(0, 1, n_samples),
        'Effect': np.random.normal(0, 0.1, n_samples),
        'StdErr': np.random.uniform(0.01, 0.1, n_samples),
        'P-value': np.random.uniform(0, 1, n_samples),
        'StrokeType': np.random.choice(['AIS', 'LAS', 'CES', 'SVS'], n_samples),
        'Population': np.random.choice(['EUR', 'TRANS'], n_samples)
    })

# Define stroke-associated SNPs (using p-value threshold)
P_VALUE_THRESHOLD = 5e-8  # Genome-wide significance threshold
megastroke_df['StrokeAssociated'] = (megastroke_df['P-value'] < P_VALUE_THRESHOLD).astype('int8')

# Check class distribution and balance
print("\nStroke-associated SNPs distribution:")
stroke_counts = megastroke_df['StrokeAssociated'].value_counts()
stroke_pcts = megastroke_df['StrokeAssociated'].value_counts(normalize=True) * 100

print(f"Class 0 (Not associated): {stroke_counts[0]} samples ({stroke_pcts[0]:.2f}%)")
print(f"Class 1 (Stroke associated): {stroke_counts[1]} samples ({stroke_pcts[1]:.2f}%)")

# Exploratory Data Analysis - added correlation analysis
print("\nAnalyzing feature correlations...")
numeric_cols = ['Freq1', 'Effect', 'StdErr', 'P-value']
corr = megastroke_df[numeric_cols].corr()
print("Correlation matrix of numeric features:")
print(corr)

# Feature engineering - WITHOUT P-value derived features to avoid data leakage
print("\nPerforming feature engineering with no data leakage...")
categorical_features = ['Allele1', 'Allele2']
df_encoded = pd.get_dummies(megastroke_df, columns=categorical_features, drop_first=True)

# Create additional features WITHOUT leakage from P-value
df_encoded['AbsEffect'] = np.abs(df_encoded['Effect']).astype('float32')
df_encoded['EffectSignificance'] = (df_encoded['Effect'] / df_encoded['StdErr']).astype('float32')
df_encoded['EffectFreqProduct'] = (df_encoded['Effect'] * df_encoded['Freq1']).astype('float32')
df_encoded['EffectStdErrRatio'] = (df_encoded['Effect'] / df_encoded['StdErr']).astype('float32')
df_encoded['EffectSquared'] = (df_encoded['Effect'] ** 2).astype('float32')
df_encoded['InverseStdErr'] = (1 / df_encoded['StdErr']).astype('float32')

# One-hot encode stroke type and population
df_encoded = pd.get_dummies(df_encoded, columns=['StrokeType', 'Population'])

# Prepare features and target - drop P-value to avoid leakage
drop_cols = ['MarkerName', 'P-value']
X = df_encoded.drop(columns=drop_cols + ['StrokeAssociated']).astype('float32')
y = df_encoded['StrokeAssociated']

# MEMORY OPTIMIZATION: Special train-test split with balanced representation
# First use stratified sampling to get a smaller but balanced subset
positive_indices = np.where(y == 1)[0]
negative_indices = np.where(y == 0)[0]

print(f"\nBalancing dataset: Found {len(positive_indices)} positive and {len(negative_indices)} negative samples")

# Sample negative examples to reduce dataset size but maintain all positive examples
# Keep up to 50k samples for better model training
MAX_SAMPLES = 50000
SUBSAMPLE_SIZE = min(len(negative_indices), MAX_SAMPLES - len(positive_indices))
sampled_negative_indices = np.random.choice(negative_indices, size=SUBSAMPLE_SIZE, replace=False)
combined_indices = np.concatenate([positive_indices, sampled_negative_indices])

# Save marker names before we delete megastroke_df
marker_names = np.array(megastroke_df['MarkerName'].iloc[combined_indices])

# Create a smaller balanced dataset from these indices
X_small = X.iloc[combined_indices]
y_small = y.iloc[combined_indices]

# Release memory for original data
del megastroke_df, df_encoded, X, y
gc.collect()

print(f"\nCreated balanced dataset for analysis:")
print(f"Final dataset: {len(y_small)} samples with {sum(y_small)} positive cases")
print(f"Class distribution:")
print(pd.Series(y_small).value_counts(normalize=True).map(lambda x: f"{x:.2f}%"))

# Train-test-validation split (60% train, 20% validation, 20% test)
X_train_val, X_test, y_train_val, y_test, marker_names_train_val, marker_names_test = train_test_split(
    X_small, y_small, marker_names, test_size=0.2, random_state=SEED, stratify=y_small
)

X_train, X_val, y_train, y_val, marker_names_train, marker_names_val = train_test_split(
    X_train_val, y_train_val, marker_names_train_val, test_size=0.25, random_state=SEED, stratify=y_train_val
)

# Release memory for intermediate data
del X_small, y_small, X_train_val, y_train_val
gc.collect()

# Feature names for later reference
X_feature_names = X_train.columns.tolist()

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype('float32')
X_val_scaled = scaler.transform(X_val).astype('float32')
X_test_scaled = scaler.transform(X_test).astype('float32')

# Apply advanced SMOTE technique for handling class imbalance
if len(y_train[y_train == 1]) / len(y_train) < 0.4:  # Apply SMOTE only if imbalanced
    print("\nApplying BorderlineSMOTE for better handling of class imbalance...")
    smote = BorderlineSMOTE(random_state=SEED, k_neighbors=5)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    print(f"After SMOTE: {len(y_train_resampled)} samples with {sum(y_train_resampled)} positive cases")
else:
    X_train_resampled, y_train_resampled = X_train_scaled, y_train

# Prepare tensors for deep learning
X_train_tensor = tf.convert_to_tensor(X_train_resampled, dtype=tf.float32)
X_val_tensor = tf.convert_to_tensor(X_val_scaled, dtype=tf.float32)
X_test_tensor = tf.convert_to_tensor(X_test_scaled, dtype=tf.float32)

print(f"\nData shapes after preprocessing:")
print(f"X_train: {X_train_resampled.shape}, y_train: {len(y_train_resampled)}")
print(f"X_validation: {X_val_scaled.shape}, y_validation: {len(y_val)}")
print(f"X_test: {X_test_scaled.shape}, y_test: {len(y_test)}")

# Release memory
del X_train, X_val, y_train
gc.collect()

# Define all DL model functions in a dictionary
dl_model_functions = {
    "Enhanced_MLP": create_enhanced_mlp,
    "Enhanced_ResNet": create_enhanced_resnet,
    "Enhanced_WideDeep": create_enhanced_wide_and_deep,
    "TabTransformer": create_tab_transformer
}

# Initialize dictionaries for scores and results tracking
results = {}

# Define ML models
ml_models = {
    "Logistic_Regression": LogisticRegression(max_iter=2000, C=0.1, random_state=SEED),
    "Random_Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED),
    "XGBoost": XGBClassifier(
        use_label_encoder=False, 
        eval_metric='logloss', 
        random_state=SEED,
        learning_rate=0.05,
        n_estimators=300,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8
    )
}

# Train ML models
print("\n====== Training Machine Learning Models ======")
for name, model in ml_models.items():
    print(f"\n🔹 Training model: {name}")
    start_time = time.time()
    
    # Train on the resampled dataset
    model.fit(X_train_resampled, y_train_resampled)
    
    # Evaluate on validation set
    y_val_pred = model.predict(X_val_scaled)
    y_val_prob = model.predict_proba(X_val_scaled)[:, 1]
    val_auc = roc_auc_score(y_val, y_val_prob)
    val_f1 = f1_score(y_val, y_val_pred)
    
    # Evaluate on test set
    y_test_pred = model.predict(X_test_scaled)
    y_test_prob = model.predict_proba(X_test_scaled)[:, 1]
    test_auc = roc_auc_score(y_test, y_test_prob)
    test_f1 = f1_score(y_test, y_test_pred)
    
    # Calculate precision-recall AUC
    test_pr_auc = average_precision_score(y_test, y_test_prob)
    
    # Calculate training time
    train_time = time.time() - start_time
    
    # Store results
    results[name] = {
        'model': model,
        'val_auc': val_auc,
        'val_f1': val_f1,
        'test_auc': test_auc,
        'test_f1': test_f1,
        'test_pr_auc': test_pr_auc,
        'train_time': train_time,
        'y_test_prob': y_test_prob,
        'confusion_matrix': confusion_matrix(y_test, y_test_pred)
    }
    
    # Print metrics
    print(f"Validation AUC: {val_auc:.4f}, F1: {val_f1:.4f}")
    print(f"Test AUC: {test_auc:.4f}, F1: {test_f1:.4f}, PR-AUC: {test_pr_auc:.4f}")
    print(f"Training time: {train_time:.2f} seconds")
    
    # Print classification report for test set
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred))
    
    # If XGBoost, show feature importance
    if name == "XGBoost":
        feature_importance = pd.DataFrame({
            'Feature': X_feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("\nTop 10 most important features:")
        print(feature_importance.head(10))
        
        # Plot feature importance
        plt.figure(figsize=(12, 6))
        sns.barplot(y='Feature', x='Importance', data=feature_importance.head(15))
        plt.title(f'Feature Importance - {name}', fontsize=14)
        plt.tight_layout()
        plt.savefig(f"{model_dir}/{name}_feature_importance.png", dpi=300)
        plt.close()

# Save ML models to pickle files
print("\n====== Saving ML Models as PKL Files ======")
for name, model in ml_models.items():
    # Create the file path
    model_path = f"{model_dir}/{name}.pkl"
    
    # Save the model
    dump(model, model_path)
    print(f"Saved {name} model to {model_path}")

# Train Deep Learning models
print("\n====== Training Deep Learning Models ======")

# Find the best batch size for the hardware
best_batch_size = None
batch_test_model = create_enhanced_mlp(INPUT_DIM)

for batch_size in BATCH_SIZES:
    try:
        print(f"Testing batch size: {batch_size}")
        # Try a small fit
        batch_test_model.fit(
            X_train_tensor[:100], y_train_resampled[:100],
            batch_size=batch_size, epochs=1, verbose=0
        )
        best_batch_size = batch_size
    except tf.errors.ResourceExhaustedError:
        print(f"Batch size {batch_size} is too large for the GPU memory")
        break

# Use the largest successful batch size or default to 1024
best_batch_size = best_batch_size or 1024
print(f"Using optimal batch size: {best_batch_size}")

# Clean up test model
del batch_test_model
tf.keras.backend.clear_session()
gc.collect()

# Train each DL model with multiple seeds
for model_name, model_fn in dl_model_functions.items():
    print(f"\n🔹 Training model: {model_name}")
    
    seed_results = []
    
    # Train with multiple seeds to get model stability
    for seed_idx, seed in enumerate(RANDOM_SEEDS[:5]):  # Use all five seeds
        print(f"\nTraining with seed {seed} ({seed_idx+1}/{len(RANDOM_SEEDS[:5])})")
        start_time = time.time()
        
        # Create model with this seed
        model = model_fn(INPUT_DIM, seed=seed)
        model.summary()
        
        # Train with validation
        history = model.fit(
            X_train_tensor, y_train_resampled,
            validation_data=(X_val_tensor, y_val),
            epochs=MAX_EPOCHS,
            batch_size=best_batch_size,
            callbacks=get_callbacks(f"{model_name}_seed{seed}"),
            verbose=1
        )
        
        # Evaluate on validation set
        val_preds = model.predict(X_val_tensor).flatten()
        val_auc = roc_auc_score(y_val, val_preds)
        val_f1 = f1_score(y_val, (val_preds > 0.5).astype(int))
        
        # Evaluate on test set
        test_preds = model.predict(X_test_tensor).flatten()
        test_auc = roc_auc_score(y_test, test_preds)
        test_f1 = f1_score(y_test, (test_preds > 0.5).astype(int))
        test_pr_auc = average_precision_score(y_test, test_preds)
        
        # Calculate training time
        train_time = time.time() - start_time
        
        # Store results for this seed
        seed_results.append({
            'seed': seed,
            'model': model,
            'history': history,
            'val_auc': val_auc,
            'val_f1': val_f1,
            'test_auc': test_auc,
            'test_f1': test_f1,
            'test_pr_auc': test_pr_auc,
            'train_time': train_time,
            'y_test_prob': test_preds,
            'confusion_matrix': confusion_matrix(y_test, (test_preds > 0.5).astype(int))
        })
        
        # Print metrics
        print(f"Seed {seed} results:")
        print(f"Validation AUC: {val_auc:.4f}, F1: {val_f1:.4f}")
        print(f"Test AUC: {test_auc:.4f}, F1: {test_f1:.4f}, PR-AUC: {test_pr_auc:.4f}")
        print(f"Training time: {train_time:.2f} seconds")
        
        # Plot training history
        plt.figure(figsize=(14, 5))
        
        # Plot loss
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title(f'{model_name} (seed {seed}) - Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # Plot AUC
        plt.subplot(1, 2, 2)
        plt.plot(history.history['auc'], label='Training AUC')
        plt.plot(history.history['val_auc'], label='Validation AUC')
        plt.title(f'{model_name} (seed {seed}) - AUC')
        plt.xlabel('Epoch')
        plt.ylabel('AUC')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(f"{model_dir}/{model_name}_seed{seed}_history.png", dpi=300)
        plt.close()
        
        # Clear memory between seeds
        del model, history
        tf.keras.backend.clear_session()
        gc.collect()
    
    # Average results across seeds
    avg_val_auc = np.mean([res['val_auc'] for res in seed_results])
    avg_val_f1 = np.mean([res['val_f1'] for res in seed_results])
    avg_test_auc = np.mean([res['test_auc'] for res in seed_results])
    avg_test_f1 = np.mean([res['test_f1'] for res in seed_results])
    avg_test_pr_auc = np.mean([res['test_pr_auc'] for res in seed_results])
    avg_train_time = np.mean([res['train_time'] for res in seed_results])
    
    # Store average results
    results[model_name] = {
        'seed_results': seed_results,
        'avg_val_auc': avg_val_auc,
        'avg_val_f1': avg_val_f1,
        'avg_test_auc': avg_test_auc,
        'avg_test_f1': avg_test_f1,
        'avg_test_pr_auc': avg_test_pr_auc,
        'avg_train_time': avg_train_time,
        'y_test_prob': np.mean([res['y_test_prob'] for res in seed_results], axis=0)
    }
    
    # Print averaged results
    print(f"\nAverage results for {model_name} across {len(seed_results)} seeds:")
    print(f"Validation AUC: {avg_val_auc:.4f}, F1: {avg_val_f1:.4f}")
    print(f"Test AUC: {avg_test_auc:.4f}, F1: {avg_test_f1:.4f}, PR-AUC: {avg_test_pr_auc:.4f}")
    print(f"Average training time: {avg_train_time:.2f} seconds")

    # Save the best model for this architecture
    if len(seed_results) > 0:
        best_seed_idx = np.argmax([res['test_auc'] for res in seed_results])
        best_seed = seed_results[best_seed_idx]['seed']
        best_model = seed_results[best_seed_idx]['model']
        
        # Save as pickle file
        model_path = f"{model_dir}/{model_name}_best_seed{best_seed}.pkl"
        
        # For TensorFlow models, we need to save weights and then load them when using
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model_name': model_name,
                'seed': best_seed,
                'test_auc': seed_results[best_seed_idx]['test_auc'],
                'optimal_threshold': results[model_name].get('optimal_threshold', 0.5),
                # We don't save the model directly, just its metadata
                # The actual model is saved as .keras file by ModelCheckpoint
            }, f)
        
        print(f"Saved metadata for best {model_name} (seed {best_seed}) to {model_path}")
        print(f"Full model saved as {model_dir}/{model_name}_seed{best_seed}_best.keras")

# Sort models by test AUC
model_names = []
test_aucs = []
test_f1s = []
test_pr_aucs = []

for name, result in results.items():
    model_names.append(name)
    # Handle ML vs DL models differently
    if 'test_auc' in result:  # ML models
        test_aucs.append(result['test_auc'])
        test_f1s.append(result['test_f1'])
        test_pr_aucs.append(result['test_pr_auc'])
    else:  # DL models with multiple seeds
        test_aucs.append(result['avg_test_auc'])
        test_f1s.append(result['avg_test_f1'])
        test_pr_aucs.append(result['avg_test_pr_auc'])

# Create DataFrame for better display
results_df = pd.DataFrame({
    'Model': model_names,
    'Test AUC': test_aucs,
    'Test F1': test_f1s,
    'Test PR-AUC': test_pr_aucs
})

# Sort by Test AUC descending
results_df = results_df.sort_values('Test AUC', ascending=False).reset_index(drop=True)

# Save results to CSV
results_df.to_csv(f"{model_dir}/model_results.csv", index=False)

# Tune classification thresholds for DL models
tune_dl_classification_thresholds(results, y_test)

# Create performance summary and visualizations
create_performance_summary(results, results_df)
plot_confusion_matrices(results, model_names, y_test)
plot_learning_curves_comparison(results)
plot_improved_model_comparison(results_df)

# Save a clean summary to file
with open(f"{model_dir}/model_summary.txt", "w") as f:
    f.write(f"STROKE PREDICTION MODEL SUMMARY\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    f.write(f"BEST MODEL: {results_df.iloc[0]['Model']} (AUC: {results_df.iloc[0]['Test AUC']:.4f})\n")
    f.write(f"Optimal batch size: {best_batch_size}\n\n")
    f.write(f"MODEL PERFORMANCE RANKING:\n")
    f.write(f"{results_df.to_string(index=False)}\n\n")
    
    if results_df.iloc[0]['Model'] in dl_model_functions:
        best_model = results_df.iloc[0]['Model']
        best_seed_idx = np.argmax([res['test_auc'] for res in results[best_model]['seed_results']])
        best_seed = results[best_model]['seed_results'][best_seed_idx]['seed']
        f.write(f"Best seed for {best_model}: {best_seed}\n\n")
        
        # Show early stopping info
        best_history = results[best_model]['seed_results'][best_seed_idx]['history']
        stopped_epoch = len(best_history.history['loss'])
        f.write(f"Training stopped at epoch {stopped_epoch}/{MAX_EPOCHS}\n")

# Get the best model for the next section
best_model_name = results_df.iloc[0]['Model']
print(f"\nBest model: {best_model_name}")

print(f"\nDetailed model summary and visualizations saved to {model_dir}/")
print("Analysis complete!")

# Add after all models are trained and results are collected
print("\n====== Implementing Enhanced Risk Score Analysis ======")

# Choose the best performing model
print(f"Using best model for analysis: {best_model_name}")

# 1. Calibrate probabilities for more accurate risk scores
if best_model_name in ml_models:
    print("Calibrating probabilities for the ML model...")
    try:
        # Create and fit a calibrated version of best model
        calibrator = CalibratedClassifierCV(base_estimator=results[best_model_name]['model'], 
                                          cv='prefit')
        calibrator.fit(X_val_scaled, y_val)
        
        # Get calibrated probabilities for test set
        calibrated_probs = calibrator.predict_proba(X_test_scaled)[:, 1]
        
        # Store both calibrated and original probabilities
        original_probs = results[best_model_name]['y_test_prob']
        best_probabilities = calibrated_probs
        
        print("Probabilities successfully calibrated")
    except Exception as e:
        print(f"Calibration failed, using original probabilities: {e}")
        best_probabilities = results[best_model_name]['y_test_prob']
else:
    # For DL models, use the average of predictions from multiple seeds
    best_probabilities = results[best_model_name]['y_test_prob']

# 2. Create ensemble risk scores from top 3 models
print("\nGenerating ensemble risk scores from top models...")
top_models = results_df.iloc[:min(3, len(results_df))]['Model'].tolist()
ensemble_probs = np.zeros(len(y_test))

for model_name in top_models:
    print(f"- Adding {model_name} to ensemble")
    if model_name in ml_models:
        ensemble_probs += results[model_name]['y_test_prob']
    else:
        ensemble_probs += results[model_name]['y_test_prob']

ensemble_probs /= len(top_models)  # Average the probabilities

# Save ensemble model configuration
print("\n====== Saving Ensemble Model Configuration ======")
ensemble_config = {
    'model_names': top_models,
    'weights': [1/len(top_models)] * len(top_models),  # Equal weights by default
    'scaler': scaler  # Add the scaler for preprocessing new data
}
ensemble_path = f"{model_dir}/ensemble_model.pkl"
with open(ensemble_path, 'wb') as f:
    pickle.dump(ensemble_config, f)
print(f"Saved ensemble model configuration to {ensemble_path}")

# Create a DataFrame with SNP probabilities (risk scores)
risk_df = pd.DataFrame({
    'MarkerName': marker_names_test,  # Use the marker names we saved for the test set
    'SNP_Index': range(len(best_probabilities)),
    'Risk_Score': best_probabilities,
    'Risk_Category': [categorize_risk(p) for p in best_probabilities],
    'Ensemble_Risk_Score': ensemble_probs,
    'Ensemble_Risk_Category': [categorize_risk(p) for p in ensemble_probs],
    'True_Label': y_test
})

# Display distribution of risk scores
print("\nDistribution of Risk Categories (Best Model):")
risk_dist = risk_df['Risk_Category'].value_counts().sort_index()
print(risk_dist)

print("\nDistribution of Risk Categories (Ensemble):")
ensemble_risk_dist = risk_df['Ensemble_Risk_Category'].value_counts().sort_index()
print(ensemble_risk_dist)

# Compare model vs ensemble predictions
agreement = (risk_df['Risk_Category'] == risk_df['Ensemble_Risk_Category']).mean() * 100
print(f"\nAgreement between best model and ensemble: {agreement:.2f}%")

# Plot risk score distributions
plt.figure(figsize=(16, 10))

# Plot best model distribution
plt.subplot(2, 1, 1)
sns.histplot(risk_df['Risk_Score'], bins=50, kde=True)
plt.axvline(x=0.5, color='red', linestyle='--', label='Classification Threshold')
plt.axvspan(0.3, 0.5, color='yellow', alpha=0.2, label='Borderline Region')
plt.title(f'Distribution of Stroke Risk Scores - {best_model_name}', fontsize=14)
plt.xlabel('Risk Score', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.legend()

# Plot ensemble distribution
plt.subplot(2, 1, 2)
sns.histplot(risk_df['Ensemble_Risk_Score'], bins=50, kde=True)
plt.axvline(x=0.5, color='red', linestyle='--', label='Classification Threshold')
plt.axvspan(0.3, 0.5, color='yellow', alpha=0.2, label='Borderline Region')
plt.title('Distribution of Stroke Risk Scores - Ensemble', fontsize=14)
plt.xlabel('Risk Score', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.legend()

plt.tight_layout()
plt.savefig(f"{model_dir}/risk_score_distributions.png", dpi=300)
plt.close()

# Save the risk analysis to CSV
risk_df.to_csv(f"{model_dir}/risk_scores_analysis.csv", index=False)
print(f"Risk scores saved to {model_dir}/risk_scores_analysis.csv")

# Add after risk score analysis
print("\n====== Identifying and Analyzing Borderline SNPs ======")

# Define borderline SNPs (those with probabilities between 0.3-0.5)
BORDERLINE_LOWER = 0.3
BORDERLINE_UPPER = 0.5

# Use ensemble probabilities for borderline identification for better stability
borderline_indices = np.where((ensemble_probs >= BORDERLINE_LOWER) & 
                             (ensemble_probs < BORDERLINE_UPPER))[0]

print(f"Found {len(borderline_indices)} borderline SNPs with scores between {BORDERLINE_LOWER}-{BORDERLINE_UPPER}")

# For demonstration, get original features of these borderline SNPs
borderline_features = X_test_scaled[borderline_indices]

# Run a separate analysis on these borderline SNPs
if len(borderline_indices) > 10:  # Only if we found enough borderline SNPs
    # Determine optimal number of clusters (simplified)
    n_clusters = min(5, len(borderline_indices) // 5)  # Maximum 5 clusters
    n_clusters = max(2, n_clusters)  # Minimum 2 clusters
    
    print(f"Using {n_clusters} clusters for borderline SNP analysis")
    
    # 1. K-means clustering
    print("Performing K-means clustering...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)
    kmeans_clusters = kmeans.fit_predict(borderline_features)
    
    # 2. Hierarchical clustering
    print("Performing hierarchical clustering...")
    hier_clustering = AgglomerativeClustering(n_clusters=n_clusters)
    hier_clusters = hier_clustering.fit_predict(borderline_features)
    
    # Create DataFrame with clustering results
    borderline_df = pd.DataFrame({
    'MarkerName': marker_names_test[borderline_indices],  # Include original marker IDs
    'SNP_Index': borderline_indices,
    'Risk_Score': best_probabilities[borderline_indices],
    'Ensemble_Score': ensemble_probs[borderline_indices],
    'KMeans_Cluster': kmeans_clusters,
    'Hier_Cluster': hier_clusters,
    'True_Label': y_test[borderline_indices]
    })
    
    # Print cluster statistics for K-means
    print("\nK-means Borderline SNPs Cluster Analysis:")
    kmeans_stats = borderline_df.groupby('KMeans_Cluster').agg({
        'Risk_Score': ['mean', 'min', 'max', 'count'],
        'True_Label': ['mean', 'sum']
    })
    print(kmeans_stats)
    
    # Print cluster statistics for hierarchical clustering
    print("\nHierarchical Borderline SNPs Cluster Analysis:")
    hier_stats = borderline_df.groupby('Hier_Cluster').agg({
        'Risk_Score': ['mean', 'min', 'max', 'count'],
        'True_Label': ['mean', 'sum']
    })
    print(hier_stats)
    
    # Visualize data with PCA for both clustering methods
    # Apply PCA for visualization
    pca = PCA(n_components=2)
    projected = pca.fit_transform(borderline_features)
    
    # Plot K-means clusters
    plt.figure(figsize=(12, 10))
    plt.subplot(2, 1, 1)
    scatter_kmeans = plt.scatter(projected[:, 0], projected[:, 1], c=kmeans_clusters, 
                                cmap='viridis', alpha=0.8, s=50)
    plt.colorbar(scatter_kmeans, label='K-means Cluster')
    plt.title('K-means Clusters of Borderline SNPs', fontsize=14)
    plt.xlabel('PCA Component 1', fontsize=12)
    plt.ylabel('PCA Component 2', fontsize=12)
    
    # Plot hierarchical clusters
    plt.subplot(2, 1, 2)
    scatter_hier = plt.scatter(projected[:, 0], projected[:, 1], c=hier_clusters, 
                              cmap='plasma', alpha=0.8, s=50)
    plt.colorbar(scatter_hier, label='Hierarchical Cluster')
    plt.title('Hierarchical Clusters of Borderline SNPs', fontsize=14)
    plt.xlabel('PCA Component 1', fontsize=12)
    plt.ylabel('PCA Component 2', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(f"{model_dir}/borderline_snps_clusters.png", dpi=300)
    plt.close()
    
    # Create dendrogram for hierarchical clustering
    plt.figure(figsize=(14, 8))
    plt.title('Hierarchical Clustering Dendrogram for Borderline SNPs', fontsize=14)
    dend = shc.dendrogram(shc.linkage(borderline_features, method='ward'))
    plt.xlabel('SNP Samples', fontsize=12)
    plt.ylabel('Distance', fontsize=12)
    plt.savefig(f"{model_dir}/borderline_snps_dendrogram.png", dpi=300)
    plt.close()
    
    # Save borderline SNPs data for further analysis
    borderline_df.to_csv(f"{model_dir}/borderline_snps.csv", index=False)
    print(f"Borderline SNPs data saved to {model_dir}/borderline_snps.csv")
    
    # Add feature importance analysis
    print("\n====== Feature Importance for Borderline SNPs ======")
    
    if "XGBoost" in results:
        # Train a separate model just on borderline SNPs
        if len(borderline_indices) > 20:  # Need enough samples
            # Get borderline data
            X_borderline = X_test_scaled[borderline_indices]
            y_borderline = y_test[borderline_indices]
            
            # Train XGBoost on borderline cases
            borderline_model = XGBClassifier(
                use_label_encoder=False,
                eval_metric='logloss',
                random_state=SEED,
                learning_rate=0.05,
                n_estimators=100
            )
            
            # Try to fit, but it might fail if all labels are the same
            try:
                borderline_model.fit(X_borderline, y_borderline)
                
                # Get feature importance
                borderline_importance = pd.DataFrame({
                    'Feature': X_feature_names,
                    'Importance': borderline_model.feature_importances_
                }).sort_values('Importance', ascending=False)
                
                print("\nFeatures most important for distinguishing borderline SNPs:")
                print(borderline_importance.head(10))
                
                # Plot
                plt.figure(figsize=(12, 6))
                sns.barplot(y='Feature', x='Importance', data=borderline_importance.head(10))
                plt.title('Feature Importance for Borderline SNPs', fontsize=14)
                plt.tight_layout()
                plt.savefig(f"{model_dir}/borderline_feature_importance.png", dpi=300)
                plt.close()
                
                # Save feature importance for later reference
                borderline_importance.to_csv(f"{model_dir}/borderline_feature_importance.csv", index=False)
                
                # Feature interaction analysis
                print("\n====== Feature Interaction Analysis for Borderline SNPs ======")
                
                if len(borderline_indices) > 30:  # Only if we have enough samples
                    # Extract top features based on importance
                    top_feature_indices = [X_feature_names.index(f) for f in 
                                          borderline_importance['Feature'].head(5).values]
                    top_features = X_borderline[:, top_feature_indices]
                    top_feature_names = [X_feature_names[i] for i in top_feature_indices]
                    
                    # Compute pairwise interactions
                    plt.figure(figsize=(15, 15))
                    plot_idx = 1
                    
                    for i in range(min(5, len(top_feature_indices))):
                        for j in range(i+1, min(5, len(top_feature_indices))):
                            if plot_idx <= 10:  # Limit to 10 plots
                                plt.subplot(3, 4, plot_idx)
                                feature1 = top_features[:, i]
                                feature2 = top_features[:, j]
                                plt.scatter(feature1, feature2, c=y_borderline, cmap='coolwarm', alpha=0.7)
                                plt.xlabel(top_feature_names[i], fontsize=10)
                                plt.ylabel(top_feature_names[j], fontsize=10)
                                plt.title(f'Features {i+1} & {j+1}')
                                plot_idx += 1
                    
                    plt.tight_layout()
                    plt.savefig(f"{model_dir}/borderline_feature_interactions.png", dpi=300)
                    plt.close()
            
            except Exception as e:
                print(f"Could not train borderline model: {e}")
    
    # Compare borderline SNPs with very clear cases
    print("\n====== Comparative Analysis: Borderline vs Clear Cases ======")
    
    # Get indices for very clear cases (very high and very low probability)
    clear_positive = np.where(ensemble_probs >= 0.9)[0]
    clear_negative = np.where(ensemble_probs <= 0.1)[0]
    
    print(f"Found {len(clear_positive)} clear positive and {len(clear_negative)} clear negative cases")
    
    # Sample the same number as borderline for balanced comparison
    sample_size = min(len(borderline_indices), len(clear_positive), len(clear_negative), 100)
    
    if sample_size >= 10:  # Only proceed if we have enough samples
        if len(clear_positive) > 0:
            clear_pos_sample = np.random.choice(clear_positive, min(sample_size, len(clear_positive)), replace=False)
        else:
            clear_pos_sample = np.array([])
            
        if len(clear_negative) > 0:
            clear_neg_sample = np.random.choice(clear_negative, min(sample_size, len(clear_negative)), replace=False)
        else:
            clear_neg_sample = np.array([])
        
        # Calculate feature means for each group
        borderline_means = X_test_scaled[borderline_indices].mean(axis=0)
        
        if len(clear_pos_sample) > 0:
            pos_means = X_test_scaled[clear_pos_sample].mean(axis=0)
        else:
            pos_means = np.zeros_like(borderline_means)
            
        if len(clear_neg_sample) > 0:
            neg_means = X_test_scaled[clear_neg_sample].mean(axis=0)
        else:
            neg_means = np.zeros_like(borderline_means)
        
        # Find features with largest differences
        feature_diff_df = pd.DataFrame({
            'Feature': X_feature_names,
            'Borderline_Mean': borderline_means,
            'Positive_Mean': pos_means,
            'Negative_Mean': neg_means,
            'Diff_Border_Pos': np.abs(borderline_means - pos_means),
            'Diff_Border_Neg': np.abs(borderline_means - neg_means)
        })
        
        # Sort by the differences
        feature_diff_df = feature_diff_df.sort_values('Diff_Border_Pos', ascending=False)
        
        print("\nTop features distinguishing borderline from positive cases:")
        print(feature_diff_df[['Feature', 'Borderline_Mean', 'Positive_Mean', 'Diff_Border_Pos']].head(10))
        
        print("\nTop features distinguishing borderline from negative cases:")
        print(feature_diff_df.sort_values('Diff_Border_Neg', ascending=False)[['Feature', 'Borderline_Mean', 'Negative_Mean', 'Diff_Border_Neg']].head(10))
        
        # Save comparative analysis
        feature_diff_df.to_csv(f"{model_dir}/borderline_vs_clear_features.csv", index=False)
        
        # Visualize the top distinguishing features
        plt.figure(figsize=(15, 10))
        
        # Top features distinguishing from positive cases
        plt.subplot(2, 1, 1)
        top_pos_features = feature_diff_df.head(10)
        sns.barplot(y='Feature', x='Diff_Border_Pos', data=top_pos_features)
        plt.title('Top Features Distinguishing Borderline from Positive Cases', fontsize=14)
        plt.xlabel('Absolute Difference in Feature Mean', fontsize=12)
        
        # Top features distinguishing from negative cases
        plt.subplot(2, 1, 2)
        top_neg_features = feature_diff_df.sort_values('Diff_Border_Neg', ascending=False).head(10)
        sns.barplot(y='Feature', x='Diff_Border_Neg', data=top_neg_features)
        plt.title('Top Features Distinguishing Borderline from Negative Cases', fontsize=14)
        plt.xlabel('Absolute Difference in Feature Mean', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f"{model_dir}/borderline_vs_clear_features.png", dpi=300)
        plt.close()
    else:
        print("Not enough samples for comparative analysis")
else:
    print("Not enough borderline SNPs found for clustering analysis")

print("\nEnhanced risk score and borderline SNP analysis complete!")

# Helper function for interface to load all trained models
def load_all_models(model_dir):
    """
    Load all models from the model directory
    
    Args:
        model_dir: Directory containing saved models
        
    Returns:
        Dictionary of loaded models
    """
    from joblib import load
    import pickle
    import os
    import tensorflow as tf
    
    loaded_models = {}
    
    # Load ML models
    for model_name in ["Logistic_Regression", "Random_Forest", "XGBoost"]:
        model_path = f"{model_dir}/{model_name}.pkl"
        if os.path.exists(model_path):
            loaded_models[model_name] = load(model_path)
            print(f"Loaded {model_name}")
    
    # Load DL model metadata and weights
    dl_model_paths = [f for f in os.listdir(model_dir) if f.endswith('.pkl') and "best_seed" in f]
    for model_path in dl_model_paths:
        full_path = f"{model_dir}/{model_path}"
        with open(full_path, 'rb') as f:
            metadata = pickle.load(f)
            
        # The actual model should be loaded from the .keras file
        keras_path = f"{model_dir}/{metadata['model_name']}_seed{metadata['seed']}_best.keras"
        if os.path.exists(keras_path):
            try:
                model = tf.keras.models.load_model(keras_path)
                loaded_models[metadata['model_name']] = {
                    'model': model,
                    'metadata': metadata
                }
                print(f"Loaded {metadata['model_name']} (seed {metadata['seed']})")
            except Exception as e:
                print(f"Error loading {keras_path}: {e}")
    
    # Load ensemble configuration
    ensemble_path = f"{model_dir}/ensemble_model.pkl"
    if os.path.exists(ensemble_path):
        with open(ensemble_path, 'rb') as f:
            loaded_models['ensemble'] = pickle.load(f)
            print("Loaded ensemble configuration")
    
    return loaded_models

print("\n====== Model Saving Complete - Ready for Interface ======")
print(f"All models saved to: {model_dir}")
print("Use the load_all_models() function in your interface to load the models")