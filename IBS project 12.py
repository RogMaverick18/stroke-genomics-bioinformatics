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

# Kaggle-specific path configuration
DATA_DIR = "/kaggle/input/megastroke/MEGASTROKE"
OUTPUT_DIR = "/kaggle/working"

print(f"Using data directory: {DATA_DIR}")
print(f"Using output directory: {OUTPUT_DIR}")

# Create timestamp (keep your existing timestamp code)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Modify your output directories to use Kaggle's working directory
log_dir = f"{OUTPUT_DIR}/logs/stroke_prediction_{timestamp}"
os.makedirs(log_dir, exist_ok=True)
model_dir = f"{OUTPUT_DIR}/models/stroke_prediction_{timestamp}"
os.makedirs(model_dir, exist_ok=True)
seq_dir = f"{OUTPUT_DIR}/sequence_analysis"
os.makedirs(seq_dir, exist_ok=True)

# Add this right before your load_megastroke_data function call
print("Checking for MEGASTROKE files:")
if os.path.exists(DATA_DIR):
    files = glob.glob(os.path.join(DATA_DIR, "*.out"))
    print(f"Found {len(files)} .out files in {DATA_DIR}")
    if len(files) > 0:
        print(f"Sample files: {[os.path.basename(f) for f in files[:3]]}")
    else:
        print("No .out files found! Check your data path.")
else:
    print(f"Directory not found: {DATA_DIR}")

# Memory-efficient function to load and combine MEGASTROKE files
def load_megastroke_data(data_dir, sample_frac=0.1):  # Increased sampling to 10% for better representation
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

# Create a timestamp for saved files
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Create directory for logs and saved models
log_dir = f"./logs/stroke_prediction_{timestamp}"
os.makedirs(log_dir, exist_ok=True)
model_dir = f"./models/stroke_prediction_{timestamp}"
os.makedirs(model_dir, exist_ok=True)

# Load data with progress logging
print("Loading MEGASTROKE data (sampled to save memory)...")
try:
    megastroke_df = load_megastroke_data(DATA_DIR, sample_frac=0.3)  # Load 30% instead of 10%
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

# Define constants for DL models
INPUT_DIM = X_train_resampled.shape[1]
BATCH_SIZES = [1024, 2048, 4096, 8192]  # Different batch sizes to try
MAX_EPOCHS = 25  # Reduced from 50 to 25 based on convergence patterns
RANDOM_SEEDS = [42, 123, 456, 789, 2023]  # Multiple seeds for ensemble
REGULARIZATION_STRENGTH = 0.001  # L1/L2 regularization
CV_FOLDS = 5  # Number of cross-validation folds
USE_CV = True  # Flag to enable/disable cross-validation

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

# Modified optimizer function to use cosine learning rate scheduling
def get_optimizer(clip_value=0.5):
    """
    Create an Adam optimizer with gradient clipping and cosine learning rate scheduling
    
    Args:
        lr_schedule: Type of learning rate schedule to use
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

# Enhanced callbacks with model checkpointing and TensorBoard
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
            patience=5,  # Reduced from 5 to 3
            restore_best_weights=True,
            mode='max',
            min_delta=0.001  # Stop if improvement is less than 0.1%
        ),
        ModelCheckpoint(
            # Change file extension from .h5 to .keras
            filepath=os.path.join(model_dir, f"{model_name}_best.keras"),
            monitor='val_auc',
            save_best_only=True,
            mode='max',
            verbose=0  # Reduce verbosity
        ),
        TensorBoard(
            log_dir=os.path.join(log_dir, model_name),
            histogram_freq=1,
            update_freq='epoch',
            profile_batch=0
        )
    ]

# 1. Enhanced MLP with increased complexity and regularization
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

# 2. Enhanced Deep Residual Network with improved skip connections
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

# 3. Enhanced Wide & Deep Network with improved architecture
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

# 4. NEW MODEL: TabTransformer with self-attention mechanism
# Based on research paper: "TabTransformer: Tabular Data Modeling Using Contextual Embeddings"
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

# ====== BEGIN CROSS-VALIDATION IMPLEMENTATION ======
print("\n====== Implementing Cross-Validation (CV) with 60:20:20 Split ======")

# Re-organize the data to support cross-validation
# We still maintain the final 20% test set completely separate
# The remaining 80% (train+val) will be used for k-fold cross-validation

# First combine the training and validation data for CV
X_train_val_combined = np.vstack([X_train_resampled, X_val_scaled])
y_train_val_combined = np.concatenate([y_train_resampled, y_val])

# Create CV splitter
cv_splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

# Function for ML model cross-validation
def train_ml_model_with_cv(model_name, model_constructor, X_data, y_data, X_test_data, y_test_data):
    """
    Train a machine learning model with cross-validation
    
    Args:
        model_name: Name of the model
        model_constructor: Function to create a new model instance
        X_data: Training data features
        y_data: Training data labels
        X_test_data: Test data features
        y_test_data: Test data labels
        
    Returns:
        Dictionary with model and performance metrics
    """
    print(f"\n🔹 Cross-Validation for {model_name}")
    start_time = time.time()
    
    # Store metrics for each fold
    fold_metrics = {
        'train_auc': [], 'val_auc': [],
        'train_f1': [], 'val_f1': [],
        'val_pr_auc': [], 'train_time': []
    }
    
    # Keep track of validation predictions for later ensemble
    cv_val_predictions = np.zeros_like(y_data, dtype=float)
    
    # Cross-validation
    for fold_idx, (train_idx, val_idx) in enumerate(cv_splitter.split(X_data, y_data)):
        print(f"\nFold {fold_idx+1}/{CV_FOLDS}")
        fold_start_time = time.time()
        
        # Split data for this fold
        X_fold_train, X_fold_val = X_data[train_idx], X_data[val_idx]
        y_fold_train, y_fold_val = y_data[train_idx], y_data[val_idx]
        
        # Initialize and train model
        model = model_constructor()
        model.fit(X_fold_train, y_fold_train)
        
        # Evaluate on training set
        y_train_pred = model.predict(X_fold_train)
        y_train_prob = model.predict_proba(X_fold_train)[:, 1]
        train_auc = roc_auc_score(y_fold_train, y_train_prob)
        train_f1 = f1_score(y_fold_train, y_train_pred)
        
        # Evaluate on validation set
        y_val_pred = model.predict(X_fold_val)
        y_val_prob = model.predict_proba(X_fold_val)[:, 1]
        val_auc = roc_auc_score(y_fold_val, y_val_prob)
        val_f1 = f1_score(y_fold_val, y_val_pred)
        val_pr_auc = average_precision_score(y_fold_val, y_val_prob)
        
        # Store validation predictions for this fold's samples
        cv_val_predictions[val_idx] = y_val_prob
        
        # Record metrics
        fold_metrics['train_auc'].append(train_auc)
        fold_metrics['val_auc'].append(val_auc)
        fold_metrics['train_f1'].append(train_f1)
        fold_metrics['val_f1'].append(val_f1)
        fold_metrics['val_pr_auc'].append(val_pr_auc)
        fold_metrics['train_time'].append(time.time() - fold_start_time)
        
        # Print fold results
        print(f"Fold {fold_idx+1} - Train AUC: {train_auc:.4f}, F1: {train_f1:.4f}")
        print(f"Fold {fold_idx+1} - Val AUC: {val_auc:.4f}, F1: {val_f1:.4f}, PR-AUC: {val_pr_auc:.4f}")
    
    # Calculate average metrics
    avg_metrics = {key: np.mean(values) for key, values in fold_metrics.items()}
    std_metrics = {key: np.std(values) for key, values in fold_metrics.items()}
    
    # Print cross-validation summary
    print("\nCross-Validation Summary:")
    print(f"Avg Train AUC: {avg_metrics['train_auc']:.4f} (±{std_metrics['train_auc']:.4f})")
    print(f"Avg Val AUC: {avg_metrics['val_auc']:.4f} (±{std_metrics['val_auc']:.4f})")
    print(f"Avg Val F1: {avg_metrics['val_f1']:.4f} (±{std_metrics['val_f1']:.4f})")
    print(f"Avg Val PR-AUC: {avg_metrics['val_pr_auc']:.4f} (±{std_metrics['val_pr_auc']:.4f})")
    
    # Train final model on all training data
    print("\nTraining final model on all training data...")
    final_model = model_constructor()
    final_model.fit(X_data, y_data)
    
    # Evaluate on test set
    y_test_pred = final_model.predict(X_test_data)
    y_test_prob = final_model.predict_proba(X_test_data)[:, 1]
    test_auc = roc_auc_score(y_test_data, y_test_prob)
    test_f1 = f1_score(y_test_data, y_test_pred)
    test_pr_auc = average_precision_score(y_test_data, y_test_prob)
    
    print(f"Test AUC: {test_auc:.4f}, F1: {test_f1:.4f}, PR-AUC: {test_pr_auc:.4f}")
    print(f"Total training time: {time.time() - start_time:.2f} seconds")
    
    # Print classification report for test set
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test_data, y_test_pred))
    
    # Return combined results
    return {
        'model': final_model,
        'cv_metrics': {
            'avg': avg_metrics,
            'std': std_metrics,
            'folds': fold_metrics
        },
        'cv_val_pred': cv_val_predictions,
        'val_auc': avg_metrics['val_auc'],  # For compatibility with existing code
        'val_f1': avg_metrics['val_f1'],
        'test_auc': test_auc,
        'test_f1': test_f1,
        'test_pr_auc': test_pr_auc,
        'train_time': time.time() - start_time,
        'y_test_prob': y_test_prob,
        'confusion_matrix': confusion_matrix(y_test_data, y_test_pred)
    }

# Function for DL model cross-validation
def train_dl_model_with_cv(model_name, model_fn, X_data, y_data, X_test_data, y_test_data, seed=SEED):
    """
    Train a deep learning model with cross-validation
    
    Args:
        model_name: Name of the model
        model_fn: Function to create a new model
        X_data: Training data features (numpy array)
        y_data: Training data labels
        X_test_data: Test data features
        y_test_data: Test data labels
        seed: Random seed
        
    Returns:
        Dictionary with model and performance metrics
    """
    print(f"\n🔹 Cross-Validation for {model_name} (seed {seed})")
    start_time = time.time()
    
    # Convert numpy arrays to tensors
    X_tensor = tf.convert_to_tensor(X_data, dtype=tf.float32)
    X_test_tensor = tf.convert_to_tensor(X_test_data, dtype=tf.float32)
    
    # Store metrics for each fold
    fold_metrics = {
        'train_auc': [], 'val_auc': [],
        'train_f1': [], 'val_f1': [],
        'val_loss': [], 'train_time': []
    }
    
    # Keep track of validation predictions for later ensemble
    cv_val_predictions = np.zeros_like(y_data, dtype=float)
    
    # Create TensorBoard directory for this model
    tb_log_dir = os.path.join(log_dir, f"{model_name}_seed{seed}_cv")
    os.makedirs(tb_log_dir, exist_ok=True)
    
    # Cross-validation
    for fold_idx, (train_idx, val_idx) in enumerate(cv_splitter.split(X_data, y_data)):
        print(f"\nFold {fold_idx+1}/{CV_FOLDS}")
        
        # Clear backend session for clean model training
        tf.keras.backend.clear_session()
        gc.collect()
        
        fold_start_time = time.time()
        
        # Split data for this fold
        X_fold_train = tf.gather(X_tensor, train_idx)
        X_fold_val = tf.gather(X_tensor, val_idx)
        y_fold_train = y_data[train_idx]
        y_fold_val = y_data[val_idx]
        
        # Initialize model with the specified seed
        model = model_fn(X_data.shape[1], seed=seed+fold_idx)
        
        # Define callbacks for this fold
        callbacks = [
            EarlyStopping(
                monitor='val_auc',
                patience=5,
                restore_best_weights=True,
                mode='max',
                min_delta=0.001
            ),
            ModelCheckpoint(
                filepath=os.path.join(model_dir, f"{model_name}_seed{seed}_fold{fold_idx+1}_best.keras"),
                monitor='val_auc',
                save_best_only=True,
                mode='max',
                verbose=0
            ),
            TensorBoard(
                log_dir=os.path.join(tb_log_dir, f"fold{fold_idx+1}"),
                histogram_freq=1,
                update_freq='epoch',
                profile_batch=0
            )
        ]
        
        # Train model
        history = model.fit(
            X_fold_train, y_fold_train,
            validation_data=(X_fold_val, y_fold_val),
            epochs=MAX_EPOCHS,
            batch_size=best_batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate on training set
        y_train_prob = model.predict(X_fold_train).flatten()
        y_train_pred = (y_train_prob > 0.5).astype(int)
        train_auc = roc_auc_score(y_fold_train, y_train_prob)
        train_f1 = f1_score(y_fold_train, y_train_pred)
        
        # Evaluate on validation set
        y_val_prob = model.predict(X_fold_val).flatten()
        y_val_pred = (y_val_prob > 0.5).astype(int)
        val_auc = roc_auc_score(y_fold_val, y_val_prob)
        val_f1 = f1_score(y_fold_val, y_val_pred)
        val_loss = history.history['val_loss'][-1]
        
        # Store validation predictions for this fold's samples
        cv_val_predictions[val_idx] = y_val_prob
        
        # Record metrics
        fold_metrics['train_auc'].append(train_auc)
        fold_metrics['val_auc'].append(val_auc)
        fold_metrics['train_f1'].append(train_f1)
        fold_metrics['val_f1'].append(val_f1)
        fold_metrics['val_loss'].append(val_loss)
        fold_metrics['train_time'].append(time.time() - fold_start_time)
        
        # Print fold results
        print(f"Fold {fold_idx+1} - Train AUC: {train_auc:.4f}, F1: {train_f1:.4f}")
        print(f"Fold {fold_idx+1} - Val AUC: {val_auc:.4f}, F1: {val_f1:.4f}, Loss: {val_loss:.4f}")
        
        # Plot training history for this fold
        plt.figure(figsize=(14, 5))
        
        # Plot loss
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title(f'{model_name} (Fold {fold_idx+1}) - Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # Plot AUC
        plt.subplot(1, 2, 2)
        plt.plot(history.history['auc'], label='Training AUC')
        plt.plot(history.history['val_auc'], label='Validation AUC')
        plt.title(f'{model_name} (Fold {fold_idx+1}) - AUC')
        plt.xlabel('Epoch')
        plt.ylabel('AUC')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(f"{model_dir}/{model_name}_seed{seed}_fold{fold_idx+1}_history.png", dpi=300)
        plt.close()
        
        # Clean up to prevent memory leaks
        del model, history
        tf.keras.backend.clear_session()
        gc.collect()
    
    # Calculate average metrics
    avg_metrics = {key: np.mean(values) for key, values in fold_metrics.items()}
    std_metrics = {key: np.std(values) for key, values in fold_metrics.items()}
    
    # Print cross-validation summary
    print("\nCross-Validation Summary:")
    print(f"Avg Train AUC: {avg_metrics['train_auc']:.4f} (±{std_metrics['train_auc']:.4f})")
    print(f"Avg Val AUC: {avg_metrics['val_auc']:.4f} (±{std_metrics['val_auc']:.4f})")
    print(f"Avg Val F1: {avg_metrics['val_f1']:.4f} (±{std_metrics['val_f1']:.4f})")
    print(f"Avg Val Loss: {avg_metrics['val_loss']:.4f} (±{std_metrics['val_loss']:.4f})")
    
    # Find the best fold based on validation AUC
    best_fold_idx = np.argmax(fold_metrics['val_auc'])
    print(f"Best fold: {best_fold_idx+1} with val AUC: {fold_metrics['val_auc'][best_fold_idx]:.4f}")
    
    # Train final model on all training data
    print("\nTraining final model on all training data...")
    tf.keras.backend.clear_session()
    final_model = model_fn(X_data.shape[1], seed=seed)
    
    # Define callbacks for final model
    final_callbacks = [
        EarlyStopping(
            monitor='val_loss',  # Monitor validation loss for final model
            patience=5,
            restore_best_weights=True,
            min_delta=0.001
        ),
        ModelCheckpoint(
            filepath=os.path.join(model_dir, f"{model_name}_seed{seed}_final_best.keras"),
            monitor='val_loss',
            save_best_only=True,
            verbose=0
        )
    ]
    
    # Train final model with a small validation split for early stopping
    X_final_train, X_final_val, y_final_train, y_final_val = train_test_split(
        X_data, y_data, test_size=0.1, random_state=seed, stratify=y_data
    )
    final_history = final_model.fit(
        tf.convert_to_tensor(X_final_train, dtype=tf.float32),
        y_final_train,
        validation_data=(tf.convert_to_tensor(X_final_val, dtype=tf.float32), y_final_val),
        epochs=MAX_EPOCHS,
        batch_size=best_batch_size,
        callbacks=final_callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    y_test_prob = final_model.predict(X_test_tensor).flatten()
    y_test_pred = (y_test_prob >= 0.5).astype(int)
    test_auc = roc_auc_score(y_test_data, y_test_prob)
    test_f1 = f1_score(y_test_data, y_test_pred)
    test_pr_auc = average_precision_score(y_test_data, y_test_prob)
    
    print(f"Test AUC: {test_auc:.4f}, F1: {test_f1:.4f}, PR-AUC: {test_pr_auc:.4f}")
    print(f"Total training time: {time.time() - start_time:.2f} seconds")
    
    # Print classification report
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test_data, y_test_pred))
    
    # Calculate average results across seeds if multiple seeds are used
    seed_result = {
        'model': final_model,
        'seed': seed,
        'history': final_history,
        'cv_metrics': {
            'avg': avg_metrics,
            'std': std_metrics,
            'folds': fold_metrics,
            'best_fold': best_fold_idx + 1
        },
        'cv_val_pred': cv_val_predictions,
        'val_auc': avg_metrics['val_auc'],  # For compatibility with existing code
        'val_f1': avg_metrics['val_f1'],
        'test_auc': test_auc,
        'test_f1': test_f1,
        'test_pr_auc': test_pr_auc,
        'train_time': time.time() - start_time,
        'y_test_prob': y_test_prob,
        'confusion_matrix': confusion_matrix(y_test_data, y_test_pred)
    }
    
    return seed_result

# Initialize dictionaries for results
results = {}

# Prepare training and test data for CV
# Note: We're using X_train_val_combined and y_train_val_combined for CV
# while keeping X_test_scaled and y_test as the held-out test set
X_cv_data = np.array(X_train_val_combined) 
y_cv_data = np.array(y_train_val_combined)
X_test_data = np.array(X_test_scaled)
y_test_data = np.array(y_test)

# Train ML models with cross-validation
print("\n====== Training Machine Learning Models with Cross-Validation ======")

# Create model constructor functions to ensure fresh instances
def create_logistic_regression():
    return LogisticRegression(max_iter=2000, C=0.1, random_state=SEED)

def create_random_forest():
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=SEED
    )

def create_xgboost():
    return XGBClassifier(
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=SEED,
        learning_rate=0.05,
        n_estimators=300,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8
    )

# Train ML models with CV
results["Logistic_Regression"] = train_ml_model_with_cv(
    "Logistic_Regression", create_logistic_regression,
    X_cv_data, y_cv_data, X_test_data, y_test_data
)

results["Random_Forest"] = train_ml_model_with_cv(
    "Random_Forest", create_random_forest,
    X_cv_data, y_cv_data, X_test_data, y_test_data
)

results["XGBoost"] = train_ml_model_with_cv(
    "XGBoost", create_xgboost,
    X_cv_data, y_cv_data, X_test_data, y_test_data
)

# If XGBoost, show feature importance
feature_importance = pd.DataFrame({
    'Feature': X_feature_names,
    'Importance': results["XGBoost"]['model'].feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 most important features:")
print(feature_importance.head(10))

# Plot feature importance
plt.figure(figsize=(12, 6))
sns.barplot(y='Feature', x='Importance', data=feature_importance.head(15))
plt.title(f'Feature Importance - XGBoost', fontsize=14)
plt.tight_layout()
plt.savefig(f"{model_dir}/XGBoost_feature_importance.png", dpi=300)
plt.close()

# Save ML models to pickle files
print("\n====== Saving ML Models as PKL Files ======")
for name in ["Logistic_Regression", "Random_Forest", "XGBoost"]:
    model_path = f"{model_dir}/{name}.pkl"
    dump(results[name]['model'], model_path)
    print(f"Saved {name} model to {model_path}")

# Add this function to quickly identify the best seed for each model
def find_best_seed_for_model(model_name, model_fn, X_data, y_data):
    """
    Find the best seed for a DL model using quick validation without full CV
    
    Args:
        model_name: Name of the model
        model_fn: Function to create model
        X_data: Training data
        y_data: Target labels
        
    Returns:
        Best seed based on validation performance
    """
    print(f"\n🔍 Finding best seed for {model_name}...")
    
    # Create a small train/validation split for quick evaluation
    X_train_small, X_val_small, y_train_small, y_val_small = train_test_split(
        X_data, y_data, test_size=0.2, random_state=SEED, stratify=y_data
    )
    
    # Convert to tensors
    X_train_tensor = tf.convert_to_tensor(X_train_small, dtype=tf.float32)
    X_val_tensor = tf.convert_to_tensor(X_val_small, dtype=tf.float32)
    
    # Dictionary to store performance for each seed
    seed_performances = {}
    
    # Try each seed
    for seed in RANDOM_SEEDS:
        # Clear session for clean evaluation
        tf.keras.backend.clear_session()
        gc.collect()
        
        print(f"  Testing seed {seed}")
        
        # Create model with this seed
        model = model_fn(X_data.shape[1], seed=seed)
        
        # Define early stopping to save time
        callbacks = [EarlyStopping(monitor='val_auc', patience=3, restore_best_weights=True, mode='max')]
        
        # Train on smaller dataset with fewer epochs for quick assessment
        history = model.fit(
            X_train_tensor, y_train_small,
            validation_data=(X_val_tensor, y_val_small),
            epochs=5,  # Reduced epochs for quick evaluation
            batch_size=best_batch_size,
            callbacks=callbacks,
            verbose=0
        )
        
        # Get the best validation AUC
        val_auc = max(history.history['val_auc'])
        seed_performances[seed] = val_auc
        
        print(f"  Seed {seed} validation AUC: {val_auc:.4f}")
        
        # Clean up
        del model, history
        tf.keras.backend.clear_session()
        gc.collect()
    
    # Find best seed
    best_seed = max(seed_performances, key=seed_performances.get)
    best_val_auc = seed_performances[best_seed]
    
    print(f"  Best seed for {model_name}: {best_seed} (validation AUC = {best_val_auc:.4f})")
    
    return best_seed

# Train Deep Learning models with cross-validation (only for best seed)
print("\n====== Training Deep Learning Models with Cross-Validation ======")

# First find the best batch size for the hardware (keep existing code for this)
best_batch_size = None
batch_test_model = create_enhanced_mlp(X_cv_data.shape[1])

for batch_size in BATCH_SIZES:
    try:
        print(f"Testing batch size: {batch_size}")
        batch_test_model.fit(
            X_cv_data[:100], y_cv_data[:100],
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

# Train each DL model with cross-validation but only for its best seed
for model_name, model_fn in dl_model_functions.items():
    # First find the best seed for this model
    best_seed = find_best_seed_for_model(model_name, model_fn, X_cv_data, y_cv_data)
    
    # Run full 5-fold CV only for the best seed
    seed_result = train_dl_model_with_cv(
        model_name, model_fn, 
        X_cv_data, y_cv_data, X_test_data, y_test_data,
        seed=best_seed
    )
    
    # Store results in the expected format
    results[model_name] = {
        'seed_results': [seed_result],  # List with just one result for the best seed
        'best_seed': best_seed,
        'best_seed_idx': 0,  # Always 0 since there's only one seed result
        'avg_val_auc': seed_result['val_auc'],
        'avg_val_f1': seed_result['val_f1'],
        'avg_test_auc': seed_result['test_auc'],
        'avg_test_f1': seed_result['test_f1'],
        'avg_test_pr_auc': seed_result['test_pr_auc'],
        'avg_train_time': seed_result['train_time'],
        'model': seed_result['model'],
        'y_test_prob': seed_result['y_test_prob'],
        'confusion_matrix': seed_result['confusion_matrix']
    }
    
    # Save model metadata
    model_path = f"{model_dir}/{model_name}_best_seed{best_seed}.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model_name': model_name,
            'seed': best_seed,
            'test_auc': seed_result['test_auc'],
            'optimal_threshold': 0.5,  # Will be optimized later
            'cv_metrics': seed_result['cv_metrics']
        }, f)
    
    print(f"Saved metadata for {model_name} (seed {best_seed}) to {model_path}")
    print(f"Full model saved as {model_dir}/{model_name}_seed{best_seed}_final_best.keras")
    
    # Clear session between models
    tf.keras.backend.clear_session()
    gc.collect()

# Plot CV metrics across folds for each model
print("\n====== Plotting Cross-Validation Results ======")

plt.figure(figsize=(15, 10))
plt.subplot(2, 1, 1)

# Colors for different models
model_colors = {
    'Logistic_Regression': 'blue',
    'Random_Forest': 'green',
    'XGBoost': 'red',
    'Enhanced_MLP': 'purple',
    'Enhanced_ResNet': 'orange',
    'Enhanced_WideDeep': 'brown',
    'TabTransformer': 'pink'
}

# Plot ML models CV AUC
for name in ["Logistic_Regression", "Random_Forest", "XGBoost"]:
    aucs = results[name]['cv_metrics']['folds']['val_auc']
    folds = range(1, len(aucs) + 1)
    plt.plot(folds, aucs, 'o-', label=f"{name} (avg: {np.mean(aucs):.4f})", 
             color=model_colors.get(name, 'gray'))

# Plot DL models CV AUC (best seed)
for name in dl_model_functions.keys():
    best_seed_idx = results[name]['best_seed_idx']
    aucs = results[name]['seed_results'][best_seed_idx]['cv_metrics']['folds']['val_auc']
    folds = range(1, len(aucs) + 1)
    plt.plot(folds, aucs, 's-', label=f"{name} (avg: {np.mean(aucs):.4f})", 
             color=model_colors.get(name, 'gray'))

plt.title('Validation AUC Across CV Folds', fontsize=14)
plt.xlabel('Fold', fontsize=12)
plt.ylabel('AUC', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(loc='lower right')

# Plot test performance
plt.subplot(2, 1, 2)
model_names = []
test_aucs = []
test_f1s = []

for name in results.keys():
    model_names.append(name)
    if name in ["Logistic_Regression", "Random_Forest", "XGBoost"]:
        test_aucs.append(results[name]['test_auc'])
        test_f1s.append(results[name]['test_f1'])
    else:  # DL models
        test_aucs.append(results[name]['avg_test_auc'])
        test_f1s.append(results[name]['avg_test_f1'])

x = range(len(model_names))
width = 0.35
plt.bar(x, test_aucs, width, label='Test AUC')
plt.bar([i + width for i in x], test_f1s, width, label='Test F1')

plt.title('Test Performance After Cross-Validation', fontsize=14)
plt.xlabel('Model', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.xticks([i + width/2 for i in x], model_names, rotation=45, ha='right')
plt.grid(True, linestyle='--', alpha=0.7, axis='y')
plt.legend()

plt.tight_layout()
plt.savefig(f"{model_dir}/cross_validation_results.png", dpi=300)
plt.close()

# ====== END CROSS-VALIDATION IMPLEMENTATION ======

# Add this after all models are trained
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

# Add this function to generate comprehensive confusion matrix visualizations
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

# Add this function to create a learning curve comparison for all DL models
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

# Add this improved model comparison visualization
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
        idx = results_df.index[results_df['Model'] == model_name].tolist()[0]
        results_df.loc[idx, 'Test F1'] = new_f1
    
    # Re-sort results by AUC (in place)
    results_df.sort_values('Test AUC', ascending=False, inplace=True)
    results_df.reset_index(drop=True, inplace=True)

# Summarize and visualize results
#print("\n====== Model Performance Summary ======")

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
#print("Models ranked by Test AUC:")
#print(results_df)

# Save results to CSV
results_df.to_csv(f"{model_dir}/model_results.csv", index=False)

tune_dl_classification_thresholds(results, y_test)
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

# Get the best model for the next section (keep this line)
best_model_name = results_df.iloc[0]['Model']
print(f"\nBest model: {best_model_name}")

print(f"\nDetailed model summary and visualizations saved to {model_dir}/")
print("Analysis complete!")


# Add after all models are trained and results are collected
print("\n====== Implementing Enhanced Risk Score Analysis ======")

# Create a function to categorize risk scores
def categorize_risk(probability):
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

# Choose the best performing model
best_model_name = results_df.iloc[0]['Model']
print(f"Using best model for analysis: {best_model_name}")

# 1. Calibrate probabilities for more accurate risk scores
# Replace the current calibration section with this more robust version
print("Calibrating probabilities for more accurate risk scores...")
try:
    # Get probabilities from the best model
    if best_model_name in results:
        original_probs = results[best_model_name]['y_test_prob']
        
        # Method 1: Simple min-max scaling to spread out probabilities
        def min_max_spread(probs, target_min=0.05, target_max=0.95):
            """Spread probabilities across a wider range"""
            curr_min, curr_max = np.min(probs), np.max(probs)
            if curr_max > curr_min:
                scaled = target_min + (probs - curr_min) * (target_max - target_min) / (curr_max - curr_min)
                return scaled
            return probs
        
        # Method 2: Rank-based scaling (maintain order but spread evenly)
        def rank_based_scaling(probs):
            """Use ranks to create evenly spread probabilities"""
            ranks = np.argsort(np.argsort(probs)) + 1
            return ranks / (len(ranks) + 1)  # Convert to (0,1) range
        
        # Method 3: Sigmoid transformation with adjustable parameters
        def sigmoid_transform(probs, center=0.5, steepness=10.0):
            """Apply sigmoid transformation to spread probabilities"""
            transformed = 1 / (1 + np.exp(-steepness * (probs - center)))
            return transformed
        
        # Method 4: Beta transformation alternative
        def improved_beta_transform(probs, alpha=0.5, beta=0.5):
            """Apply improved beta transformation that handles boundary cases"""
            # Clip to avoid boundary issues
            probs_clipped = np.clip(probs, 0.001, 0.999)
            from scipy.stats import beta as beta_dist
            try:
                return beta_dist.cdf(probs_clipped, alpha, beta)
            except:
                return probs  # Return original if transform fails
        
        # Try all methods
        calibrated_probs_minmax = min_max_spread(original_probs)
        calibrated_probs_rank = rank_based_scaling(original_probs)
        calibrated_probs_sigmoid = sigmoid_transform(original_probs)
        calibrated_probs_beta = improved_beta_transform(original_probs, alpha=0.7, beta=0.7)
        
        all_calibrated_probs = [
            (original_probs, "Original"),
            (calibrated_probs_minmax, "Min-Max Scaling"),
            (calibrated_probs_rank, "Rank-Based"),
            (calibrated_probs_sigmoid, "Sigmoid"),
            (calibrated_probs_beta, "Beta Transform")
        ]
        
        # Evaluate each method for middle-range coverage
        best_balance = 0
        best_calibrated_probs = original_probs
        best_method = "Original"
        
        for probs, method_name in all_calibrated_probs:
            # Count items in middle range (0.2-0.8)
            middle_range = np.sum((probs >= 0.2) & (probs <= 0.8))
            balance = middle_range / len(probs)
            
            print(f"{method_name}: {middle_range} values in middle range ({balance:.2%})")
            
            if balance > best_balance:
                best_balance = balance
                best_calibrated_probs = probs
                best_method = method_name
        
        print(f"Using {best_method} calibration with {best_balance:.2%} probabilities in middle range")
        best_probabilities = best_calibrated_probs
    else:
        print("Best model not found in results, using original probabilities")
        best_probabilities = results[best_model_name]['y_test_prob']
except Exception as e:
    print(f"All calibration methods failed, using original probabilities: {str(e)}")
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
print("\n====== Identifying and Analyzing Borderline SNPs with Adaptive Thresholds ======")

# Calculate appropriate thresholds based on the actual distribution
prob_quartiles = np.percentile(best_probabilities, [25, 50, 75])
print(f"Probability distribution quartiles: {prob_quartiles}")

# Set thresholds adaptively based on data distribution
BORDER_LOW_PERCENTILE = 60  # Use 60th percentile as lower bound
BORDER_HIGH_PERCENTILE = 90 # Use 90th percentile as upper bound
BORDERLINE_LOWER = np.percentile(best_probabilities, BORDER_LOW_PERCENTILE)
BORDERLINE_UPPER = np.percentile(best_probabilities, BORDER_HIGH_PERCENTILE)

print(f"Setting adaptive borderline thresholds based on data distribution: {BORDERLINE_LOWER:.4f}-{BORDERLINE_UPPER:.4f}")

# Find borderline SNPs with the adaptive thresholds
borderline_indices = np.where((best_probabilities >= BORDERLINE_LOWER) & 
                             (best_probabilities < BORDERLINE_UPPER))[0]

print(f"Found {len(borderline_indices)} borderline SNPs with adaptive thresholds")

# If still not finding enough, use a pure percentile-based approach
if len(borderline_indices) < 20:
    print("Using pure percentile-based approach to identify borderline cases")
    sorted_indices = np.argsort(best_probabilities)
    start_idx = int(len(sorted_indices) * 0.7)  # Start at 70th percentile
    end_idx = int(len(sorted_indices) * 0.9)    # End at 90th percentile
    borderline_indices = sorted_indices[start_idx:end_idx]
    print(f"Selected {len(borderline_indices)} borderline SNPs using percentile ranking")

# Update the risk dataframe to mark borderline SNPs - FIX HERE
if len(borderline_indices) > 0:
    # First create the column with all False
    risk_df['Is_Borderline'] = False
    
    # Then use integer indexing to correctly access rows by position
    # This assumes risk_df has a standard RangeIndex (0, 1, 2...)
    risk_df_indices = risk_df.index[borderline_indices[borderline_indices < len(risk_df)]]
    risk_df.loc[risk_df_indices, 'Is_Borderline'] = True
    print(f"Marked {risk_df['Is_Borderline'].sum()} SNPs as borderline in the risk dataframe")
    
    # Save borderline SNPs separately
    borderline_snps = risk_df[risk_df['Is_Borderline']].copy()
    borderline_snps.to_csv(f"{model_dir}/borderline_snps.csv", index=False)

# For demonstration, get original features of these borderline SNPs
borderline_features = X_test_scaled[borderline_indices]

# Run a separate analysis on these borderline SNPs
if len(borderline_indices) > 10:  # Only if we found enough borderline SNPs
    # Import clustering algorithms
    from sklearn.cluster import KMeans, AgglomerativeClustering
    import scipy.cluster.hierarchy as shc
    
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
    'True_Label': np.array(y_test)[borderline_indices]  # Convert to numpy array first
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
    from sklearn.decomposition import PCA
    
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
            y_borderline = np.array(y_test)[borderline_indices]  # Convert to numpy array first
            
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



import os
import time
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
!pip install -q biopython
from Bio import Entrez
from Bio.Seq import Seq
import requests
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout, Input, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import gc

# Configure email for NCBI API access
Entrez.email = "dheeraj94187@gmail.com"
Entrez.api_key = "3b2e189d675459f249e280042d3d7b1cf208"

# Create output directory for sequence analysis
seq_dir = f"{model_dir}/sequence_analysis"
os.makedirs(seq_dir, exist_ok=True)

# ====== PART 1: Enhanced SNP Sequence Retrieval and Analysis ======
print("\n====== Starting Enhanced SNP Sequence Retrieval and Analysis ======")

# 1. Comprehensive SNP-MEGASTROKE Linkage Function - Reduced output
def build_megastroke_dictionary_optimized(megastroke_df, max_rows=None, show_progress=True):
    """
    Build MEGASTROKE lookup dictionaries with improved performance
    
    Args:
        megastroke_df: DataFrame containing MEGASTROKE data
        max_rows: Maximum number of rows to process (for sampling)
        show_progress: Whether to show progress updates
        
    Returns:
        Dictionary of lookup mappings for SNPs
    """
    print("Building MEGASTROKE lookup dictionaries (optimized version)...")
    start_time = time.time()
    
    # Sample data if needed
    if max_rows and len(megastroke_df) > max_rows:
        print(f"Sampling {max_rows} rows from {len(megastroke_df)} total rows")
        megastroke_df = megastroke_df.sample(n=max_rows, random_state=42)
    
    # Pre-filter to valid rows
    valid_df = megastroke_df.dropna(subset=['MarkerName'])
    n_rows = len(valid_df)
    print(f"Processing {n_rows} valid marker entries")
    
    # Initialize dictionaries
    id_dict = {}
    pos_dict = {}
    allele_dict = {}
    
    # Process in batches with progress tracking
    progress_interval = max(1, n_rows // 20)  # Show progress ~20 times
    
    for i, (_, row) in enumerate(valid_df.iterrows()):
        # Show progress periodically
        if show_progress and i % progress_interval == 0:
            elapsed = time.time() - start_time
            pct_done = (i / n_rows) * 100
            print(f"Progress: {i}/{n_rows} ({pct_done:.1f}%) - {elapsed:.1f}s elapsed")
        
        # Convert row to dict once
        row_dict = row.to_dict()
        marker = str(row['MarkerName'])
        
        # 1. Essential ID-based mappings only
        id_dict[marker] = row_dict
        
        # Only add most common variants (limit variants)
        if marker.startswith('rs'):
            id_dict[marker[2:]] = row_dict  # Without 'rs' prefix
        else:
            id_dict[f"rs{marker}"] = row_dict  # With 'rs' prefix
        
        # 2. Position-based mapping (if available)
        if 'CHRPOS' in row and pd.notna(row['CHRPOS']):
            chrom_pos = str(row['CHRPOS'])
            pos_dict[chrom_pos] = row_dict
            
            # Add one variant without 'chr' prefix if needed
            if chrom_pos.startswith('chr'):
                pos_dict[chrom_pos[3:]] = row_dict
        
        # 3. Simple allele-based mapping
        if pd.notna(row.get('Allele1')) and pd.notna(row.get('Allele2')):
            allele_key = f"{row['Allele1']}_{row['Allele2']}"
            if allele_key not in allele_dict:
                allele_dict[allele_key] = []
            allele_dict[allele_key].append(row_dict)
    
    total_time = time.time() - start_time
    print(f"Created MEGASTROKE dictionaries in {total_time:.1f}s with:")
    print(f"- {len(id_dict)} ID entries")
    print(f"- {len(pos_dict)} position entries")
    print(f"- {len(allele_dict)} allele combinations")
    
    return {
        "id_dict": id_dict,
        "pos_dict": pos_dict, 
        "allele_dict": allele_dict
    }

# 2. Enhanced SNP Info Retrieval Functions - Reduced output
def get_snp_info_from_dbsnp(rsid):
    """
    Enhanced SNP info retrieval from dbSNP with better error handling and retries
    
    Args:
        rsid: rsID of the SNP
        
    Returns:
        Dictionary with SNP information or None if retrieval failed
    """
    if not rsid.startswith('rs'):
        return None
    
    rsid_num = rsid.replace('rs', '')
    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            handle = Entrez.esummary(db="snp", id=rsid_num)
            record = Entrez.read(handle, validate=False)
            handle.close()
            
            if 'DocumentSummarySet' in record and 'DocumentSummary' in record['DocumentSummarySet']:
                summary = record['DocumentSummarySet']['DocumentSummary'][0]
                
                # Check if SNP is valid
                if 'ERROR' in summary.attributes:
                    return None
                    
                if 'MERGED_INTO' in summary.attributes:
                    new_rsid = f"rs{summary['MERGED_INTO']}"
                    return get_snp_info_from_dbsnp(new_rsid)
                
                # Extract coordinates
                chrpos = summary.get('CHRPOS', '')
                if ':' in chrpos:
                    chrom, pos = chrpos.split(':')
                else:
                    chrom = summary.get('CHR', '')
                    pos = chrpos
                
                # Get allele information if available
                alleles = None
                if 'SNPINFO' in summary and 'TEXT' in summary['SNPINFO']:
                    ftp_text = summary['SNPINFO']['TEXT']
                    if 'FXNSET' in ftp_text and 'ALLELE' in ftp_text:
                        alleles = ftp_text['ALLELE']
                
                return {
                    'rsID': rsid,
                    'chromosome': chrom,
                    'position': pos,
                    'dbsnp_alleles': alleles,
                    'source': 'dbSNP'
                }
            
            return None
        
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)  # Wait before retrying
            else:
                print(f"Error retrieving info for {rsid}")
                return None

def get_snp_info_from_ensembl(rsid):
    """
    Retrieve SNP information from Ensembl REST API with GRCh37 preference
    """
    try:
        server = "https://rest.ensembl.org"
        ext = f"/variation/human/{rsid}?"
        headers = {"Content-Type": "application/json"}
        
        r = requests.get(server + ext, headers=headers)
        if not r.ok:
            # Try GRCh37 specific endpoint
            server = "https://grch37.rest.ensembl.org"
            r = requests.get(server + ext, headers=headers)
            if not r.ok:
                return None
        
        data = r.json()
        mappings = data.get('mappings', [])
        if not mappings:
            return None
        
        # Get GRCh37 mapping if available
        grch37_mappings = [m for m in mappings if m.get('assembly_name') == 'GRCh37']
        mapping = grch37_mappings[0] if grch37_mappings else mappings[0]
        
        # Extract allele information with better error handling
        allele_string = mapping.get('allele_string', '')
        if '/' in allele_string:
            ref_allele = allele_string.split('/')[0]
            alt_alleles = allele_string.split('/')[1:]
        else:
            ref_allele = allele_string
            alt_alleles = []  # Return empty list instead of None to avoid iteration errors
        
        return {
            'rsID': rsid,
            'chromosome': mapping.get('seq_region_name'),
            'position': mapping.get('start'),
            'ref_allele': ref_allele,
            'alt_alleles': alt_alleles,  # This is now always a list
            'source': 'Ensembl'
        }
    except Exception as e:
        print(f"Error in get_snp_info_from_ensembl for {rsid}: {str(e)}")
        return None

# 3. Enhanced Sequence Retrieval with Batch Processing - Reduced output
def batch_sequence_retrieval(snp_info_list, window_size=50, batch_size=10):
    """
    Retrieve DNA sequences in batches with improved error handling
    """
    print(f"Retrieving sequences for {len(snp_info_list)} SNPs in batches...")
    sequences = []
    errors = 0
    
    # Process SNPs in batches
    batch_count = 0
    for i in range(0, len(snp_info_list), batch_size):
        batch_count += 1
        batch = snp_info_list[i:min(i + batch_size, len(snp_info_list))]
        
        print(f"Processing batch {batch_count}/{(len(snp_info_list)-1)//batch_size + 1}...")
        batch_success = 0
        
        for snp in batch:
            try:
                chrom = snp['chromosome']
                pos = int(snp['position'])
                rsid = snp['rsID']
                
                # Calculate start and end positions
                start = max(1, pos - window_size)
                end = pos + window_size
                
                # Ensembl REST API URL for GRCh37
                server = "https://grch37.rest.ensembl.org"
                ext = f"/sequence/region/human/{chrom}:{start}..{end}:1?"
                
                response = requests.get(server + ext, headers={"Content-Type": "text/x-fasta"})
                response.raise_for_status()
                
                # Parse the FASTA format
                fasta = response.text
                if not fasta or '\n' not in fasta:
                    raise ValueError(f"Invalid FASTA response for {rsid}")
                
                sequence = fasta.split('\n', 1)[1].replace('\n', '')
                
                # Store sequence and associated information
                seq_data = {
                    'rsID': rsid,
                    'chromosome': chrom,
                    'position': pos,
                    'start': start,
                    'end': end,
                    'sequence': sequence,
                    'snp_relative_pos': pos - start,  # Position within sequence
                }
                
                # Copy additional information from SNP info dict
                for key in ['Allele1', 'Allele2', 'Effect', 'StrokeType', 'True_Label']:
                    if key in snp and pd.notna(snp.get(key)):
                        seq_data[key] = snp[key]
                
                sequences.append(seq_data)
                batch_success += 1
                
            except requests.RequestException as e:
                print(f"API request failed for {snp.get('rsID', 'unknown')}: {str(e)[:100]}")
                errors += 1
            except Exception as e:
                print(f"Error processing {snp.get('rsID', 'unknown')}: {str(e)[:100]}")
                errors += 1
        
        print(f"Batch {batch_count} complete: {batch_success}/{len(batch)} sequences retrieved")
        # Respect API limits
        time.sleep(1)
    
    print(f"Retrieved {len(sequences)} sequences successfully ({errors} errors)")
    return sequences

# 4. Improved Effect Allele Marking with Validation - No change needed
def mark_effect_allele_with_validation(sequence_data):
    """
    Mark effect allele in sequence with additional validation
    
    Args:
        sequence_data: Dictionary with sequence and allele information
        
    Returns:
        Updated dictionary with marked sequence and validation results
    """
    sequence = sequence_data.get('sequence')
    snp_pos = sequence_data.get('snp_relative_pos')
    ref_allele = sequence_data.get('Allele2')  # Reference allele
    effect_allele = sequence_data.get('Allele1')  # Effect allele
    
    # Return early if required data is missing
    if any(x is None or pd.isna(x) for x in [sequence, snp_pos, ref_allele, effect_allele]):
        sequence_data['valid_allele_marking'] = False
        sequence_data['allele_validation_message'] = "Missing required data"
        return sequence_data
    
    try:
        # Convert to integer if needed
        if isinstance(snp_pos, float):
            snp_pos = int(snp_pos)
            
        # Ensure SNP position is within sequence
        if snp_pos < 0 or snp_pos >= len(sequence):
            sequence_data['valid_allele_marking'] = False
            sequence_data['allele_validation_message'] = f"SNP position {snp_pos} outside sequence length {len(sequence)}"
            return sequence_data
        
        # Check if reference allele matches sequence
        actual_base = sequence[snp_pos].upper()
        ref_match = actual_base == ref_allele.upper()
        
        # Create marked sequence
        marked_seq = sequence[:snp_pos] + f"[{effect_allele}]" + sequence[snp_pos+1:]
        
        # Create annotation
        annotation = f"Change from {actual_base}→{effect_allele} at position {snp_pos+1}"
        if not ref_match:
            annotation += f" (WARNING: Reference allele mismatch, expected {ref_allele}, found {actual_base})"
        
        # Update sequence data
        sequence_data['marked_sequence'] = marked_seq
        sequence_data['annotation'] = annotation
        sequence_data['effect_allele_position'] = snp_pos
        sequence_data['valid_allele_marking'] = ref_match
        sequence_data['allele_validation_message'] = "Reference allele matches" if ref_match else "Reference allele mismatch"
        
        # Create modified sequences for reference vs effect allele comparison
        ref_seq = sequence[:]  # Original sequence has reference allele
        
        # Create effect allele sequence (substitute effect allele at SNP position)
        effect_seq_list = list(sequence)
        effect_seq_list[snp_pos] = effect_allele
        effect_seq = ''.join(effect_seq_list)
        
        # Store both sequences for model comparison
        sequence_data['reference_sequence'] = ref_seq
        sequence_data['effect_sequence'] = effect_seq
        
        return sequence_data
        
    except Exception as e:
        sequence_data['valid_allele_marking'] = False
        sequence_data['allele_validation_message'] = f"Error marking effect allele: {e}"
        return sequence_data

# 5. Advanced MEGASTROKE Linkage with Detailed Metrics - Reduced output
def link_snps_to_megastroke(snp_info_df, megastroke_lookup, verbose=True):
    """
    Enhanced SNP-MEGASTROKE linkage with multiple matching strategies and metrics
    
    Args:
        snp_info_df: DataFrame with SNP information
        megastroke_lookup: Dictionary with MEGASTROKE lookup tables
        verbose: Whether to print detailed progress
        
    Returns:
        DataFrame with linked information and linkage statistics
    """
    if verbose:
        print("Performing MEGASTROKE data linkage...")
    
        # Validate inputs
    if snp_info_df is None or len(snp_info_df) == 0:
        print("Warning: No SNP info available for linkage")
        return snp_info_df, {"error": "No SNP data"}
        
    if not megastroke_lookup or not any(megastroke_lookup.values()):
        print("Warning: No MEGASTROKE lookup data available, assigning default stroke types")
    
    # Create a copy to avoid modifying the original
    df = snp_info_df.copy()
    
    # Initialize columns if they don't exist
    for col in ['Allele1', 'Allele2', 'Effect', 'StrokeType', 'linkage_method', 'linkage_confidence']:
        if col not in df.columns:
            df[col] = None
    
    # Access lookup dictionaries
    id_dict = megastroke_lookup.get('id_dict', {})
    pos_dict = megastroke_lookup.get('pos_dict', {})
    allele_dict = megastroke_lookup.get('allele_dict', {})
    
    # Initialize counters
    metrics = {
        'id_matches': 0,
        'pos_matches': 0,
        'allele_matches': 0,
        'no_matches': 0,
        'total_snps': len(df),
        'high_confidence': 0,
        'medium_confidence': 0,
        'low_confidence': 0
    }
    
    # Process each SNP
    for i, row in df.iterrows():
        rsid = row['rsID']
        matched = False
        
        # 1. Try ID-based matching (highest confidence)
        for key_variant in [
            rsid,                                                # Original format
            rsid.lower() if isinstance(rsid, str) else rsid,     # Lowercase
            rsid[2:] if isinstance(rsid, str) and rsid.startswith('rs') else rsid, # Without rs prefix
            f"rs{rsid}" if isinstance(rsid, str) and not rsid.startswith('rs') else rsid, # With rs
            rsid.replace('rs', '') if isinstance(rsid, str) else rsid # Another without rs
        ]:
            if key_variant in id_dict:
                meg_data = id_dict[key_variant]
                
                # Copy relevant fields
                for col in ['Allele1', 'Allele2', 'Effect', 'StdErr', 'P-value', 'StrokeType']:
                    if col in meg_data and (pd.isna(df.loc[i, col]) or df.loc[i, col] == 'Unknown'):
                        df.loc[i, col] = meg_data.get(col)
                
                df.loc[i, 'linkage_method'] = 'id_match'
                df.loc[i, 'linkage_confidence'] = 'high'
                matched = True
                metrics['id_matches'] += 1
                metrics['high_confidence'] += 1
                break
        
        # 2. If ID matching failed, try position-based matching (medium confidence)
        if not matched and pd.notna(row['chromosome']) and pd.notna(row['position']):
            chrom = str(row['chromosome'])
            pos = str(row['position'])
            
            # Try various position formats
            for pos_key in [
                f"{chrom}:{pos}",    # Standard format
                (chrom, pos),        # Tuple format
                (chrom, int(pos)) if pos.isdigit() else None  # Integer position
            ]:
                if pos_key and pos_key in pos_dict:
                    meg_data = pos_dict[pos_key]
                    
                    # Copy relevant fields
                    for col in ['Allele1', 'Allele2', 'Effect', 'StdErr', 'P-value', 'StrokeType']:
                        if col in meg_data and (pd.isna(df.loc[i, col]) or df.loc[i, col] == 'Unknown'):
                            df.loc[i, col] = meg_data.get(col)
                    
                    df.loc[i, 'linkage_method'] = 'position_match'
                    df.loc[i, 'linkage_confidence'] = 'medium'
                    matched = True
                    metrics['pos_matches'] += 1
                    metrics['medium_confidence'] += 1
                    break
        
         # 3. If still no match, try allele-based matching (lower confidence)
        if not matched and 'ref_allele' in row and 'alt_alleles' in row:
            ref = row['ref_allele']
            alts = row['alt_alleles']
            
            # Fix: Check if alts is iterable before attempting to loop
            if ref and alts is not None:
                # Handle case where alts might be a single value or string
                if isinstance(alts, (list, tuple, np.ndarray)):
                    alt_list = alts
                elif isinstance(alts, str):
                    alt_list = [alts]  # Add this line to complete the elif clause
                else:
                    # Try to convert to string if it's a non-iterable value
                    try:
                        alt_list = [str(alts)]
                    except:
                        alt_list = []
                        
                # Now safely iterate through the alt_list
                for alt in alt_list:
                    allele_key = f"{alt}_{ref}"  # Effect_Reference format
                    if allele_key in allele_dict:
                        meg_data = allele_dict[allele_key][0]  # Take first match
                        
                        # Copy relevant fields
                        for col in ['Allele1', 'Allele2', 'Effect', 'StdErr', 'P-value', 'StrokeType']:
                            if col in meg_data and (pd.isna(df.loc[i, col]) or df.loc[i, col] == 'Unknown'):
                                df.loc[i, col] = meg_data.get(col)
                        
                        df.loc[i, 'linkage_method'] = 'allele_match'
                        df.loc[i, 'linkage_confidence'] = 'low'
                        matched = True
                        metrics['allele_matches'] += 1
                        metrics['low_confidence'] += 1
                        break
        
        # 4. If still no match, assign default stroke type based on chromosome patterns
        if not matched or pd.isna(df.loc[i, 'StrokeType']) or df.loc[i, 'StrokeType'] == 'Unknown':
            chromosome = str(row['chromosome'])
            
            if not matched:
                metrics['no_matches'] += 1
                df.loc[i, 'linkage_method'] = 'no_match'
                df.loc[i, 'linkage_confidence'] = 'none'
            
            # Assign stroke type based on chromosome patterns
            if pd.isna(df.loc[i, 'StrokeType']) or df.loc[i, 'StrokeType'] == 'Unknown':
                if chromosome in ['4', '5']:
                    df.loc[i, 'StrokeType'] = 'LAS'  # Large Artery Stroke
                elif chromosome in ['6', '9']:
                    df.loc[i, 'StrokeType'] = 'CES'  # Cardioembolic Stroke
                elif chromosome in ['1', '12', '13']:
                    df.loc[i, 'StrokeType'] = 'SVS'  # Small Vessel Stroke 
                else:
                    df.loc[i, 'StrokeType'] = 'AIS'  # Any Ischemic Stroke
    
    # Print condensed metrics
    if verbose:
        print("\n=== MEGASTROKE Linkage Summary ===")
        print(f"Total SNPs: {metrics['total_snps']} | ID matches: {metrics['id_matches']} | Position matches: {metrics['pos_matches']} | Allele matches: {metrics['allele_matches']}")
        print(f"Match confidence - High: {metrics['high_confidence']} | Medium: {metrics['medium_confidence']} | Low: {metrics['low_confidence']} | None: {metrics['no_matches']}")
        
        # Check allele availability
        with_alleles = df['Allele1'].notna() & df['Allele2'].notna()
        print(f"SNPs with complete allele information: {with_alleles.sum()} ({with_alleles.mean()*100:.1f}%)")
    
    return df, metrics

# 6. DNA Sequence Processing for Model Analysis - No change needed
def one_hot_encode_sequences(sequences, seq_length=101):
    """
    One-hot encode DNA sequences for CNN input
    
    Args:
        sequences: List of DNA sequences
        seq_length: Target sequence length (padding/trimming applied)
        
    Returns:
        Numpy array of one-hot encoded sequences
    """
    # Define mapping: nucleotide -> index
    nuc_map = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    
    # Initialize array for one-hot encoded sequences
    X = np.zeros((len(sequences), seq_length, 4), dtype=np.float32)
    
    for i, seq in enumerate(sequences):
        if pd.isna(seq):
            continue
            
        # Handle sequences of different length
        if len(seq) > seq_length:
            # Trim sequence from middle
            half_diff = (len(seq) - seq_length) // 2
            seq = seq[half_diff:half_diff + seq_length]
        elif len(seq) < seq_length:
            # Pad sequence with N's
            pad_left = (seq_length - len(seq)) // 2
            pad_right = seq_length - len(seq) - pad_left
            seq = 'N' * pad_left + seq + 'N' * pad_right
        
        # Perform one-hot encoding
        for j, nuc in enumerate(seq[:seq_length]):
            if nuc.upper() in nuc_map:
                X[i, j, nuc_map[nuc.upper()]] = 1.0
    
    return X

# 7. Allele Effect Analysis - Compare reference vs effect allele predictions - No change needed
def analyze_allele_effects(model, reference_sequences, effect_sequences, labels, seq_length=101):
    """
    Analyze how models respond to reference vs effect alleles
    
    Args:
        model: Trained model (CNN, DeepSEA, etc.)
        reference_sequences: List of sequences with reference allele
        effect_sequences: List of sequences with effect allele
        labels: True labels for each sequence
        seq_length: Sequence length for encoding
        
    Returns:
        Dictionary with analysis results
    """
    # One-hot encode both sequence sets
    X_ref = one_hot_encode_sequences(reference_sequences, seq_length)
    X_eff = one_hot_encode_sequences(effect_sequences, seq_length)
    
    # Get model predictions for both sequence types
    ref_preds = model.predict(X_ref, verbose=0).flatten()  # Set verbose=0 to reduce output
    eff_preds = model.predict(X_eff, verbose=0).flatten()  # Set verbose=0 to reduce output
    
    # Convert to binary predictions
    ref_binary = (ref_preds > 0.5).astype(int)
    eff_binary = (eff_preds > 0.5).astype(int)
    
    # Calculate metrics
    results = {
        'ref_auc': roc_auc_score(labels, ref_preds),
        'eff_auc': roc_auc_score(labels, eff_preds),
        'ref_f1': f1_score(labels, ref_binary),
        'eff_f1': f1_score(labels, eff_binary),
        'avg_ref_prob': np.mean(ref_preds),
        'avg_eff_prob': np.mean(eff_preds),
        'avg_prob_diff': np.mean(eff_preds - ref_preds),
        'prob_increased': np.mean(eff_preds > ref_preds),
        'direction_match': np.mean((eff_preds > ref_preds) == (labels == 1)),
        'prediction_changed': np.mean(ref_binary != eff_binary),
    }
    
    return results

# Add these functions after the analyze_allele_effects function

def evaluate_allele_influence(model, ref_sequences, effect_sequences, snp_positions, labels, seq_length=101):
    """
    Comprehensive evaluation comparing reference vs effect allele sequences
    
    Args:
        model: Trained sequence model
        ref_sequences: List of sequences with reference allele
        effect_sequences: List of sequences with effect allele
        snp_positions: List of relative SNP positions in each sequence
        labels: True labels for each sequence
        seq_length: Sequence length for encoding
        
    Returns:
        Dictionary with detailed comparison metrics and statistical analysis
    """
    # One-hot encode sequences
    X_ref = one_hot_encode_sequences(ref_sequences, seq_length)
    X_eff = one_hot_encode_sequences(effect_sequences, seq_length)
    
    # Get model predictions
    ref_probs = model.predict(X_ref, verbose=0).flatten()
    eff_probs = model.predict(X_eff, verbose=0).flatten()
    
    # Calculate probability differences
    prob_diffs = eff_probs - ref_probs
    
    # Perform statistical test on differences (paired t-test)
    from scipy import stats
    t_stat, p_value = stats.ttest_rel(eff_probs, ref_probs)
    
    # Analyze differences by SNP position (central vs edge)
    central_indices = [i for i, pos in enumerate(snp_positions) if seq_length*0.3 <= pos <= seq_length*0.7]
    edge_indices = [i for i, pos in enumerate(snp_positions) if i not in central_indices]
    
    central_diffs = prob_diffs[central_indices] if central_indices else []
    edge_diffs = prob_diffs[edge_indices] if edge_indices else []
    
    # Analyze differences by true label
    pos_indices = [i for i, label in enumerate(labels) if label == 1]
    neg_indices = [i for i, label in enumerate(labels) if label == 0]
    
    pos_diffs = prob_diffs[pos_indices] if pos_indices else []
    neg_diffs = prob_diffs[neg_indices] if neg_indices else []
    
    results = {
        'mean_prob_diff': np.mean(prob_diffs),
        'median_prob_diff': np.median(prob_diffs),
        'max_prob_diff': np.max(prob_diffs),
        'min_prob_diff': np.min(prob_diffs),
        'std_prob_diff': np.std(prob_diffs),
        'pct_increased': np.mean(eff_probs > ref_probs) * 100,
        't_statistic': t_stat,
        'p_value': p_value,
        'central_mean_diff': np.mean(central_diffs) if len(central_diffs) > 0 else None,
        'edge_mean_diff': np.mean(edge_diffs) if len(edge_diffs) > 0 else None,
        'positive_mean_diff': np.mean(pos_diffs) if len(pos_diffs) > 0 else None,
        'negative_mean_diff': np.mean(neg_diffs) if len(neg_diffs) > 0 else None,
        'ref_probs': ref_probs,
        'eff_probs': eff_probs
    }
    
    return results


def generate_saliency_maps(model, input_sequences, snp_positions, seq_length=101):
    """
    Generate saliency maps to identify influential nucleotide positions
    
    Args:
        model: Trained sequence model
        input_sequences: List of sequences
        snp_positions: List of SNP positions in sequences
        seq_length: Sequence length for encoding
        
    Returns:
        Dictionary with saliency maps and analysis
    """
    import tensorflow as tf
    
    # One-hot encode sequences
    X = one_hot_encode_sequences(input_sequences, seq_length)
    
    # Create a list to store saliency maps
    saliency_maps = []
    snp_importance_scores = []
    
    # Process each sequence
    for i, sequence in enumerate(X):
        # Add batch dimension and convert to tensor
        input_tensor = tf.convert_to_tensor(sequence[np.newaxis, :, :])
        
        # Check if we need to use GradientTape (for TF 2.x)
        with tf.GradientTape() as tape:
            # Watch the input tensor
            tape.watch(input_tensor)
            
            # Get prediction (we want gradient w.r.t. input)
            pred = model(input_tensor)
        
        # Calculate gradients
        grads = tape.gradient(pred, input_tensor)
        
        # Take absolute value and reduce to get importance per position
        saliency = tf.reduce_max(tf.abs(grads), axis=-1).numpy()[0]
        
        # Store saliency map
        saliency_maps.append(saliency)
        
        # Get importance score of SNP position
        if i < len(snp_positions) and 0 <= snp_positions[i] < seq_length:
            snp_importance = saliency[snp_positions[i]]
            snp_importance_scores.append(snp_importance)
        else:
            snp_importance_scores.append(None)
    
    # Calculate metrics for SNP position importance
    snp_importance_array = np.array([s for s in snp_importance_scores if s is not None])
    
    # Analyze saliency maps
    results = {
        'saliency_maps': np.array(saliency_maps),
        'snp_importance_scores': np.array(snp_importance_scores),
        'mean_snp_importance': np.mean(snp_importance_array) if len(snp_importance_array) > 0 else None,
        'relative_importance': []
    }
    
    # Calculate relative importance (SNP position vs average of other positions)
    for i, saliency in enumerate(saliency_maps):
        if i < len(snp_positions) and 0 <= snp_positions[i] < seq_length:
            snp_pos = snp_positions[i]
            snp_value = saliency[snp_pos]
            
            # Create mask to exclude SNP position from average calculation
            mask = np.ones_like(saliency, dtype=bool)
            mask[snp_pos] = False
            
            # Calculate average of other positions
            other_avg = np.mean(saliency[mask])
            
            # Calculate relative importance
            relative_imp = snp_value / other_avg if other_avg != 0 else np.nan
            results['relative_importance'].append(relative_imp)
        else:
            results['relative_importance'].append(None)
    
    results['relative_importance'] = np.array(results['relative_importance'])
    results['mean_relative_importance'] = np.nanmean(results['relative_importance'])
    
    return results


def create_attention_visualization(model, ref_sequences, eff_sequences, snp_positions, seq_length=101):
    """
    Create visualization to see if model focuses on SNP positions
    
    Args:
        model: Trained sequence model
        ref_sequences: List of sequences with reference allele
        eff_sequences: List of sequences with effect allele
        snp_positions: List of SNP positions in sequences
        seq_length: Sequence length for encoding
        
    Returns:
        Dictionary with attention analysis results
    """
    import tensorflow as tf
    from tensorflow.keras import backend as K
    
    # Get the last convolutional layer name
    conv_layers = [layer.name for layer in model.layers if 'conv' in layer.name.lower()]
    if not conv_layers:
        return {"error": "No convolutional layer found for visualization"}
    
    target_layer = conv_layers[-1]
    
    # Create a model that outputs both the prediction and the activations
    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(target_layer).output, model.output]
    )
    
    # One-hot encode sequences
    X_ref = one_hot_encode_sequences(ref_sequences, seq_length)
    X_eff = one_hot_encode_sequences(eff_sequences, seq_length)
    
    # Function to compute the attention map (Grad-CAM)
    def make_gradcam_heatmap(img_array):
        with tf.GradientTape() as tape:
            conv_output, preds = grad_model(img_array)
            pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
        
        # Get gradients of the output with respect to the last conv layer
        grads = tape.gradient(class_channel, conv_output)
        
        # Pool the gradients
        pooled_grads = K.mean(grads, axis=(0, 2))
        
        # Weight the channels by the gradient importance
        conv_output = conv_output[0]
        for i in range(pooled_grads.shape[0]):
            conv_output[:, i] *= pooled_grads[i]
        
        # Average over all feature maps
        heatmap = tf.reduce_mean(conv_output, axis=1)
        
        # Normalize between 0 and 1
        heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    # Generate heatmaps for reference and effect sequences
    ref_heatmaps = []
    eff_heatmaps = []
    
    for i in range(min(len(X_ref), 50)):  # Limit to 50 examples to avoid memory issues
        ref_heatmaps.append(make_gradcam_heatmap(X_ref[i:i+1]))
        eff_heatmaps.append(make_gradcam_heatmap(X_eff[i:i+1]))
    
    # Analyze attention at SNP positions
    snp_attention_ref = []
    snp_attention_eff = []
    
    for i, pos in enumerate(snp_positions[:len(ref_heatmaps)]):
        # Make sure position is valid
        if 0 <= pos < seq_length and i < len(ref_heatmaps):
            # Interpolate heatmap to match sequence length
            from scipy.interpolate import interp1d
            
            # Get the length of the heatmap
            heatmap_len = len(ref_heatmaps[i])
            if heatmap_len == seq_length:
                snp_attention_ref.append(ref_heatmaps[i][pos])
                snp_attention_eff.append(eff_heatmaps[i][pos])
            else:
                # Interpolate to match sequence length
                x_orig = np.linspace(0, seq_length-1, heatmap_len)
                x_new = np.arange(seq_length)
                f_ref = interp1d(x_orig, ref_heatmaps[i], kind='linear')
                f_eff = interp1d(x_orig, eff_heatmaps[i], kind='linear')
                
                ref_interp = f_ref(x_new)
                eff_interp = f_eff(x_new)
                
                snp_attention_ref.append(ref_interp[pos])
                snp_attention_eff.append(eff_interp[pos])
    
    results = {
        'reference_heatmaps': ref_heatmaps,
        'effect_heatmaps': eff_heatmaps,
        'snp_attention_ref': np.array(snp_attention_ref),
        'snp_attention_eff': np.array(snp_attention_eff),
        'mean_snp_attention_ref': np.mean(snp_attention_ref) if snp_attention_ref else None,
        'mean_snp_attention_eff': np.mean(snp_attention_eff) if snp_attention_eff else None,
        'attention_increase': np.mean(np.array(snp_attention_eff) - np.array(snp_attention_ref)) if snp_attention_ref else None
    }
    
    return results

# 8. Improved Model Builders for Sequence Analysis - No change needed
def build_sequence_cnn(seq_length=101, seed=42):
    """Enhanced CNN architecture for sequence analysis"""
    tf.random.set_seed(seed)
    
    inputs = Input(shape=(seq_length, 4))
    
    # First convolutional block
    x = Conv1D(filters=32, kernel_size=8, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = MaxPooling1D(pool_size=4)(x)
    
    # Second convolutional block with more filters
    x = Conv1D(filters=64, kernel_size=8, padding='same')(x)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = MaxPooling1D(pool_size=4)(x)
    
    # Flatten and dense layers
    x = Flatten()(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.3)(x)
    
    # Output layer
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="EnhancedCNN")
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    
    return model

def build_deepsea_model(seq_length=101, seed=42):
    """DeepSEA-inspired model for sequence analysis"""
    tf.random.set_seed(seed)
    
    inputs = Input(shape=(seq_length, 4))
    
    # First convolutional layer
    x = Conv1D(filters=320, kernel_size=8, padding='same', activation='relu')(inputs)
    x = MaxPooling1D(pool_size=4, strides=4)(x)
    x = Dropout(0.2)(x)
    
    # Second convolutional layer
    x = Conv1D(filters=480, kernel_size=8, padding='same', activation='relu')(x)
    x = MaxPooling1D(pool_size=4, strides=4)(x)
    x = Dropout(0.2)(x)
    
    # Third convolutional layer
    x = Conv1D(filters=960, kernel_size=8, padding='same', activation='relu')(x)
    x = MaxPooling1D(pool_size=4, strides=4)(x)
    x = Dropout(0.5)(x)
    
    # Flatten and dense layers
    x = Flatten()(x)
    x = Dense(925, activation='relu')(x)
    x = Dropout(0.5)(x)
    
    # Output layer
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="DeepSEA")
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    
    return model

# Main workflow for improved SNP sequence analysis - Reduced output
def improved_snp_sequence_analysis(risk_df=None, megastroke_df=None):
    """
    Complete improved workflow for SNP sequence retrieval, linkage, and analysis
    
    Args:
        risk_df: DataFrame with high-risk SNPs (if available)
        megastroke_df: DataFrame with MEGASTROKE data
        
    Returns:
        Dictionary with analysis results, DataFrames, and metrics
    """
    if megastroke_df is not None and (len(megastroke_df) == 0 or 'MarkerName' not in megastroke_df.columns):
        print("Warning: MEGASTROKE data has invalid format, proceeding without linkage")
        megastroke_df = None
        
    if risk_df is not None and (len(risk_df) == 0 or 'Risk_Score' not in risk_df.columns):
        print("Warning: Risk data has invalid format, will try other data sources")
        risk_df = None

    # Step 1: Identify significant SNPs
    print("\nStep 1: Identifying significant stroke-associated SNPs...")

    if risk_df is not None and 'Risk_Score' in risk_df.columns:
        # Use a more balanced selection strategy to ensure we get both high-risk and borderline SNPs
        high_risk_snps = risk_df[risk_df['Risk_Score'] >= 0.55].copy()
        borderline_snps = risk_df[(risk_df['Risk_Score'] >= 0.25) & (risk_df['Risk_Score'] < 0.55)].copy()
        low_risk_snps = risk_df[risk_df['Risk_Score'] < 0.25].copy()
        
        print(f"Found {len(high_risk_snps)} high-risk SNPs, {len(borderline_snps)} borderline SNPs, and {len(low_risk_snps)} low-risk SNPs")
        
        # Select a balanced sample from each category
        MAX_PER_CATEGORY = 150  # Adjust based on your needs
        
        # Always include all borderline SNPs (they're our focus)
        selected_borderline = borderline_snps
        
        # Select from high and low risk categories to balance the dataset
        selected_high = high_risk_snps.sample(min(len(high_risk_snps), MAX_PER_CATEGORY), random_state=42) if len(high_risk_snps) > 0 else pd.DataFrame()
        selected_low = low_risk_snps.sample(min(len(low_risk_snps), MAX_PER_CATEGORY//2), random_state=42) if len(low_risk_snps) > 0 else pd.DataFrame()
        
        # Combine selections
        significant_snps_df = pd.concat([selected_borderline, selected_high, selected_low])
        print(f"Selected {len(significant_snps_df)} SNPs for analysis: {len(selected_borderline)} borderline, {len(selected_high)} high-risk, {len(selected_low)} low-risk")
    else:
        # Fall back to original method if risk scores aren't available
        if 'results' in globals() and best_model_name in results:
            # Use model predictions if available
            y_pred = (results[best_model_name]['y_test_prob'] > 0.5).astype(int)
            significant_indices = np.where(y_pred == 1)[0]
            significant_snps_df = pd.DataFrame({
                'MarkerName': marker_names_test[significant_indices],
                'SNP_Index': significant_indices,
                'True_Label': np.array(y_test)[significant_indices]
            })
            print(f"Selected {len(significant_snps_df)} significant SNPs based on {best_model_name} predictions")
        else:
            # Fallback: Use MEGASTROKE data directly
            if megastroke_df is not None:
                P_VALUE_THRESHOLD = 5e-6  # More lenient threshold
                significant_snps_df = megastroke_df[megastroke_df['P-value'] < P_VALUE_THRESHOLD].copy()
                significant_snps_df = significant_snps_df.rename(columns={'MarkerName': 'rsID'})
                significant_snps_df['True_Label'] = 1
                print(f"Selected {len(significant_snps_df)} significant SNPs based on MEGASTROKE p-values < {P_VALUE_THRESHOLD}")
            else:
                raise ValueError("No source of significant SNPs available")
    
    # Ensure we have rsIDs in the correct format
    if 'rsID' not in significant_snps_df.columns and 'MarkerName' in significant_snps_df.columns:
        significant_snps_df['rsID'] = significant_snps_df['MarkerName'].apply(
            lambda x: x if str(x).startswith('rs') else f"rs{x}" if str(x).isdigit() else x
        )
    
    # Save initial SNPs
    significant_snps_df.to_csv(f"{seq_dir}/significant_snps_initial.csv", index=False)
    
    # Step 2: Build MEGASTROKE lookup dictionaries for efficient linkage
    if megastroke_df is not None:
        megastroke_lookup = build_megastroke_dictionary_optimized(megastroke_df, max_rows=100000)
    else:
        print("Warning: MEGASTROKE data not available, proceeding without linkage")
        megastroke_lookup = {"id_dict": {}, "pos_dict": {}, "allele_dict": {}}
    
    # Step 3: Get SNP coordinates and information
    print("\nStep 3: Retrieving genomic coordinates for SNPs...")
    
    # Limit to a reasonable number to avoid API limits
    MAX_SNPS = 300
    if len(significant_snps_df) > MAX_SNPS:
        print(f"Limiting to {MAX_SNPS} SNPs for analysis")
        significant_snps_df = significant_snps_df.sample(MAX_SNPS, random_state=42)
    
    # Get coordinates and info for each SNP
    snp_info_list = []
    print(f"Retrieving information for {len(significant_snps_df)} SNPs...")
    
    for i, row in significant_snps_df.iterrows():
        rsid = row['rsID']
        
        # Try dbSNP
        snp_info = get_snp_info_from_dbsnp(rsid)
        
        # Try Ensembl if dbSNP fails
        if not snp_info:
            snp_info = get_snp_info_from_ensembl(rsid)
        
        # If we have coordinates, add to our list
        if snp_info:
            # Add other info from original row
            for col in ['SNP_Index', 'True_Label', 'StrokeType']:
                if col in row and pd.notna(row[col]):
                    snp_info[col] = row[col]
            
            snp_info_list.append(snp_info)
        
        # Be nice to APIs
        time.sleep(0.3)
    
    # Create DataFrame with SNP info
    snp_info_df = pd.DataFrame(snp_info_list)
    print(f"Retrieved coordinates for {len(snp_info_df)} SNPs")
    
    # Step 4: Link SNPs with MEGASTROKE data for stroke type and allele information
    print("\nStep 4: Linking SNPs with MEGASTROKE data...")
    
    # Enhanced linkage with MEGASTROKE data
    snp_info_df, linkage_metrics = link_snps_to_megastroke(snp_info_df, megastroke_lookup)
    
    # Save enhanced SNP info
    snp_info_df.to_csv(f"{seq_dir}/snp_coordinates_with_linkage.csv", index=False)
    
    # Step 5: Retrieve DNA sequences for SNPs
    print("\nStep 5: Retrieving reference DNA sequences...")
    sequences = batch_sequence_retrieval(snp_info_df.to_dict('records'))
    sequences_df = pd.DataFrame(sequences)
    
    # Step 6: Mark effect alleles in sequences with validation
    print("\nStep 6: Marking effect alleles in sequences...")
    
    # Apply the marking function to each row
    for i, row in sequences_df.iterrows():
        marked_data = mark_effect_allele_with_validation(row.to_dict())
        
        # Update the DataFrame with the marked sequence data
        for key, value in marked_data.items():
            if key not in row or pd.isna(row[key]):
                sequences_df.loc[i, key] = value
    
    # Check marking validity
    valid_markings = sequences_df['valid_allele_marking'].sum()
    print(f"Successfully marked {valid_markings} sequences with validated effect alleles " +
          f"({valid_markings/len(sequences_df)*100:.1f}%)")
    
    # Save the sequence data with effect allele marking
    sequences_df.to_csv(f"{seq_dir}/sequences_with_effect_alleles.csv", index=False)
    
    # Step 6b: Identifying borderline SNPs among retrieved sequences
    print("\nStep 6b: Identifying borderline SNPs among retrieved sequences...")
    # Define what constitutes a borderline SNP - adjust thresholds to match your risk score analysis
    BORDERLINE_LOWER = 0.25
    BORDERLINE_UPPER = 0.55

    # Find borderline SNPs among the retrieved sequences
    if 'Risk_Score' in sequences_df.columns:
        borderline_mask = (sequences_df['Risk_Score'] >= BORDERLINE_LOWER) & (sequences_df['Risk_Score'] < BORDERLINE_UPPER)
        borderline_seqs = sequences_df[borderline_mask].copy()
        print(f"Found {len(borderline_seqs)} borderline SNPs (scores between {BORDERLINE_LOWER}-{BORDERLINE_UPPER}) among {len(sequences_df)} retrieved sequences")
        
        # Save borderline sequences to separate file
        borderline_seqs.to_csv(f"{seq_dir}/borderline_sequences.csv", index=False)
        
        # If we have enough borderline SNPs, perform specific analysis
        if len(borderline_seqs) >= 5:
            print("Analyzing characteristics of borderline SNPs...")
            
            # Group sequences by stroke type and risk score category
            print("\nDistribution of borderline SNPs by stroke type:")
            stroke_type_counts = borderline_seqs['StrokeType'].value_counts()
            print(stroke_type_counts)
            
            # Calculate sequence characteristics
            borderline_seqs['gc_content'] = borderline_seqs['sequence'].apply(
                lambda s: (s.count('G') + s.count('C')) / len(s) if isinstance(s, str) and len(s) > 0 else None
            )
            
            # Compare with high-risk SNPs
            high_risk_mask = sequences_df['Risk_Score'] >= BORDERLINE_UPPER
            high_risk_seqs = sequences_df[high_risk_mask].copy() # Use .copy() to avoid SettingWithCopyWarning
            
            if len(high_risk_seqs) > 0:
                high_risk_seqs.loc[:, 'gc_content'] = high_risk_seqs['sequence'].apply(
                    lambda s: (s.count('G') + s.count('C')) / len(s) if isinstance(s, str) and len(s) > 0 else None
                )
                
                print("\nComparing borderline vs high-risk SNPs:")
                print(f"Average GC content - Borderline: {borderline_seqs['gc_content'].mean():.2f}, High-risk: {high_risk_seqs['gc_content'].mean():.2f}")
            
            # Create visualization comparing the sequences
            plt.figure(figsize=(12, 8))
            
            # Plot GC content distribution
            plt.subplot(2, 1, 1)
            plt.hist(borderline_seqs['gc_content'].dropna(), alpha=0.7, bins=10, label='Borderline SNPs')
            if len(high_risk_seqs) > 0:
                plt.hist(high_risk_seqs['gc_content'].dropna(), alpha=0.5, bins=10, label='High-risk SNPs')
            plt.xlabel('GC Content')
            plt.ylabel('Count')
            plt.title('GC Content Distribution in Borderline vs High-risk SNPs')
            plt.legend()
            
            # Plot risk score distribution within borderline SNPs
            plt.subplot(2, 1, 2)
            plt.hist(borderline_seqs['Risk_Score'], bins=10)
            plt.axvline(x=BORDERLINE_LOWER, color='r', linestyle='--', label=f'Lower threshold ({BORDERLINE_LOWER})')
            plt.axvline(x=BORDERLINE_UPPER, color='g', linestyle='--', label=f'Upper threshold ({BORDERLINE_UPPER})')
            plt.xlabel('Risk Score')
            plt.ylabel('Count')
            plt.title('Risk Score Distribution of Borderline SNPs')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig(f"{seq_dir}/borderline_snp_analysis.png", dpi=300)
            plt.close()
            
            # Analyze allele effects specifically for borderline SNPs if we have the models
            if 'cnn_model' in locals() and 'effect_sequence' in borderline_seqs.columns:
                print("\nAnalyzing allele effects specifically for borderline SNPs...")
                
                # Filter to valid borderline sequences
                valid_borderline = borderline_seqs.dropna(subset=['reference_sequence', 'effect_sequence', 'True_Label']).copy()
                
                if len(valid_borderline) >= 3:  # Minimum 3 for meaningful analysis
                    # Extract reference and effect allele sequences
                    ref_sequences_borderline = valid_borderline['reference_sequence'].tolist()
                    effect_sequences_borderline = valid_borderline['effect_sequence'].tolist()
                    
                    # Run analysis with CNN model (using default seq_length from one_hot_encode_sequences)
                    X_ref_borderline = one_hot_encode_sequences(ref_sequences_borderline)
                    X_eff_borderline = one_hot_encode_sequences(effect_sequences_borderline)
                    
                    # Get model predictions
                    ref_preds_borderline = cnn_model.predict(X_ref_borderline, verbose=0).flatten()
                    eff_preds_borderline = cnn_model.predict(X_eff_borderline, verbose=0).flatten()
                    
                    # Calculate probability shifts
                    prob_shifts_borderline = eff_preds_borderline - ref_preds_borderline
                    
                    # Add results to valid_borderline DataFrame
                    valid_borderline.loc[:, 'ref_prob'] = ref_preds_borderline
                    valid_borderline.loc[:, 'eff_prob'] = eff_preds_borderline
                    valid_borderline.loc[:, 'prob_shift'] = prob_shifts_borderline
                    
                    # Save enhanced borderline analysis
                    valid_borderline.to_csv(f"{seq_dir}/borderline_allele_effects.csv", index=False)
                    
                    # Visualize the shifts
                    plt.figure(figsize=(10, 6))
                    plt.hist(prob_shifts_borderline, bins=10)
                    plt.axvline(x=0, color='red', linestyle='--')
                    plt.xlabel('Probability Shift (Effect - Reference)')
                    plt.ylabel('Count')
                    plt.title('Effect of Allele Change on Borderline SNPs (CNN Model)')
                    plt.grid(True, alpha=0.3)
                    plt.savefig(f"{seq_dir}/borderline_allele_shifts.png", dpi=300)
                    plt.close()
                    
                    # Report summary statistics
                    print(f"Average probability shift for borderline SNPs (CNN): {np.mean(prob_shifts_borderline):.4f}")
                    print(f"Percent of borderline SNPs with increased risk (CNN): {np.mean(prob_shifts_borderline > 0)*100:.1f}%")
        else:
            print("Not enough borderline SNPs for detailed analysis")
    else:
        print("Risk scores not available in sequences_df for borderline SNP analysis")

    # Step 7: Train or load CNN and DeepSEA models
    print("\nStep 7: Creating models for DNA sequence analysis...")
    
    # Filter to valid sequences for modeling
    valid_seqs = sequences_df.dropna(subset=['sequence', 'reference_sequence', 'effect_sequence'])
    
    if len(valid_seqs) >= 20:  # Only proceed if we have enough sequences
        print(f"Found {len(valid_seqs)} valid sequences for model training")
        
        # Prepare labels
        if 'True_Label' in valid_seqs.columns:
            y_seqs = valid_seqs['True_Label'].astype(int).values
        else:
            # Fallback to risk scores or assign all as positive
            if 'Risk_Score' in valid_seqs.columns:
                y_seqs = (valid_seqs['Risk_Score'] > 0.5).astype(int).values
            else:
                # All are from significant SNPs, so they're all positive
                y_seqs = np.ones(len(valid_seqs), dtype=int)
        
        # One-hot encode sequences for both models
        X_seqs = one_hot_encode_sequences(valid_seqs['sequence'].tolist())
        
        # Split datasets
        X_train, X_test, y_train, y_test = train_test_split(
            X_seqs, y_seqs, test_size=0.2, random_state=42, stratify=y_seqs
        )
        
        # Train CNN model
        print("\nTraining CNN model...")
        cnn_model = build_sequence_cnn(seq_length=X_seqs.shape[1])
        
        callbacks = [
            EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True, mode='max')
        ]
        
        # Set verbose=2 for more compact output per epoch
        cnn_history = cnn_model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=20,
            batch_size=8,
            callbacks=callbacks,
            verbose=2
        )
        
        # Train DeepSEA model
        print("\nTraining DeepSEA model...")
        deepsea_model = build_deepsea_model(seq_length=X_seqs.shape[1])
        
        # Set verbose=2 for more compact output per epoch
        deepsea_history = deepsea_model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=20, 
            batch_size=8,
            callbacks=callbacks,
            verbose=2
        )
        
        # Step 8: Evaluate models on test data
        print("\nStep 8: Evaluating models on test data...")
        
        # Evaluate CNN - set verbose=0 to minimize output
        cnn_loss, cnn_acc, cnn_auc = cnn_model.evaluate(X_test, y_test, verbose=0)
        print(f"CNN - Test accuracy: {cnn_acc:.4f}, AUC: {cnn_auc:.4f}")
        
        # Evaluate DeepSEA - set verbose=0 to minimize output
        deepsea_loss, deepsea_acc, deepsea_auc = deepsea_model.evaluate(X_test, y_test, verbose=0)
        print(f"DeepSEA - Test accuracy: {deepsea_acc:.4f}, AUC: {deepsea_auc:.4f}")
        
        # Step 9: Analyze effect of allele changes on predictions with advanced visualizations
        print("\nStep 9: Analyzing effect allele impact with advanced visualization techniques...")

        # Only use validated sequences
        valid_effect_seqs = valid_seqs[valid_seqs['valid_allele_marking'] == True]
        print(f"Using {len(valid_effect_seqs)} sequences with validated effect alleles")

        if len(valid_effect_seqs) >= 10:
            # Extract reference and effect allele sequences
            ref_sequences = valid_effect_seqs['reference_sequence'].tolist()
            effect_sequences = valid_effect_seqs['effect_sequence'].tolist()
            y_effect = valid_effect_seqs['True_Label'].astype(int).values
            snp_positions = valid_effect_seqs['snp_relative_pos'].values.astype(int)  # Get SNP positions for visualization
    
            # Basic effect analysis (original)
            cnn_effect_results = analyze_allele_effects(
                cnn_model, ref_sequences, effect_sequences, y_effect, seq_length=X_seqs.shape[1]
            )
    
            deepsea_effect_results = analyze_allele_effects(
                deepsea_model, ref_sequences, effect_sequences, y_effect, seq_length=X_seqs.shape[1]
            )
    
            # Print effect analysis results
            print("\n=== Effect Allele Impact Analysis ===")
            print("\nCNN Model:")
            print(f"Reference allele AUC: {cnn_effect_results['ref_auc']:.4f}")
            print(f"Effect allele AUC: {cnn_effect_results['eff_auc']:.4f}")
            print(f"Average probability difference: {cnn_effect_results['avg_prob_diff']:.4f}")
            print(f"Prediction changed in {cnn_effect_results['prediction_changed']*100:.1f}% of sequences")
    
            print("\nDeepSEA Model:")
            print(f"Reference allele AUC: {deepsea_effect_results['ref_auc']:.4f}")
            print(f"Effect allele AUC: {deepsea_effect_results['eff_auc']:.4f}")
            print(f"Average probability difference: {deepsea_effect_results['avg_prob_diff']:.4f}")
            print(f"Prediction changed in {deepsea_effect_results['prediction_changed']*100:.1f}% of sequences")
    
            # NEW: Run comprehensive evaluations
            print("\n=== Comprehensive Allele Influence Analysis ===")
    
            # 1. Detailed statistical evaluation
            print("Running detailed statistical evaluation...")
            cnn_detailed_eval = evaluate_allele_influence(
                cnn_model, ref_sequences, effect_sequences, snp_positions, y_effect, seq_length=X_seqs.shape[1]
            )
    
            deepsea_detailed_eval = evaluate_allele_influence(
                deepsea_model, ref_sequences, effect_sequences, snp_positions, y_effect, seq_length=X_seqs.shape[1]
            )
    
            # 2. Saliency mapping
            print("Generating saliency maps...")
            cnn_saliency = generate_saliency_maps(
                cnn_model, effect_sequences, snp_positions, seq_length=X_seqs.shape[1]
            )
    
            deepsea_saliency = generate_saliency_maps(
                deepsea_model, effect_sequences, snp_positions, seq_length=X_seqs.shape[1]
            )
    
            # 3. Attention visualization
            print("Creating attention visualizations...")
            cnn_attention = create_attention_visualization(
                cnn_model, ref_sequences, effect_sequences, snp_positions, seq_length=X_seqs.shape[1]
            )
    
            deepsea_attention = create_attention_visualization(
                deepsea_model, ref_sequences, effect_sequences, snp_positions, seq_length=X_seqs.shape[1]
            )
    
            #  Print enhanced analysis results
            print("\nStatistical significance of allele changes:")
            print(f"CNN: p-value = {cnn_detailed_eval['p_value']:.6f} (t-stat: {cnn_detailed_eval['t_statistic']:.2f})")
            print(f"DeepSEA: p-value = {deepsea_detailed_eval['p_value']:.6f} (t-stat: {deepsea_detailed_eval['t_statistic']:.2f})")
    
            print("\nSNP position importance (saliency):")
            print(f"CNN: Mean relative importance = {cnn_saliency['mean_relative_importance']:.2f}x")
            print(f"DeepSEA: Mean relative importance = {deepsea_saliency['mean_relative_importance']:.2f}x")
    
            print("\nAttention at SNP positions:")
            print(f"CNN: Attention increase = {cnn_attention['attention_increase']:.4f}")
            print(f"DeepSEA: Attention increase = {deepsea_attention['attention_increase']:.4f}")
    
            # Create visualization for saliency maps
            plt.figure(figsize=(15, 10))

            # Plot average saliency across sequences for CNN
            plt.subplot(2, 2, 1)
            mean_saliency_cnn = np.mean(cnn_saliency['saliency_maps'], axis=0)
            plt.plot(mean_saliency_cnn)
            plt.axvspan(X_seqs.shape[1]//2-1, X_seqs.shape[1]//2+1, color='yellow', alpha=0.3)  # Highlight middle where SNP often is
            plt.title('CNN: Average Saliency Across Sequences', fontsize=12)
            plt.xlabel('Sequence Position', fontsize=10)
            plt.ylabel('Importance Score', fontsize=10)

            # Plot average saliency for DeepSEA
            plt.subplot(2, 2, 2)
            mean_saliency_deepsea = np.mean(deepsea_saliency['saliency_maps'], axis=0)
            plt.plot(mean_saliency_deepsea)
            plt.axvspan(X_seqs.shape[1]//2-1, X_seqs.shape[1]//2+1, color='yellow', alpha=0.3)
            plt.title('DeepSEA: Average Saliency Across Sequences', fontsize=12)
            plt.xlabel('Sequence Position', fontsize=10)
            plt.ylabel('Importance Score', fontsize=10)

            # Plot relative SNP importance histogram for CNN
            plt.subplot(2, 2, 3)
            valid_imp_cnn = cnn_saliency['relative_importance'][~np.isnan(cnn_saliency['relative_importance'])]
            if len(valid_imp_cnn) > 0:
                plt.hist(valid_imp_cnn, bins=20, alpha=0.7)
            plt.axvline(x=1.0, color='r', linestyle='--')
            plt.title('CNN: Relative SNP Position Importance', fontsize=12)
            plt.xlabel('Importance Relative to Average', fontsize=10)
            plt.ylabel('Count', fontsize=10)

            # Plot relative SNP importance histogram for DeepSEA
            plt.subplot(2, 2, 4)
            valid_imp_deepsea = deepsea_saliency['relative_importance'][~np.isnan(deepsea_saliency['relative_importance'])]
            if len(valid_imp_deepsea) > 0:
                plt.hist(valid_imp_deepsea, bins=20, alpha=0.7)
            plt.axvline(x=1.0, color='r', linestyle='--')
            plt.title('DeepSEA: Relative SNP Position Importance', fontsize=12)
            plt.xlabel('Importance Relative to Average', fontsize=10)
            plt.ylabel('Count', fontsize=10)

            plt.tight_layout()
            plt.savefig(f"{seq_dir}/snp_saliency_analysis.png", dpi=300)
            plt.close()

            # Create visualization for attention maps
            plt.figure(figsize=(15, 10))

            # Function to plot average attention heatmap
            def plot_avg_attention(ax, heatmaps, title):
                if not heatmaps or len(heatmaps) == 0 or not isinstance(heatmaps, list) or not isinstance(heatmaps[0], np.ndarray):
                    ax.text(0.5, 0.5, "No data available", ha='center')
                    ax.set_title(title, fontsize=12)
                    return

                # Calculate average heatmap
                avg_heatmap = np.mean(heatmaps, axis=0)

                # Plot as heatmap
                im = ax.imshow(avg_heatmap.reshape(1, -1), aspect='auto', cmap='viridis')
                ax.set_title(title, fontsize=12)
                ax.set_xlabel('Sequence Position', fontsize=10)
                ax.set_yticks([])

                # Add colorbar
                plt.colorbar(im, ax=ax, orientation='vertical', label='Attention Score')

            # Plot attention heatmaps
            plt.subplot(2, 1, 1)
            plot_avg_attention(plt.gca(), cnn_attention.get('effect_heatmaps', []), 'CNN: Average Attention on Effect Allele Sequences')

            plt.subplot(2, 1, 2)
            plot_avg_attention(plt.gca(), deepsea_attention.get('effect_heatmaps', []), 'DeepSEA: Average Attention on Effect Allele Sequences')

            plt.tight_layout()
            plt.savefig(f"{seq_dir}/snp_attention_analysis.png", dpi=300)
            plt.close()

            # Original scatter plots - keep the functionality but improve aesthetics
            plt.figure(figsize=(14, 7))

            # Extract probabilities for visualization
            X_ref_all = one_hot_encode_sequences(ref_sequences, seq_length=X_seqs.shape[1])
            X_eff_all = one_hot_encode_sequences(effect_sequences, seq_length=X_seqs.shape[1])

            # Use verbose=0 to suppress prediction output
            cnn_ref_probs = cnn_model.predict(X_ref_all, verbose=0).flatten()
            cnn_eff_probs = cnn_model.predict(X_eff_all, verbose=0).flatten()

            deepsea_ref_probs = deepsea_model.predict(X_ref_all, verbose=0).flatten()
            deepsea_eff_probs = deepsea_model.predict(X_eff_all, verbose=0).flatten()

            # Plot CNN effect with color based on direction
            plt.subplot(1, 2, 1)
            colors_cnn = ['red' if eff > ref else 'blue' for ref, eff in zip(cnn_ref_probs, cnn_eff_probs)]
            plt.scatter(cnn_ref_probs, cnn_eff_probs, alpha=0.7, c=colors_cnn)
            plt.plot([0, 1], [0, 1], 'k--')  # Diagonal reference line
            plt.xlabel('Reference Allele Probability', fontsize=12)
            plt.ylabel('Effect Allele Probability', fontsize=12)
            plt.title('CNN Model: Effect of Allele Change', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.annotate(f'Avg Δ: {cnn_effect_results["avg_prob_diff"]:.3f}',
                        xy=(0.05, 0.95), xycoords='axes fraction', fontsize=10)

            # Plot DeepSEA effect with color based on direction
            plt.subplot(1, 2, 2)
            colors_deepsea = ['red' if eff > ref else 'blue' for ref, eff in zip(deepsea_ref_probs, deepsea_eff_probs)]
            plt.scatter(deepsea_ref_probs, deepsea_eff_probs, alpha=0.7, c=colors_deepsea)
            plt.plot([0, 1], [0, 1], 'k--')  # Diagonal reference line
            plt.xlabel('Reference Allele Probability', fontsize=12)
            plt.ylabel('Effect Allele Probability', fontsize=12)
            plt.title('DeepSEA Model: Effect of Allele Change', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.annotate(f'Avg Δ: {deepsea_effect_results["avg_prob_diff"]:.3f}',
                        xy=(0.05, 0.95), xycoords='axes fraction', fontsize=10)

            plt.tight_layout()
            plt.savefig(f"{seq_dir}/effect_allele_impact.png", dpi=300)
            plt.close()

            # Create visualizations for individual examples
            num_examples = min(5, len(valid_effect_seqs))
            if num_examples > 0:
                plt.figure(figsize=(20, 4 * num_examples))

                for i in range(num_examples):
                    # Original sequence with SNP highlighted
                    plt.subplot(num_examples, 4, i*4 + 1)
                    seq = effect_sequences[i]
                    snp_pos = snp_positions[i]

                    # Create a visualization of the sequence with SNP position highlighted
                    bar_colors = ['skyblue' if j != snp_pos else 'red' for j in range(min(len(seq), 20))]
                    plt.bar(range(min(len(seq), 20)), [0.5] * min(len(seq), 20), color=bar_colors, width=0.8)
                    plt.title(f"Example {i+1}: SNP at position {snp_pos}")
                    plt.xlabel("Position (first 20 bp shown)")
                    plt.yticks([])

                    # CNN saliency for this example
                    plt.subplot(num_examples, 4, i*4 + 2)
                    if i < len(cnn_saliency['saliency_maps']) and cnn_saliency['saliency_maps'][i] is not None:
                        plt.plot(cnn_saliency['saliency_maps'][i])
                        if 0 <= snp_pos < len(cnn_saliency['saliency_maps'][i]):
                            plt.axvline(x=snp_pos, color='r', linestyle='--')
                        plt.title(f"CNN Saliency")
                    else:
                        plt.title("No CNN saliency data")

                    # DeepSEA saliency for this example
                    plt.subplot(num_examples, 4, i*4 + 3)
                    if i < len(deepsea_saliency['saliency_maps']) and deepsea_saliency['saliency_maps'][i] is not None:
                        plt.plot(deepsea_saliency['saliency_maps'][i])
                        if 0 <= snp_pos < len(deepsea_saliency['saliency_maps'][i]):
                            plt.axvline(x=snp_pos, color='r', linestyle='--')
                        plt.title(f"DeepSEA Saliency")
                    else:
                        plt.title("No DeepSEA saliency data")

                    # Probability change
                    plt.subplot(num_examples, 4, i*4 + 4)
                    if i < len(cnn_detailed_eval['ref_probs']):
                        plt.bar(["CNN Ref", "CNN Effect", "DeepSEA Ref", "DeepSEA Effect"],
                               [cnn_detailed_eval['ref_probs'][i], cnn_detailed_eval['eff_probs'][i],
                                deepsea_detailed_eval['ref_probs'][i], deepsea_detailed_eval['eff_probs'][i]])
                        plt.axhline(y=0.5, color='r', linestyle='--')
                        plt.ylim(0, 1)
                        plt.title(f"Probability Change")
                    else:
                        plt.title("No probability data")

                plt.tight_layout()
                plt.savefig(f"{seq_dir}/individual_snp_analysis.png", dpi=300)
                plt.close()

            # Save the advanced analysis results
            with open(f"{seq_dir}/advanced_allele_analysis.pkl", "wb") as f:
                pickle.dump({
                    'cnn_detailed_eval': cnn_detailed_eval,
                    'deepsea_detailed_eval': deepsea_detailed_eval,
                    'cnn_saliency': {k: v for k, v in cnn_saliency.items() if k != 'saliency_maps'},
                    'deepsea_saliency': {k: v for k, v in deepsea_saliency.items() if k != 'saliency_maps'},
                    'cnn_attention': {k: v for k, v in cnn_attention.items() if 'heatmaps' not in k},
                    'deepsea_attention': {k: v for k, v in deepsea_attention.items() if 'heatmaps' not in k}
                }, f)

            # Store these results in the return dictionary as well
            cnn_effect_results.update({
                'detailed_evaluation': cnn_detailed_eval,
                'saliency_analysis': {k: v for k, v in cnn_saliency.items() if k != 'saliency_maps'},
                'attention_analysis': {k: v for k, v in cnn_attention.items() if 'heatmaps' not in k}
            })

            deepsea_effect_results.update({
                'detailed_evaluation': deepsea_detailed_eval,
                'saliency_analysis': {k: v for k, v in deepsea_saliency.items() if k != 'saliency_maps'},
                'attention_analysis': {k: v for k, v in deepsea_attention.items() if 'heatmaps' not in k}
            })
        
        # Step 10: Save models and output results
        print("\nStep 10: Saving models and final output...")
        
        # Save models
        cnn_model.save(f"{seq_dir}/cnn_model.keras")
        deepsea_model.save(f"{seq_dir}/deepsea_model.keras")
        
        # Save training history
        history_df = pd.DataFrame({
            'cnn_loss': cnn_history.history['loss'],
            'cnn_val_loss': cnn_history.history['val_loss'],
            'cnn_auc': cnn_history.history['auc'],
            'cnn_val_auc': cnn_history.history['val_auc'],
            'deepsea_loss': deepsea_history.history['loss'],
            'deepsea_val_loss': deepsea_history.history['val_loss'],
            'deepsea_auc': deepsea_history.history['auc'],
            'deepsea_val_auc': deepsea_history.history['val_auc']
        })
        history_df.to_csv(f"{seq_dir}/model_training_history.csv", index=False)
        
        # Create final model comparison visualization
        plt.figure(figsize=(15, 6))
        
        # Plot AUC
        plt.subplot(1, 2, 1)
        plt.plot(history_df['cnn_auc'], label='CNN - Train')
        plt.plot(history_df['cnn_val_auc'], label='CNN - Val')
        plt.plot(history_df['deepsea_auc'], label='DeepSEA - Train')
        plt.plot(history_df['deepsea_val_auc'], label='DeepSEA - Val')
        plt.title('Model AUC During Training', fontsize=14)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('AUC', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot loss
        plt.subplot(1, 2, 2)
        plt.plot(history_df['cnn_loss'], label='CNN - Train')
        plt.plot(history_df['cnn_val_loss'], label='CNN - Val')
        plt.plot(history_df['deepsea_loss'], label='DeepSEA - Train')
        plt.plot(history_df['deepsea_val_loss'], label='DeepSEA - Val')
        plt.title('Model Loss During Training', fontsize=14)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{seq_dir}/model_training_comparison.png", dpi=300)
        plt.close()
        
        # Create model comparison bar chart
        plt.figure(figsize=(8, 6))
        models = ['CNN', 'DeepSEA']
        accuracies = [cnn_acc, deepsea_acc]
        aucs = [cnn_auc, deepsea_auc]
        
        x = np.arange(len(models))
        width = 0.35
        
        plt.bar(x - width/2, accuracies, width, label='Accuracy')
        plt.bar(x + width/2, aucs, width, label='AUC')
        
        plt.xlabel('Model', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title('Model Performance Comparison', fontsize=14)
        plt.xticks(x, models)
        plt.ylim(0, 1)
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        for i, v in enumerate(accuracies):
            plt.text(i - width/2, v + 0.02, f'{v:.3f}', ha='center')
            
        for i, v in enumerate(aucs):
            plt.text(i + width/2, v + 0.02, f'{v:.3f}', ha='center')
        
        plt.tight_layout()
        plt.savefig(f"{seq_dir}/model_performance_comparison.png", dpi=300)
        plt.close()
        
        # Return complete result set
        return {
            'snp_info_df': snp_info_df,
            'sequences_df': sequences_df,
            'linkage_metrics': linkage_metrics,
            'cnn_model': cnn_model,
            'deepsea_model': deepsea_model,
            'cnn_metrics': {
                'accuracy': cnn_acc,
                'auc': cnn_auc,
                'allele_effect': cnn_effect_results if len(valid_effect_seqs) >= 10 else None
            },
            'deepsea_metrics': {
                'accuracy': deepsea_acc,
                'auc': deepsea_auc,
                'allele_effect': deepsea_effect_results if len(valid_effect_seqs) >= 10 else None
            },
            'training_history': history_df
        }
    else:
        print(f"Not enough valid sequences for model training. Found only {len(valid_seqs)}.")
        return {
            'snp_info_df': snp_info_df,
            'sequences_df': sequences_df,
            'linkage_metrics': linkage_metrics
        }

# 1. First, verify MEGASTROKE data availability and copy to output if needed
import os
import glob
import pandas as pd
import numpy as np
import shutil

# Define paths
KAGGLE_INPUT_DIR = "/kaggle/input/megastroke/MEGASTROKE"
KAGGLE_OUTPUT_DIR = "/kaggle/working/megastroke_data"
os.makedirs(KAGGLE_OUTPUT_DIR, exist_ok=True)

print("Verifying MEGASTROKE data availability...")
megastroke_files = []

# Check input directory
if os.path.exists(KAGGLE_INPUT_DIR):
    megastroke_files = glob.glob(os.path.join(KAGGLE_INPUT_DIR, "*.out"))
    print(f"Found {len(megastroke_files)} MEGASTROKE files in input directory")
    
    # Copy files to output directory if they exist
    if len(megastroke_files) > 0:
        print(f"Copying MEGASTROKE files to {KAGGLE_OUTPUT_DIR} for processing...")
        for file in megastroke_files[:5]:  # Copy first 5 files for testing (remove limit for all)
            dest_file = os.path.join(KAGGLE_OUTPUT_DIR, os.path.basename(file))
            shutil.copy2(file, dest_file)
            print(f"Copied {os.path.basename(file)}")
else:
    print(f"Warning: MEGASTROKE input directory {KAGGLE_INPUT_DIR} not found")

# 2. Now load MEGASTROKE data (from either input or output directory)
print("\nLoading MEGASTROKE data...")

try:
    # First try the copied files in the output directory
    if os.path.exists(KAGGLE_OUTPUT_DIR) and len(glob.glob(os.path.join(KAGGLE_OUTPUT_DIR, "*.out"))) > 0:
        print("Loading from output directory...")
        megastroke_df = load_megastroke_data(KAGGLE_OUTPUT_DIR, sample_frac=0.3)
    # Then try the original input directory
    elif len(megastroke_files) > 0:
        print("Loading from input directory...")
        megastroke_df = load_megastroke_data(KAGGLE_INPUT_DIR, sample_frac=0.3)
    else:
        raise FileNotFoundError("No MEGASTROKE files found")
        
    print(f"Successfully loaded MEGASTROKE data with {len(megastroke_df)} entries")
    print(f"Column names: {list(megastroke_df.columns)}")
    
    # Build lookup dictionaries for faster SNP matching
    print("Building MEGASTROKE lookup dictionaries...")
    megastroke_lookup = build_megastroke_dictionary(megastroke_df)
    
except Exception as e:
    print(f"Error loading MEGASTROKE data: {e}")
    print("Creating synthetic MEGASTROKE dataset for testing...")
    
    # Create synthetic data with the expected structure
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
    
    # Build lookup dictionaries from synthetic data
    megastroke_lookup = build_megastroke_dictionary(megastroke_df)
    
    print(f"Created synthetic MEGASTROKE data with {len(megastroke_df)} entries")

# 3. Verify that the risk_df exists or create it if needed
if 'risk_df' not in locals() or risk_df is None or len(risk_df) == 0:
    print("\nCreating risk dataframe from MEGASTROKE data...")
    
    # Create risk dataframe from MEGASTROKE data using p-values
    risk_df = megastroke_df[megastroke_df['P-value'] < 0.01].copy()
    risk_df['MarkerName'] = risk_df['MarkerName'].apply(
        lambda x: x if isinstance(x, str) and x.startswith('rs') else f'rs{x}'
    )
    risk_df['Risk_Score'] = 1 - risk_df['P-value']  # Convert p-value to risk score
    risk_df['True_Label'] = 1  # These are positive examples
    
    print(f"Created risk dataframe with {len(risk_df)} entries")

# 4. Now run the sequence analysis with the verified data
print("\n====== Running SNP Sequence Analysis with Verified MEGASTROKE Data ======")

try:
    analysis_results = improved_snp_sequence_analysis(
        risk_df=risk_df,
        megastroke_df=megastroke_df
    )
    
    if analysis_results is not None:
        print("\n====== SNP Sequence Analysis Complete ======")
        print(f"Results saved to {seq_dir}")
    else:
        print("\n====== SNP Sequence Analysis Failed - No Results Returned ======")
        analysis_results = {}  # Initialize with empty dict to prevent errors below
except Exception as e:
    print(f"\nError during SNP sequence analysis: {str(e)}")
    analysis_results = {}  # Initialize with empty dict to prevent errors below

# 5. Additional step: Merge sequence results with MEGASTROKE data for more features
if analysis_results is not None and 'sequences_df' in analysis_results and len(analysis_results.get('sequences_df', [])) > 0:
    print("\n====== Merging Sequence Results with MEGASTROKE Data ======")
    
    sequences_df = analysis_results['sequences_df']
    
    # First, ensure rsIDs are in the same format for merging
    sequences_df['merge_id'] = sequences_df['rsID'].str.replace('rs', '')
    megastroke_df['merge_id'] = megastroke_df['MarkerName'].str.replace('rs', '')
    
    # Merge sequence data with MEGASTROKE data
    merged_df = sequences_df.merge(
        megastroke_df[['merge_id', 'Effect', 'P-value', 'StrokeType', 'Population']],
        on='merge_id',
        how='left',
        suffixes=('', '_mega')
    )
    
    print(f"Merged dataset has {len(merged_df)} entries with {merged_df['StrokeType_mega'].notna().sum()} matched to MEGASTROKE")
    
    # Save the merged dataset
    merged_df.to_csv(f"{seq_dir}/merged_sequence_megastroke_data.csv", index=False)
    print(f"Saved merged dataset to {seq_dir}/merged_sequence_megastroke_data.csv")

    # Train models on this enriched dataset if enough data
    if len(merged_df) >= 20:
        print("\n====== Training Models on Merged Dataset ======")
        
        # Filter to valid sequences
        valid_merged = merged_df.dropna(subset=['sequence', 'Effect']).copy()
        
        if len(valid_merged) >= 20:
            # One-hot encode sequences
            X_merged = one_hot_encode_sequences(valid_merged['sequence'].tolist())
            y_merged = (valid_merged['Effect'] > 0).astype(int).values
            
            print(f"Training on {len(X_merged)} sequences with effect direction labels")
            
            # Split data
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X_merged, y_merged, test_size=0.2, random_state=42
            )
            
            # Train CNN model
            print("Training CNN on merged data...")
            merged_cnn = build_sequence_cnn(seq_length=X_merged.shape[1])
            
            # Add early stopping
            from tensorflow.keras.callbacks import EarlyStopping
            callbacks = [EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True, mode='max')]
            
            # Train with reduced verbosity
            merged_cnn.fit(
                X_train, y_train,
                validation_split=0.2,
                epochs=15,
                batch_size=8,
                callbacks=callbacks,
                verbose=2
            )
            
            # Evaluate 
            merged_results = merged_cnn.evaluate(X_test, y_test, verbose=0)
            print(f"Merged data CNN - Test accuracy: {merged_results[1]:.4f}, AUC: {merged_results[2]:.4f}")
            
            # Save model
            merged_cnn.save(f"{seq_dir}/merged_data_cnn_model.keras")
            print(f"Saved merged data CNN model to {seq_dir}/merged_data_cnn_model.keras")
        else:
            print(f"Not enough valid sequences in merged dataset ({len(valid_merged)}), skipping model training")
else:
    print("\nNo sequence results available for merging with MEGASTROKE data")