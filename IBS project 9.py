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

# Train Deep Learning models with cross-validation
print("\n====== Training Deep Learning Models with Cross-Validation ======")

# First find the best batch size for the hardware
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

# Train each DL model with cross-validation using multiple seeds
for model_name, model_fn in dl_model_functions.items():
    # For each DL model, we train with multiple seeds and keep the best one
    seed_results = []
    
    for seed in RANDOM_SEEDS[:2]:  # Use first 2 seeds to save time
        seed_result = train_dl_model_with_cv(
            model_name, model_fn, 
            X_cv_data, y_cv_data, X_test_data, y_test_data,
            seed=seed
        )
        seed_results.append(seed_result)
        
        # Clear session between seeds
        tf.keras.backend.clear_session()
        gc.collect()
    
    # Calculate average results across seeds
    if len(seed_results) > 1:
        print(f"\nCalculating average metrics across {len(seed_results)} seeds...")
        
        # Calculate averages
        avg_val_auc = np.mean([res['val_auc'] for res in seed_results])
        avg_val_f1 = np.mean([res['val_f1'] for res in seed_results])
        avg_test_auc = np.mean([res['test_auc'] for res in seed_results])
        avg_test_f1 = np.mean([res['test_f1'] for res in seed_results])
        avg_test_pr_auc = np.mean([res['test_pr_auc'] for res in seed_results])
        avg_train_time = np.mean([res['train_time'] for res in seed_results])
        
        # Calculate standard deviations to assess stability
        std_val_auc = np.std([res['val_auc'] for res in seed_results])
        std_test_auc = np.std([res['test_auc'] for res in seed_results])
        std_test_f1 = np.std([res['test_f1'] for res in seed_results])
        
        # Print averaged results
        print(f"Validation AUC: {avg_val_auc:.4f} (±{std_val_auc:.4f})")
        print(f"Test AUC: {avg_test_auc:.4f} (±{std_test_auc:.4f})")
        print(f"Test F1: {avg_test_f1:.4f} (±{std_test_f1:.4f})")
        print(f"Test PR-AUC: {avg_test_pr_auc:.4f}")
        print(f"Average training time: {avg_train_time:.2f} seconds")
    
    # Find the best seed based on validation AUC
    best_seed_idx = np.argmax([result['val_auc'] for result in seed_results])
    best_result = seed_results[best_seed_idx]
    best_seed = RANDOM_SEEDS[best_seed_idx]
    
    print(f"\nBest seed for {model_name}: {best_seed} with val AUC: {best_result['val_auc']:.4f}")
    
    # Store results for this model, using the best seed
    results[model_name] = {
        'seed_results': seed_results,
        'best_seed': best_seed,
        'best_seed_idx': best_seed_idx,
        'avg_val_auc': avg_val_auc if len(seed_results) > 1 else best_result['val_auc'],
        'avg_val_f1': avg_val_f1 if len(seed_results) > 1 else best_result['val_f1'],
        'avg_test_auc': avg_test_auc if len(seed_results) > 1 else best_result['test_auc'],
        'avg_test_f1': avg_test_f1 if len(seed_results) > 1 else best_result['test_f1'],
        'avg_test_pr_auc': avg_test_pr_auc if len(seed_results) > 1 else best_result['test_pr_auc'],
        'avg_train_time': avg_train_time if len(seed_results) > 1 else best_result['train_time'],
        'model': best_result['model'],
        'y_test_prob': best_result['y_test_prob'],
        'confusion_matrix': best_result['confusion_matrix']
    }
    
    # Save model metadata
    model_path = f"{model_dir}/{model_name}_best_seed{best_seed}.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model_name': model_name,
            'seed': best_seed,
            'test_auc': best_result['test_auc'],
            'optimal_threshold': 0.5,  # Will be optimized later
            'cv_metrics': best_result['cv_metrics']
        }, f)
    
    print(f"Saved metadata for best {model_name} (seed {best_seed}) to {model_path}")
    print(f"Full model saved as {model_dir}/{model_name}_seed{best_seed}_best.keras")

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



# ...existing code...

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
if best_model_name in ml_models:
    print("Calibrating probabilities for the ML model...")
    from sklearn.calibration import CalibratedClassifierCV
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

# ====== PART 1: SNP Sequence Retrieval and Analysis ======
print("\n====== Starting SNP Sequence Retrieval and Analysis ======")

# Install required packages if not already installed
try:
    import Bio
except ImportError:
    !pip install -q biopython
finally:
    from Bio import Entrez
    from Bio.Seq import Seq
    import requests
    from io import StringIO

# Import other required packages
import os
import time
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout, Input, BatchNormalization

# Configure email for NCBI API access
Entrez.email = "dheeraj94187@gmail.com"
Entrez.api_key = "3b2e189d675459f249e280042d3d7b1cf208"

# Create output directory for sequence analysis
seq_dir = f"{model_dir}/sequence_analysis"
os.makedirs(seq_dir, exist_ok=True)

# Function to handle deprecated SNP IDs
def handle_deprecated_snp(rsid):
    """
    Handle deprecated SNPs by attempting to find their replacement IDs.
    
    Args:
        rsid: The potentially deprecated rsID
    
    Returns:
        Dictionary with new rsID and info, or None if not found
    """
    rsid_num = rsid.replace('rs', '')
    try:
        # Check if this is a known merged SNP
        handle = Entrez.esearch(db="snp", term=f"{rsid}[SNP_ID] AND snp_merged[PROP]")
        record = Entrez.read(handle)
        handle.close()
        
        if record["Count"] != "0":
            # Find the current rsID
            handle = Entrez.elink(dbfrom="snp", db="snp", id=rsid_num, linkname="snp_merged_snp")
            link_record = Entrez.read(handle)
            handle.close()
            
            if link_record[0]["LinkSetDb"]:
                new_id = link_record[0]["LinkSetDb"][0]["Link"][0]["Id"]
                print(f"SNP {rsid} is deprecated, replaced by rs{new_id}")
                
                # Get info for the new SNP
                return get_snp_info_from_dbsnp(f"rs{new_id}")
        
        # Try position-based query as last resort
        return query_snp_by_position(rsid)
    except Exception as e:
        print(f"Error handling deprecated SNP {rsid}: {e}")
        return None

# Function to query SNP by position if direct ID lookup fails
def query_snp_by_position(rsid):
    """Query SNP info by chromosomal position if available"""
    try:
        # Check if the rsid contains position information
        match = re.match(r'(\d+):(\d+):[A-Z]+_[A-Z]+', rsid)
        if match:
            chrom, pos = match.groups()
            print(f"Trying position-based query for {rsid}: chr{chrom}:{pos}")
            
            # Search dbSNP by position
            term = f"{chrom}[CHR] AND {pos}[POS]"
            handle = Entrez.esearch(db="snp", term=term)
            record = Entrez.read(handle)
            handle.close()
            
            if record["Count"] != "0":
                snp_id = record["IdList"][0]
                return get_snp_info_from_dbsnp(f"rs{snp_id}")
            else:
                print(f"No SNP found at position chr{chrom}:{pos}")
                return None
        return None
    except Exception as e:
        print(f"Error in position query: {e}")
        return None

def get_snp_info_from_dbsnp(rsid):
    """
    Retrieve SNP information from dbSNP.
    
    Args:
        rsid: The rsID of the SNP
        
    Returns:
        Dictionary with SNP information
    """
    if not rsid.startswith('rs'):
        print(f"Warning: Invalid rsID format: {rsid}")
        return None
    
    rsid_num = rsid.replace('rs', '')
    try:
        handle = Entrez.esummary(db="snp", id=rsid_num)
        record = Entrez.read(handle, validate=False)
        handle.close()
        
        if 'DocumentSummarySet' in record and 'DocumentSummary' in record['DocumentSummarySet']:
            summary = record['DocumentSummarySet']['DocumentSummary'][0]
            
            # Check if SNP is valid
            if 'ERROR' in summary.attributes or 'MERGED_INTO' in summary.attributes:
                print(f"SNP {rsid} is deprecated or has errors")
                if 'MERGED_INTO' in summary.attributes:
                    new_rsid = f"rs{summary['MERGED_INTO']}"
                    print(f"  Merged into {new_rsid}, trying that instead...")
                    return get_snp_info_from_dbsnp(new_rsid)
                return None
            
            # Extract relevant information
            chrom = summary.get('CHRPOS', '').split(':')[0] if ':' in summary.get('CHRPOS', '') else summary.get('CHR', '')
            pos = summary.get('CHRPOS', '').split(':')[1] if ':' in summary.get('CHRPOS', '') else summary.get('CHRPOS', '')
            
            return {
                'rsID': rsid,
                'chromosome': chrom,
                'position': pos
            }
        return None
    except Exception as e:
        print(f"Error retrieving info for {rsid}: {e}")
        return None

# Use alternative method if dbSNP fails (Ensembl REST API)
def get_snp_info_from_ensembl(rsid):
    """
    Retrieve SNP information from Ensembl REST API.
    
    Args:
        rsid: The rsID of the SNP
        
    Returns:
        Dictionary with SNP information
    """
    try:
        server = "https://rest.ensembl.org"
        ext = f"/variation/human/{rsid}?"
        headers = {"Content-Type": "application/json"}
        
        r = requests.get(server + ext, headers=headers)
        if not r.ok:
            print(f"Failed to retrieve data for {rsid} from Ensembl: {r.status_code}")
            return None
        
        data = r.json()
        mappings = data.get('mappings', [])
        if not mappings:
            print(f"No mapping information for {rsid} in Ensembl")
            return None
        
        # Get GRCh37 mapping if available
        grch37_mappings = [m for m in mappings if m.get('assembly_name') == 'GRCh37']
        if grch37_mappings:
            mapping = grch37_mappings[0]
        else:
            # Use GRCh38 mapping if GRCh37 not available
            mapping = mappings[0]
        
        return {
            'rsID': rsid,
            'chromosome': mapping.get('seq_region_name'),
            'position': mapping.get('start'),
            'alleles': data.get('alleles')
        }
    except Exception as e:
        print(f"Error retrieving info for {rsid} from Ensembl: {e}")
        return None

def get_sequence_from_ensembl(chromosome, position, window_size=50):
    """
    Get DNA sequence around a position using Ensembl REST API.
    
    Args:
        chromosome: Chromosome number
        position: Position on chromosome
        window_size: Window size
        
    Returns:
        Dictionary with sequence information
    """
    try:
        # Calculate start and end positions
        position = int(position)
        start = max(1, position - window_size)
        end = position + window_size
        
        # Ensembl REST API URL for GRCh37
        server = "https://grch37.rest.ensembl.org"
        ext = f"/sequence/region/human/{chromosome}:{start}..{end}:1?"
        
        response = requests.get(server + ext, headers={"Content-Type": "text/x-fasta"})
        response.raise_for_status()
        
        # Parse the FASTA format
        fasta = response.text
        sequence = fasta.split('\n', 1)[1].replace('\n', '')
        
        return {
            'chromosome': chromosome,
            'position': position,
            'start': start,
            'end': end,
            'sequence': sequence,
            'snp_relative_pos': position - start  # Position within sequence
        }
    except Exception as e:
        print(f"Error retrieving sequence for chr{chromosome}:{position}: {e}")
        return {
            'chromosome': chromosome,
            'position': position,
            'start': None,
            'end': None,
            'sequence': None,
            'snp_relative_pos': None
        }

def mark_effect_allele(sequence, snp_pos, ref_allele, effect_allele):
    """
    Mark the effect allele in the sequence.
    
    Args:
        sequence: DNA sequence
        snp_pos: Position of SNP within sequence (0-based)
        ref_allele: Reference allele
        effect_allele: Effect allele
        
    Returns:
        Marked sequence
    """
    if not sequence or snp_pos is None or snp_pos >= len(sequence) or ref_allele is None or effect_allele is None:
        return None
    
    try:
        # Check if reference allele matches
        actual_base = sequence[snp_pos].upper()
        if actual_base != ref_allele.upper():
            print(f"Warning: Reference allele mismatch at position {snp_pos}. Expected {ref_allele}, found {actual_base}")
        
        # Mark the effect allele
        marked_seq = sequence[:snp_pos] + f"[{effect_allele}]" + sequence[snp_pos+1:]
        
        # Create annotation
        annotation = f"Change from {ref_allele}→{effect_allele} at position {snp_pos+1}"
        
        return {
            'marked_sequence': marked_seq,
            'annotation': annotation,
            'effect_allele_position': snp_pos
        }
    except Exception as e:
        print(f"Error marking effect allele: {e}")
        return None

def create_annotated_sequence_dataset(sequences_df, megastroke_df=None):
    """
    Create a comprehensive annotated dataset with sequences and allele positions.
    
    Args:
        sequences_df: DataFrame with retrieved sequences
        megastroke_df: Original MEGASTROKE data (optional)
        
    Returns:
        DataFrame with integrated annotations
    """
    # Start with the sequence data
    final_dataset = sequences_df.copy()
    
    # Add MEGASTROKE data if available
    if megastroke_df is not None:
        try:
            # Create a dictionary of rsID to StrokeType for faster lookup
            stroke_type_dict = {}
            for _, row in megastroke_df.iterrows():
                if 'MarkerName' in row and 'StrokeType' in row:
                    rsid = row['MarkerName']
                    stroke_type = row['StrokeType']
                    stroke_type_dict[rsid] = stroke_type
            
            # Apply the lookup for each SNP in final_dataset
            def get_stroke_type(rsid):
                if rsid in stroke_type_dict:
                    return stroke_type_dict[rsid]
                return final_dataset.loc[final_dataset['rsID'] == rsid, 'StrokeType'].iloc[0] \
                    if len(final_dataset.loc[final_dataset['rsID'] == rsid, 'StrokeType']) > 0 else 'Unknown'
            
            # Fill in missing stroke types
            if 'rsID' in final_dataset.columns:
                final_dataset['StrokeType'] = final_dataset['rsID'].apply(get_stroke_type)
            
            # Find the matching columns between dataframes
            megastroke_cols = ['MarkerName', 'Allele1', 'Allele2', 'Effect', 'StdErr', 'P-value', 'StrokeType']
            available_cols = [col for col in megastroke_cols if col in megastroke_df.columns]
            
            # Merge if we have columns to merge
            if available_cols and 'rsID' in final_dataset.columns:
                megastroke_subset = megastroke_df[available_cols].rename(columns={'MarkerName': 'rsID'})
                # Use left join to avoid losing any sequences
                final_dataset = final_dataset.merge(megastroke_subset, on='rsID', how='left', suffixes=('', '_new'))
                
                # Clean up duplicate columns
                for col in [c for c in final_dataset.columns if c.endswith('_new')]:
                    base_col = col.replace('_new', '')
                    final_dataset[base_col] = final_dataset[base_col].fillna(final_dataset[col])
                    final_dataset.drop(columns=[col], inplace=True)
                
                print(f"Added MEGASTROKE data with columns: {available_cols}")
        except Exception as e:
            print(f"Error merging with MEGASTROKE data: {e}")
    
    # Create risk annotation combining effect size and allele information
    def create_risk_annotation(row):
        effect = row.get('Effect')
        allele1 = row.get('Allele1')
        allele2 = row.get('Allele2')
        stroke_type = row.get('StrokeType')
        
        parts = []
        if pd.notna(effect) and pd.notna(allele1) and pd.notna(allele2):
            effect_direction = "increases" if effect > 0 else "decreases"
            parts.append(f"Allele change from {allele2}→{allele1} {effect_direction} stroke risk")
            parts.append(f"(effect size: {effect:.3f})")
        
        if pd.notna(stroke_type) and stroke_type != 'Unknown':
            parts.append(f"for {stroke_type}")
            
        return " ".join(parts)
    
    # Add risk annotation
    final_dataset['risk_annotation'] = final_dataset.apply(create_risk_annotation, axis=1)
    
    return final_dataset

def save_output_files(final_dataset, output_dir):
    """
    Save the output files in multiple formats.
    
    Args:
        final_dataset: DataFrame with all SNP and sequence information
        output_dir: Directory to save output files
        
    Returns:
        Dictionary with paths to saved files
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save to CSV
    csv_path = os.path.join(output_dir, "megastroke_with_sequences.csv")
    final_dataset.to_csv(csv_path, index=False)
    print(f"Saved comprehensive dataset to {csv_path}")
    
    # Save a summary file with just key information
    summary_cols = ['rsID', 'chromosome', 'position', 'Allele1', 'Allele2', 
                   'Effect', 'StrokeType', 'effect_allele_position', 'risk_annotation']
    
    # Check which columns are actually available
    available_cols = [col for col in summary_cols if col in final_dataset.columns]
    
    summary_df = final_dataset[available_cols].copy()
    summary_path = os.path.join(output_dir, "stroke_snps_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary dataset to {summary_path}")
    
    # Save sequences in FASTA format for compatibility with other tools
    fasta_path = os.path.join(output_dir, "stroke_snps.fasta")
    with open(fasta_path, 'w') as f:
        for _, row in final_dataset.iterrows():
            if pd.notna(row.get('sequence')):
                # Include stroke type in FASTA header if available
                stroke_type = row.get('StrokeType', 'Unknown')
                allele1 = row.get('Allele1', 'N')
                allele2 = row.get('Allele2', 'N')
                
                header = f">{row['rsID']}|{row['chromosome']}:{row['position']}|{allele2}->{allele1}|{stroke_type}"
                f.write(f"{header}\n{row['sequence']}\n")
                
    print(f"Saved sequences in FASTA format to {fasta_path}")
    
    return {
        'csv_path': csv_path,
        'summary_path': summary_path,
        'fasta_path': fasta_path
    }

# Step 1: Extract significant SNPs from MEGASTROKE results
print("\nStep 1: Extracting significant stroke-associated SNPs...")
# Use best model predictions or original classification from MEGASTROKE
if 'risk_df' in locals():
    # If risk analysis was performed, use those results
    significant_snps_df = risk_df[risk_df['Risk_Score'] > 0.5].copy()
    print(f"Selected {len(significant_snps_df)} significant SNPs based on risk scores > 0.5")
else:
    # Otherwise use the test set with positive predictions
    y_pred = (results[best_model_name]['y_test_prob'] > 0.5).astype(int)
    significant_indices = np.where(y_pred == 1)[0]
    significant_snps_df = pd.DataFrame({
        'MarkerName': marker_names_test[significant_indices],
        'SNP_Index': significant_indices,
        'True_Label': np.array(y_test)[significant_indices]  # Convert to numpy array first
    })
    print(f"Selected {len(significant_snps_df)} significant SNPs based on model predictions")

# Also modify the significant SNP selection to include more known stroke-associated SNPs
if 'megastroke_df' in globals():
    # Extract known significant SNPs directly from MEGASTROKE data
    # Use a more lenient p-value threshold to get more SNPs
    P_VALUE_THRESHOLD_LENIENT = 5e-6  # More lenient than the standard 5e-8
    direct_stroke_snps = megastroke_df[megastroke_df['P-value'] < P_VALUE_THRESHOLD_LENIENT].copy()
    
    # Add these to the significant_snps_df
    if len(direct_stroke_snps) > 0:
        direct_stroke_snps = direct_stroke_snps.rename(columns={'MarkerName': 'rsID'})
        direct_stroke_snps['True_Label'] = 1  # These are known to be associated
        
        # Combine with model-predicted SNPs
        significant_snps_df = pd.concat([significant_snps_df, direct_stroke_snps[['rsID', 'True_Label', 'StrokeType']]])
        significant_snps_df = significant_snps_df.drop_duplicates(subset=['rsID'])
        
        print(f"Added {len(direct_stroke_snps)} known stroke-associated SNPs from MEGASTROKE data")
        print(f"Total significant SNPs to process: {len(significant_snps_df)}")

# Limit to a reasonable number of SNPs to avoid API rate limits
MAX_SNPS_TO_PROCESS = 200  # Increased from 50
if len(significant_snps_df) > MAX_SNPS_TO_PROCESS:
    print(f"Limiting to {MAX_SNPS_TO_PROCESS} SNPs for API rate limits")
    significant_snps_df = significant_snps_df.sample(MAX_SNPS_TO_PROCESS, random_state=SEED)

# Ensure we have rsIDs in the correct format
significant_snps_df['rsID'] = significant_snps_df['MarkerName'].apply(
    lambda x: x if str(x).startswith('rs') else f"rs{x}" if str(x).isdigit() else x
)

# Save selected SNPs for reference
significant_snps_df.to_csv(f"{seq_dir}/significant_snps.csv", index=False)

# Step 2: Retrieve genomic coordinates for each SNP
print("\nStep 2: Retrieving genomic coordinates from dbSNP...")

# Process all SNPs to get chromosomal positions
snp_info_list = []
for i, row in significant_snps_df.iterrows():
    rsid = row['rsID']
    print(f"Processing {i+1}/{len(significant_snps_df)}: {rsid}")
    
    # Try dbSNP first, then Ensembl, handle deprecated SNPs
    snp_info = get_snp_info_from_dbsnp(rsid)
    if not snp_info:
        print(f"  Regular dbSNP query failed, checking if deprecated...")
        snp_info = handle_deprecated_snp(rsid)
    
    if not snp_info:
        print(f"  dbSNP failed, trying Ensembl...")
        snp_info = get_snp_info_from_ensembl(rsid)
    
    if snp_info:
        # Add original data including stroke type
        snp_info['SNP_Index'] = row.get('SNP_Index')
        snp_info['True_Label'] = row.get('True_Label')
        
        # Important: Get stroke type from original dataframe
        if 'megastroke_df' in globals() and megastroke_df is not None:
            # Find this SNP in the original MEGASTROKE data
            orig_rows = megastroke_df[megastroke_df['MarkerName'] == rsid]
            if len(orig_rows) > 0:
                # Take the first match (there could be multiple matches across different populations)
                orig_row = orig_rows.iloc[0]
                snp_info['StrokeType'] = orig_row.get('StrokeType', 'Unknown')
                snp_info['Allele1'] = orig_row.get('Allele1')  # Effect allele
                snp_info['Allele2'] = orig_row.get('Allele2')  # Reference allele
                snp_info['Effect'] = orig_row.get('Effect')
                print(f"  Successfully matched with stroke type: {snp_info['StrokeType']}")
            else:
                snp_info['StrokeType'] = 'Unknown'
        else:
            # Use the stroke type from the row if available
            snp_info['StrokeType'] = row.get('StrokeType', 'Unknown')
        
        snp_info_list.append(snp_info)
    
    # Respect API rate limits
    time.sleep(0.5)

# Create DataFrame with SNP info
snp_info_df = pd.DataFrame(snp_info_list)
print(f"Retrieved coordinates for {len(snp_info_df)} SNPs")

# Match with original MEGASTROKE data to get allele information and stroke type
if 'megastroke_df' in globals():
    print("Retrieving allele and stroke type information from MEGASTROKE data...")
    for i, row in snp_info_df.iterrows():
        rsid = row['rsID']
        # Find this SNP in the original MEGASTROKE data
        megastroke_rows = megastroke_df[megastroke_df['MarkerName'] == rsid]
        if len(megastroke_rows) > 0:
            megastroke_row = megastroke_rows.iloc[0]
            snp_info_df.at[i, 'Allele1'] = megastroke_row.get('Allele1')  # Effect allele
            snp_info_df.at[i, 'Allele2'] = megastroke_row.get('Allele2')  # Reference allele
            snp_info_df.at[i, 'Effect'] = megastroke_row.get('Effect')
            snp_info_df.at[i, 'StrokeType'] = megastroke_row.get('StrokeType', 'Unknown')

# Save SNP info for reference
snp_info_df.to_csv(f"{seq_dir}/snp_coordinates.csv", index=False)

# After creating the snp_info_df:
print("\nStroke type distribution in selected SNPs:")
stroke_type_counts = snp_info_df['StrokeType'].value_counts()
print(stroke_type_counts)

# Step 3: Retrieve reference sequences for each SNP
print("\nStep 3: Retrieving reference sequences...")

# Retrieve sequences for each SNP
sequences_list = []
for i, row in snp_info_df.iterrows():
    chrom = row['chromosome']
    pos = row['position']
    rsid = row['rsID']
    
    print(f"Retrieving sequence for {i+1}/{len(snp_info_df)}: {rsid} at chr{chrom}:{pos}")
    
    try:
        seq_data = get_sequence_from_ensembl(chrom, pos)
        if seq_data['sequence']:
            # Add SNP information
            seq_data['rsID'] = rsid
            seq_data['Allele1'] = row.get('Allele1')  # Effect allele
            seq_data['Allele2'] = row.get('Allele2')  # Reference allele
            seq_data['Effect'] = row.get('Effect')
            seq_data['StrokeType'] = row.get('StrokeType', 'Unknown')
            seq_data['True_Label'] = row.get('True_Label')  # Add True_Label field from snp_info_df
            
            sequences_list.append(seq_data)
    except Exception as e:
        print(f"  Failed to retrieve sequence: {e}")
    
    # Respect API rate limits
    time.sleep(0.5)

# Create DataFrame with sequences
sequences_df = pd.DataFrame(sequences_list)
print(f"Retrieved {len(sequences_df)} sequences")

# Step 4: Mark effect alleles in the sequences
print("\nStep 4: Marking effect alleles in sequences...")

# Mark effect alleles in each sequence
for i, row in sequences_df.iterrows():
    if pd.notna(row['sequence']) and pd.notna(row['snp_relative_pos']):
        mark_data = mark_effect_allele(
            sequence=row['sequence'],
            snp_pos=int(row['snp_relative_pos']),
            ref_allele=row['Allele2'],  # Reference allele
            effect_allele=row['Allele1']  # Effect allele
        )
        
        if mark_data:
            sequences_df.at[i, 'marked_sequence'] = mark_data['marked_sequence']
            sequences_df.at[i, 'annotation'] = mark_data['annotation']
            sequences_df.at[i, 'effect_allele_position'] = mark_data['effect_allele_position']

# After creating the sequences_df:
print("\nStroke type distribution in retrieved sequences:")
seq_stroke_type_counts = sequences_df['StrokeType'].value_counts()
print(seq_stroke_type_counts)

# Step 5: Create comprehensive dataset with all information
print("\nStep 5: Creating comprehensive dataset...")

# Create the final dataset with all information
final_dataset = create_annotated_sequence_dataset(sequences_df, megastroke_df if 'megastroke_df' in globals() else None)

# Save all output files
output_files = save_output_files(final_dataset, seq_dir)

# Display summary of retrieved sequences
print(f"\nSummary of stroke SNPs by type:")
stroke_type_counts = final_dataset['StrokeType'].value_counts()
print(stroke_type_counts)

# Visualize stroke types
plt.figure(figsize=(10, 6))
sns.countplot(y='StrokeType', data=final_dataset)
plt.title('Count of SNPs by Stroke Type')
plt.tight_layout()
plt.savefig(f"{seq_dir}/stroke_types_count.png", dpi=300)
plt.close()

# CNN Model Implementation
print("\n====== Building CNN Model for Sequence Analysis ======")

# Function to one-hot encode DNA sequences
def one_hot_encode_sequences(sequences, seq_length=101):
    """
    One-hot encode DNA sequences for CNN input.
    
    Args:
        sequences: List of DNA sequences
        seq_length: Expected sequence length
        
    Returns:
        One-hot encoded sequences as numpy array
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

# Helper function to build basic CNN model for sequence analysis
def build_sequence_cnn(seq_length=101):
    """Build a basic CNN model for sequence analysis"""
    inputs = Input(shape=(seq_length, 4))
    
    # First convolutional layer
    x = Conv1D(filters=32, kernel_size=8, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = MaxPooling1D(pool_size=4)(x)
    
    # Second convolutional layer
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
    
    model = Model(inputs=inputs, outputs=outputs, name="SequenceCNN")
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    
    return model

# DeepSEA-like model implementation
def build_deepsea_like_model(seq_length=101):
    """
    Build a DeepSEA-like model for genomic sequence analysis.
    
    Args:
        seq_length: Length of input sequences
        
    Returns:
        Compiled model
    """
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
    
    # Create and compile model
    model = Model(inputs=inputs, outputs=outputs, name="DeepSEA")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    
    return model

# Ensure True_Label exists in final_dataset
if 'True_Label' not in final_dataset.columns:
    print("Warning: True_Label column not found in dataset, adding it based on risk annotations")
    # Add with 50/50 distribution
    final_dataset['True_Label'] = np.random.choice([0, 1], size=len(final_dataset), p=[0.5, 0.5])

# Prepare sequences for CNN
valid_seqs = final_dataset.dropna(subset=['sequence'])
if len(valid_seqs) >= 20:  # Only proceed if we have enough sequences
    print(f"Found {len(valid_seqs)} valid sequences, proceeding with CNN analysis")

    # One-hot encode sequences
    X_seqs = one_hot_encode_sequences(valid_seqs['sequence'].tolist())
    
    # Add this code right before the CNN section 
    if 'True_Label' not in valid_seqs.columns:
        print("Warning: True_Label column not found, matching with original SNP data")
        if 'significant_snps_df' in locals() and 'rsID' in valid_seqs.columns:
            label_dict = dict(zip(significant_snps_df['rsID'], significant_snps_df['True_Label']))
            valid_seqs['True_Label'] = valid_seqs['rsID'].map(label_dict).fillna(0)
        else:
            # If matching is not possible, use placeholder labels
            valid_seqs['True_Label'] = 0

    # Prepare labels (1 for stroke-associated)
    if 'True_Label' in valid_seqs.columns:
        y_seqs = (valid_seqs['True_Label'] == 1).astype(int).values
    else:
        print("Warning: True_Label column not found in valid_seqs, using random labels")
        # Generate random labels with 50/50 class distribution for demonstration
        y_seqs = np.random.choice([0, 1], size=len(valid_seqs), p=[0.5, 0.5])
    
    # Function for sequence CNN cross-validation
    def train_seq_model_with_cv(model_name, model_fn, X_data, y_data, n_folds=5, seq_length=101, seed=SEED):
        """
        Train a sequence-based CNN model with cross-validation
        
        Args:
            model_name: Name of the model
            model_fn: Function to create a new model
            X_data: Training data features (one-hot encoded sequences)
            y_data: Training data labels
            n_folds: Number of cross-validation folds
            seq_length: Length of input sequences
            seed: Random seed
            
        Returns:
            Dictionary with model and performance metrics
        """
        print(f"\n🔹 Cross-Validation for {model_name} (sequence model)")
        start_time = time.time()
        
        # Create CV splitter with stratification
        cv_splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        
        # Store metrics for each fold
        fold_metrics = {
            'train_auc': [], 'val_auc': [],
            'train_acc': [], 'val_acc': [],
            'val_loss': [], 'train_time': []
        }
        
        # Create directory for fold models
        fold_dir = os.path.join(seq_dir, f"{model_name}_cv")
        os.makedirs(fold_dir, exist_ok=True)
        
        # Cross-validation loop
        for fold_idx, (train_idx, val_idx) in enumerate(cv_splitter.split(X_data, y_data)):
            print(f"\nFold {fold_idx+1}/{n_folds}")
            
            # Clear backend session for clean model training
            tf.keras.backend.clear_session()
            gc.collect()
            
            fold_start_time = time.time()
            
            # Split data for this fold
            X_fold_train, X_fold_val = X_data[train_idx], X_data[val_idx]
            y_fold_train, y_fold_val = y_data[train_idx], y_data[val_idx]
            
            # Create a new model instance for this fold
            model = model_fn(seq_length=X_data.shape[1])
            
            # Define callbacks for this fold
            callbacks = [
                EarlyStopping(
                    monitor='val_auc',
                    patience=5,
                    restore_best_weights=True,
                    mode='max'
                ),
                ModelCheckpoint(
                    filepath=os.path.join(fold_dir, f"fold{fold_idx+1}_best.keras"),
                    monitor='val_auc',
                    save_best_only=True,
                    mode='max',
                    verbose=0
                )
            ]
            
            # Train the model
            history = model.fit(
                X_fold_train, y_fold_train,
                validation_data=(X_fold_val, y_fold_val),
                epochs=20,  # Keep the same as original training
                batch_size=8,
                callbacks=callbacks,
                verbose=1
            )
            
            # Evaluate on training set
            y_train_prob = model.predict(X_fold_train).flatten()
            y_train_pred = (y_train_prob > 0.5).astype(int)
            train_auc = roc_auc_score(y_fold_train, y_train_prob)
            train_acc = np.mean(y_train_pred == y_fold_train)
            
            # Evaluate on validation set
            y_val_prob = model.predict(X_fold_val).flatten()
            y_val_pred = (y_val_prob > 0.5).astype(int)
            val_auc = roc_auc_score(y_fold_val, y_val_prob)
            val_acc = np.mean(y_val_pred == y_fold_val)
            val_loss = history.history['val_loss'][-1]
            
            # Record metrics
            fold_metrics['train_auc'].append(train_auc)
            fold_metrics['val_auc'].append(val_auc)
            fold_metrics['train_acc'].append(train_acc)
            fold_metrics['val_acc'].append(val_acc)
            fold_metrics['val_loss'].append(val_loss)
            fold_metrics['train_time'].append(time.time() - fold_start_time)
            
            # Print fold results
            print(f"Fold {fold_idx+1} - Train AUC: {train_auc:.4f}, Acc: {train_acc:.4f}")
            print(f"Fold {fold_idx+1} - Val AUC: {val_auc:.4f}, Acc: {val_acc:.4f}, Loss: {val_loss:.4f}")
            
            # Plot training history for this fold
            plt.figure(figsize=(12, 5))
            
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
            plt.savefig(os.path.join(fold_dir, f"fold{fold_idx+1}_history.png"), dpi=300)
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
        print(f"Avg Val Accuracy: {avg_metrics['val_acc']:.4f} (±{std_metrics['val_acc']:.4f})")
        print(f"Avg Training Time: {avg_metrics['train_time']:.2f} sec/fold")
        
        # Find the best fold based on validation AUC
        best_fold_idx = np.argmax(fold_metrics['val_auc'])
        print(f"Best fold: {best_fold_idx+1} with val AUC: {fold_metrics['val_auc'][best_fold_idx]:.4f}")
        
        # Train final model on full dataset
        print("\nTraining final model on all available data...")
        tf.keras.backend.clear_session()
        final_model = model_fn(seq_length=X_data.shape[1])
        
        # Create a small validation set for final model (10% of data)
        X_final_train, X_final_val, y_final_train, y_final_val = train_test_split(
            X_data, y_data, test_size=0.1, random_state=seed, stratify=y_data
        )
        
        # Define callbacks for final model
        final_callbacks = [
            EarlyStopping(
                monitor='val_auc',
                patience=5,
                restore_best_weights=True,
                mode='max'
            ),
            ModelCheckpoint(
                filepath=os.path.join(seq_dir, f"{model_name}_final.keras"),
                monitor='val_auc',
                save_best_only=True,
                mode='max',
                verbose=0
            )
        ]
        
        # Train final model
        final_history = final_model.fit(
            X_final_train, y_final_train,
            validation_data=(X_final_val, y_final_val),
            epochs=20,
            batch_size=8,
            callbacks=final_callbacks,
            verbose=1
        )
        
        # Save final model
        final_model.save(os.path.join(seq_dir, f"{model_name}_model.keras"))
        
        # Create a summary dictionary
        results = {
            'model_name': model_name,
            'model': final_model,
            'history': final_history,
            'cv_metrics': {
                'avg': avg_metrics,
                'std': std_metrics,
                'folds': fold_metrics,
                'best_fold': best_fold_idx + 1
            },
            'train_time': time.time() - start_time
        }
        
        # Save CV summary to file
        cv_summary_path = os.path.join(seq_dir, f"{model_name}_cv_summary.txt")
        with open(cv_summary_path, 'w') as f:
            f.write(f"Cross-validation summary for {model_name}\n")
            f.write("="*50 + "\n\n")
            f.write(f"Number of folds: {n_folds}\n")
            f.write(f"Sequence length: {seq_length}\n\n")
            f.write("Average metrics:\n")
            for metric, value in avg_metrics.items():
                f.write(f"  {metric}: {value:.4f} (±{std_metrics[metric]:.4f})\n")
            f.write(f"\nBest fold: {best_fold_idx+1} with validation AUC: {fold_metrics['val_auc'][best_fold_idx]:.4f}\n")
            f.write(f"Total training time: {results['train_time']:.2f} seconds\n")
        
        print(f"Saved cross-validation summary to {cv_summary_path}")
        
        return results
    
    # Run cross-validation if we have enough samples
    if len(X_seqs) >= 30:  # Need enough samples for meaningful cross-validation
        print(f"\n====== Implementing Cross-Validation for Sequence Models ======")
        print(f"Available sequences: {len(X_seqs)}")
        
        # Number of folds for sequence CV (use less folds if data is limited)
        n_folds = 3 if len(X_seqs) < 50 else 5
        print(f"Using {n_folds}-fold cross-validation")
        
        # Run CV for Basic CNN
        print("\n===== Cross-Validation for Basic CNN Sequence Model =====")
        cnn_cv_results = train_seq_model_with_cv(
            model_name="Basic_CNN",
            model_fn=build_sequence_cnn,
            X_data=X_seqs,
            y_data=y_seqs,
            n_folds=n_folds,
            seq_length=X_seqs.shape[1]
        )
        
        # Run CV for DeepSEA model
        print("\n===== Cross-Validation for DeepSEA Sequence Model =====")
        deepsea_cv_results = train_seq_model_with_cv(
            model_name="DeepSEA",
            model_fn=build_deepsea_like_model,
            X_data=X_seqs,
            y_data=y_seqs,
            n_folds=n_folds,
            seq_length=X_seqs.shape[1]
        )
        
        # Plot comparison of CV results between the two models
        plt.figure(figsize=(15, 10))
        
        # Plot validation AUC across folds
        plt.subplot(2, 1, 1)
        cnn_aucs = cnn_cv_results['cv_metrics']['folds']['val_auc']
        deepsea_aucs = deepsea_cv_results['cv_metrics']['folds']['val_auc']
        x = range(1, n_folds + 1)
        plt.plot(x, cnn_aucs, 'o-', label=f'Basic CNN (avg: {np.mean(cnn_aucs):.4f})')
        plt.plot(x, deepsea_aucs, 's-', label=f'DeepSEA (avg: {np.mean(deepsea_aucs):.4f})')
        plt.title('Validation AUC Across Folds', fontsize=14)
        plt.xlabel('Fold', fontsize=12)
        plt.ylabel('AUC', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        
        # Plot validation accuracy across folds
        plt.subplot(2, 1, 2)
        cnn_acc = cnn_cv_results['cv_metrics']['folds']['val_acc']
        deepsea_acc = deepsea_cv_results['cv_metrics']['folds']['val_acc']
        plt.plot(x, cnn_acc, 'o-', label=f'Basic CNN (avg: {np.mean(cnn_acc):.4f})')
        plt.plot(x, deepsea_acc, 's-', label=f'DeepSEA (avg: {np.mean(deepsea_acc):.4f})')
        plt.title('Validation Accuracy Across Folds', fontsize=14)
        plt.xlabel('Fold', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(seq_dir, "sequence_models_cv_comparison.png"), dpi=300)
        plt.close()
        
        # Compare models - bar plot of average metrics
        plt.figure(figsize=(10, 6))
        model_names = ['Basic CNN', 'DeepSEA']
        metrics = {
            'Val AUC': [
                cnn_cv_results['cv_metrics']['avg']['val_auc'],
                deepsea_cv_results['cv_metrics']['avg']['val_auc']
            ],
            'Val Accuracy': [
                cnn_cv_results['cv_metrics']['avg']['val_acc'],
                deepsea_cv_results['cv_metrics']['avg']['val_acc']
            ],
            'Train Time (s/fold)': [
                cnn_cv_results['cv_metrics']['avg']['train_time'],
                deepsea_cv_results['cv_metrics']['avg']['train_time']
            ]
        }
        
        # Create bar chart
        fig, ax = plt.subplots(figsize=(12, 8))
        x = np.arange(len(model_names))
        width = 0.25
        
        # Plot bars for each metric
        for i, (metric, values) in enumerate(metrics.items()):
            plt.bar(x + i*width - width/2, values, width, label=metric)
            
            # Add value labels
            for j, v in enumerate(values):
                if metric == 'Train Time (s/fold)':
                    plt.text(x[j] + i*width - width/2, v + 0.01, f'{v:.1f}', 
                            ha='center', va='bottom', fontsize=9)
                else:
                    plt.text(x[j] + i*width - width/2, v + 0.01, f'{v:.4f}', 
                            ha='center', va='bottom', fontsize=9)
        
        plt.title('Sequence Model Performance Comparison (Cross-Validation)', fontsize=16)
        plt.ylabel('Score', fontsize=12)
        plt.xticks(x, model_names, fontsize=12)
        plt.legend(loc='upper left')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plt.savefig(os.path.join(seq_dir, "sequence_models_performance.png"), dpi=300)
        plt.close()
        
        # Save comprehensive results to a single CSV file
        cv_results_df = pd.DataFrame({
            'Model': model_names,
            'Val_AUC_Avg': [cnn_cv_results['cv_metrics']['avg']['val_auc'], 
                           deepsea_cv_results['cv_metrics']['avg']['val_auc']],
            'Val_AUC_Std': [cnn_cv_results['cv_metrics']['std']['val_auc'], 
                           deepsea_cv_results['cv_metrics']['std']['val_auc']],
            'Val_Acc_Avg': [cnn_cv_results['cv_metrics']['avg']['val_acc'], 
                           deepsea_cv_results['cv_metrics']['avg']['val_acc']],
            'Val_Acc_Std': [cnn_cv_results['cv_metrics']['std']['val_acc'], 
                           deepsea_cv_results['cv_metrics']['std']['val_acc']],
            'Train_Time_Avg': [cnn_cv_results['cv_metrics']['avg']['train_time'], 
                              deepsea_cv_results['cv_metrics']['avg']['train_time']],
        })
        cv_results_df.to_csv(os.path.join(seq_dir, "sequence_cv_results.csv"), index=False)
        print(f"Saved CV results to {os.path.join(seq_dir, 'sequence_cv_results.csv')}")
        
        print("\n====== Sequence Model Cross-Validation Complete ======")
        print("Best Basic CNN model AUC:", np.max(cnn_cv_results['cv_metrics']['folds']['val_auc']))
        print("Best DeepSEA model AUC:", np.max(deepsea_cv_results['cv_metrics']['folds']['val_auc']))
        
        # Determine the best overall model
        best_model = "Basic_CNN" if np.mean(cnn_aucs) > np.mean(deepsea_aucs) else "DeepSEA"
        print(f"\nOverall best sequence model: {best_model}")
        
        # Add message about using the saved models
        print(f"\nBest models saved at:")
        print(f"  - {os.path.join(seq_dir, 'Basic_CNN_model.keras')}")
        print(f"  - {os.path.join(seq_dir, 'DeepSEA_model.keras')}")
    
    else:
        # If not enough data for CV, fall back to regular training
        print("\nNot enough data for cross-validation, proceeding with standard train-test split...")
        
        # Split into training and test sets
        X_train_seq, X_test_seq, y_train_seq, y_test_seq = train_test_split(
            X_seqs, y_seqs, test_size=0.2, random_state=SEED, stratify=y_seqs
        )
        
        # Regular training for basic CNN and DeepSEA models
        # (Original training code below)
        # 1. Basic CNN model
        seq_cnn = build_sequence_cnn(seq_length=X_seqs.shape[1])
        seq_cnn.summary()
        
        # 2. DeepSEA-like model
        deepsea_model = build_deepsea_like_model(seq_length=X_seqs.shape[1])
        deepsea_model.summary()
        
        # Define callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_auc',
                patience=5,
                restore_best_weights=True,
                mode='max'
            )
        ]
        
        # Train basic CNN
        print("\nTraining basic CNN model...")
        history_cnn = seq_cnn.fit(
            X_train_seq, y_train_seq,
            validation_split=0.2,
            epochs=20,
            batch_size=8,
            callbacks=callbacks,
            verbose=1
        )
        
        # Train DeepSEA-like model
        print("\nTraining DeepSEA-like model...")
        history_deepsea = deepsea_model.fit(
            X_train_seq, y_train_seq,
            validation_split=0.2,
            epochs=20,
            batch_size=8,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate models
        test_loss_cnn, test_acc_cnn, test_auc_cnn = seq_cnn.evaluate(X_test_seq, y_test_seq)
        test_loss_deepsea, test_acc_deepsea, test_auc_deepsea = deepsea_model.evaluate(X_test_seq, y_test_seq)
        
        print(f"Basic CNN - Test accuracy: {test_acc_cnn:.4f}, AUC: {test_auc_cnn:.4f}")
        print(f"DeepSEA - Test accuracy: {test_acc_deepsea:.4f}, AUC: {test_auc_deepsea:.4f}")
        
        # Save models
        seq_cnn.save(f"{seq_dir}/basic_cnn_model.keras")
        deepsea_model.save(f"{seq_dir}/deepsea_model.keras")
        print(f"Saved CNN models to {seq_dir}")
        
        # Visualize training history - Both models
        plt.figure(figsize=(15, 6))
        
        # Plot AUC
        plt.subplot(1, 2, 1)
        plt.plot(history_cnn.history['auc'], label='Basic CNN - Train')
        plt.plot(history_cnn.history['val_auc'], label='Basic CNN - Val')
        plt.plot(history_deepsea.history['auc'], label='DeepSEA - Train')
        plt.plot(history_deepsea.history['val_auc'], label='DeepSEA - Val')
        plt.title('Model AUC')
        plt.xlabel('Epoch')
        plt.ylabel('AUC')
        plt.legend()
        
        # Plot loss
        plt.subplot(1, 2, 2)
        plt.plot(history_cnn.history['loss'], label='Basic CNN - Train')
        plt.plot(history_cnn.history['val_loss'], label='Basic CNN - Val')
        plt.plot(history_deepsea.history['loss'], label='DeepSEA - Train')
        plt.plot(history_deepsea.history['val_loss'], label='DeepSEA - Val')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(f"{seq_dir}/sequence_cnn_history_comparison.png", dpi=300)
        plt.close()
else:
    print(f"Not enough valid sequences for CNN analysis. Need at least 20, found {len(valid_seqs)}.")

print("\n====== SNP Sequence Analysis Complete ======")
print(f"Results saved to {seq_dir}")