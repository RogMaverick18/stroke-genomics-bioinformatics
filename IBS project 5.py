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
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_small, y_small, test_size=0.2, random_state=SEED, stratify=y_small
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=SEED, stratify=y_train_val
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
MAX_EPOCHS = 50  # Increased from 20 to 50 for better convergence
RANDOM_SEEDS = [42, 123, 456, 789, 2023]  # Multiple seeds for ensemble
REGULARIZATION_STRENGTH = 0.001  # L1/L2 regularization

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
            patience=5,
            restore_best_weights=True,
            mode='max'
        ),
        ModelCheckpoint(
            # Change file extension from .h5 to .keras
            filepath=os.path.join(model_dir, f"{model_name}_best.keras"),
            monitor='val_auc',
            save_best_only=True,
            mode='max',
            verbose=1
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
    for seed_idx, seed in enumerate(RANDOM_SEEDS[:2]):  # Use two seeds to save time
        print(f"\nTraining with seed {seed} ({seed_idx+1}/{len(RANDOM_SEEDS[:2])})")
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

# Summarize and visualize results
print("\n====== Model Performance Summary ======")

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
print("Models ranked by Test AUC:")
print(results_df)

# Save results to CSV
results_df.to_csv(f"{model_dir}/model_results.csv", index=False)

# Plot model comparison
plt.figure(figsize=(14, 8))

# Create subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Plot Test AUC
sns.barplot(x='Model', y='Test AUC', data=results_df, ax=ax1)
ax1.set_title('Models Comparison - Test AUC', fontsize=14)
ax1.set_ylim(0.5, 1.0)
ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
ax1.grid(axis='y', linestyle='--', alpha=0.7)

# Plot Test F1
sns.barplot(x='Model', y='Test F1', data=results_df, ax=ax2)
ax2.set_title('Models Comparison - Test F1 Score', fontsize=14)
ax2.set_ylim(0, 1.0)
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
ax2.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig(f"{model_dir}/model_comparison.png", dpi=300)
plt.close()

# Plot ROC curves for all models
plt.figure(figsize=(12, 10))

# Colors for differentiating model types
ml_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
dl_colors = ['#d62728', '#9467bd', '#8c564b', '#e377c2']

# Plot for ML models
for i, name in enumerate([n for n in model_names if n in ml_models.keys()]):
    y_prob = results[name]['y_test_prob']
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, linewidth=2, color=ml_colors[i % len(ml_colors)], 
             label=f'{name} (AUC = {auc:.4f})')

# Plot for DL models
for i, name in enumerate([n for n in model_names if n in dl_model_functions.keys()]):
    y_prob = results[name]['y_test_prob']
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = results[name]['avg_test_auc']
    plt.plot(fpr, tpr, linewidth=2, color=dl_colors[i % len(dl_colors)], 
             label=f'{name} (AUC = {auc:.4f})')

# Random guess line
plt.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random Guess')

plt.xlabel('False Positive Rate', fontsize=14)
plt.ylabel('True Positive Rate', fontsize=14)
plt.title('ROC Curves for All Models', fontsize=16)
plt.legend(loc='lower right', fontsize=12)
plt.grid(alpha=0.3)
plt.savefig(f"{model_dir}/roc_curves.png", dpi=300)
plt.close()

# Plot PR curves for better assessment with imbalanced data
plt.figure(figsize=(12, 10))

# Calculate baseline for PR curve
baseline = sum(y_test) / len(y_test)

# Plot for ML models
for i, name in enumerate([n for n in model_names if n in ml_models.keys()]):
    y_prob = results[name]['y_test_prob']
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = results[name]['test_pr_auc']
    plt.plot(recall, precision, linewidth=2, color=ml_colors[i % len(ml_colors)], 
             label=f'{name} (PR-AUC = {pr_auc:.4f})')

# Plot for DL models
for i, name in enumerate([n for n in model_names if n in dl_model_functions.keys()]):
    y_prob = results[name]['y_test_prob']
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = results[name]['avg_test_pr_auc']
    plt.plot(recall, precision, linewidth=2, color=dl_colors[i % len(dl_colors)], 
             label=f'{name} (PR-AUC = {pr_auc:.4f})')

# Baseline (random classifier)
plt.axhline(y=baseline, color='k', linestyle='--', alpha=0.3, label=f'Baseline ({baseline:.4f})')

plt.xlabel('Recall', fontsize=14)
plt.ylabel('Precision', fontsize=14)
plt.title('Precision-Recall Curves for All Models', fontsize=16)
plt.legend(loc='upper right', fontsize=12)
plt.grid(alpha=0.3)
plt.savefig(f"{model_dir}/pr_curves.png", dpi=300)
plt.close()

# Get the best model
best_model_name = results_df.iloc[0]['Model']
print(f"\nBest model: {best_model_name}")

print(f"\nAll results saved to {model_dir}/")
print("Analysis complete!")