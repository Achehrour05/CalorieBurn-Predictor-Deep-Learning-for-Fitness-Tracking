import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler, RobustScaler
import matplotlib.pyplot as plt

np.random.seed(42)
tf.random.set_seed(42)

def load_and_preprocess_data():
    df = pd.read_csv('data/gym_members_exercise_tracking_synthetic_data.csv')
    df = df.dropna()
    
    print("Dataset info:")
    print(f"Shape: {df.shape}")
    print(f"Calories range: {df['Calories_Burned'].min():.1f} - {df['Calories_Burned'].max():.1f}")
    
    # handle Max_BPM if it's object type
    if df['Max_BPM'].dtype == 'object':
        df['Max_BPM'] = pd.to_numeric(df['Max_BPM'], errors='coerce')
        df = df.dropna()
    
    # categorical encoding 
    gender_mapping = {'Male': 1, 'Female': 0}  # Male typically burns more calories
    df['Gender_encoded'] = df['Gender'].map(gender_mapping)
    
    # workout types (more informative than label encoding)
    workout_dummies = pd.get_dummies(df['Workout_Type'], prefix='Workout')
    df = pd.concat([df, workout_dummies], axis=1)
    
    df['BMR'] = np.where(df['Gender'] == 'Male',
                        88.362 + (13.397 * df['Weight (kg)']) + (4.799 * df['Height (m)'] * 100) - (5.677 * df['Age']),
                        447.593 + (9.247 * df['Weight (kg)']) + (3.098 * df['Height (m)'] * 100) - (4.330 * df['Age']))
    
    # Heart rate
    df['Max_HR_theoretical'] = 220 - df['Age']
    df['HR_Reserve'] = df['Max_BPM'] - df['Resting_BPM']
    df['Avg_HR_Intensity'] = (df['Avg_BPM'] - df['Resting_BPM']) / df['HR_Reserve']
    df['Max_HR_Intensity'] = (df['Max_BPM'] - df['Resting_BPM']) / df['HR_Reserve']
    
    df['Body_Surface_Area'] = 0.007184 * (df['Weight (kg)'] ** 0.425) * ((df['Height (m)'] * 100) ** 0.725)
    df['Lean_Mass'] = df['Weight (kg)'] * (1 - df['Fat_Percentage'] / 100)
    df['Fat_Mass'] = df['Weight (kg)'] * (df['Fat_Percentage'] / 100)
    
    df['Calories_Per_Minute'] = df['Calories_Burned'] / (df['Session_Duration (hours)'] * 60)
    df['Intensity_Duration'] = df['Avg_HR_Intensity'] * df['Session_Duration (hours)']
    df['Fitness_Score'] = (df['Experience_Level'] * df['Workout_Frequency (days/week)']) / (df['Fat_Percentage'] / 10)
    
    df['MET_Estimate'] = df['Calories_Burned'] / (df['Weight (kg)'] * df['Session_Duration (hours)'])
    df['Hydration_Ratio'] = df['Water_Intake (liters)'] / df['Weight (kg)']
    
    base_features = [
        'Age', 'Weight (kg)', 'Height (m)', 'Max_BPM', 'Avg_BPM', 'Resting_BPM',
        'Session_Duration (hours)', 'Fat_Percentage', 'Water_Intake (liters)',
        'Workout_Frequency (days/week)', 'Experience_Level', 'BMI', 'Gender_encoded'
    ]
    
    # workout type 
    workout_features = [col for col in df.columns if col.startswith('Workout_')]
    
    # engineered features
    engineered_features = [
        'BMR', 'HR_Reserve', 'Avg_HR_Intensity', 'Max_HR_Intensity',
        'Body_Surface_Area', 'Lean_Mass', 'Fat_Mass', 'Intensity_Duration',
        'Fitness_Score', 'Hydration_Ratio'
    ]
    
    feature_columns = base_features + workout_features + engineered_features
    
    # remove any features with NaN or infinite values
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    
    X = df[feature_columns]
    y = df['Calories_Burned']
    
    # ensure all features are numeric
    X = X.select_dtypes(include=[np.number])
    
    print(f"Features used: {len(X.columns)}")
    print(f"Final dataset shape: {X.shape}")
    
    # show top correlations
    correlations = df[X.columns.tolist() + ['Calories_Burned']].corr()['Calories_Burned'].sort_values(key=abs, ascending=False)
    print("\nTop 10 feature correlations with target:")
    print(correlations.head(10))
    
    return X, y, feature_columns

def train_test_split_custom(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    n_samples = len(X)
    n_test = int(n_samples * test_size)
    
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    return X.iloc[train_indices], X.iloc[test_indices], y.iloc[train_indices], y.iloc[test_indices]

def create_final_model(input_dim):
    model = keras.Sequential([
        keras.layers.Dense(256, input_shape=(input_dim,)),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(0.4),
        
        # hidden layers 
        keras.layers.Dense(128),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(0.3),
        
        keras.layers.Dense(64),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(0.2),
        
        keras.layers.Dense(32),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(0.1),
        
        keras.layers.Dense(16, activation='relu'),
        
        # output layer
        keras.layers.Dense(1, activation='linear')
    ])
    
    return model

def train_final_model(X_train, X_test, y_train, y_test):
    print("Training Final Optimized Model...")
    
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # convert to float32
    X_train_scaled = X_train_scaled.astype(np.float32)
    X_test_scaled = X_test_scaled.astype(np.float32)
    y_train_array = y_train.values.astype(np.float32)
    y_test_array = y_test.values.astype(np.float32)
    
    print(f"Training data shape: {X_train_scaled.shape}")
    print(f"Feature ranges after scaling: [{X_train_scaled.min():.3f}, {X_train_scaled.max():.3f}]")
    
    model = create_final_model(X_train_scaled.shape[1])

    optimizer = keras.optimizers.Adam(
        learning_rate=0.001,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-7
    )

    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=['mae']
    )
    
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=30,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.7,
            patience=15,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            'model.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=0
        )
    ]
    
    # training
    print("Starting training...")
    history = model.fit(
        X_train_scaled, y_train_array,
        epochs=300,
        batch_size=32,  
        validation_split=0.25,  
        callbacks=callbacks,
        verbose=1
    )
    
    try:
        model = keras.models.load_model('model.h5')
    except:
        pass  
    
    # make predictions
    y_pred_train = model.predict(X_train_scaled, verbose=0).flatten()
    y_pred_test = model.predict(X_test_scaled, verbose=0).flatten()
    
    def calculate_metrics(y_true, y_pred, dataset_name):
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_true - y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        r2 = 1 - (np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
        
        median_ae = np.median(np.abs(y_true - y_pred))
        max_error = np.max(np.abs(y_true - y_pred))
    
        
        return {'mse': mse, 'rmse': rmse, 'mae': mae, 'mape': mape, 'r2': r2, 'median_ae': median_ae}
    
    train_metrics = calculate_metrics(y_train_array, y_pred_train, "TRAINING")
    test_metrics = calculate_metrics(y_test_array, y_pred_test, "TEST")
    
    # show predictions
    print(f"\n=== SAMPLE TEST PREDICTIONS ===")
    errors = []
    for i in range(min(15, len(y_test_array))):
        diff = abs(y_pred_test[i] - y_test_array[i])
        error_pct = (diff / y_test_array[i]) * 100
        errors.append(error_pct)
    
    return model, scaler, history, test_metrics



