import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from scikeras.wrappers import KerasRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# --- 1. Load and prepare the data ---
print("Loading and preparing data...")
df = pd.read_csv('Exercise7BikeSharing.csv')

# Define the target and features
target = 'cnt'
features = [
    'temp', 'atemp', 'hum', 'windspeed', 'weathersit',
    'hr', 'weekday', 'workingday', 'holiday', 'season', 'yr'
]

X = df[features].copy()
y = df[target].astype(float)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# --- 2. Define the model creation function for GridSearchCV ---
def create_model(n_layers=1, n_neurons=64, dropout_rate=0.2):
    model = Sequential()
    # Input layer
    model.add(Dense(n_neurons, activation='relu', input_dim=X_train_scaled.shape[1]))
    model.add(Dropout(dropout_rate))

    # Hidden layers
    for i in range(n_layers - 1):
        model.add(Dense(n_neurons, activation='relu'))
        model.add(Dropout(dropout_rate))

    # Output layer
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mae')
    return model


# --- 3. Define the NEW hyperparameter grid to search ---
# 这个网格更倾向于你手动调优找到的较好结果
param_grid = {
    'model__n_layers': [2, 3],  # 尝试更深的层数
    'model__n_neurons': [64, 128, 256],  # 探索更多神经元数量
    'model__dropout_rate': [0.1, 0.2],  # 聚焦在较好的Dropout比例
    'epochs': [50, 100],  # 增加epochs以确保充分训练
    'batch_size': [32, 64]
}

# --- 4. Create the KerasRegressor wrapper and the GridSearchCV object ---
keras_regressor = KerasRegressor(model=create_model, verbose=0)
grid_search = GridSearchCV(
    estimator=keras_regressor,
    param_grid=param_grid,
    scoring='neg_mean_absolute_error',
    cv=3,
    verbose=2,
    n_jobs=-1
)

# --- 5. Run the Grid Search ---
print("\nStarting Grid Search with new parameter grid...")
grid_result = grid_search.fit(X_train_scaled, y_train)

# --- 6. Print the results ---
print("\nGrid Search completed.")
print(f"Best Score (Negative MAE): {grid_result.best_score_:.4f}")
print(f"Best Parameters: {grid_result.best_params_}")

# Use the best model from the grid search to evaluate on the test set
best_model_from_grid = grid_result.best_estimator_
y_pred = best_model_from_grid.predict(X_test_scaled)

best_r2 = r2_score(y_test, y_pred)
print(f"Best R-squared (R2): {best_r2:.4f}")