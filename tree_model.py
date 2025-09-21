import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
import joblib

df = pd.read_csv('TreeDataSet.csv')

X_numeric = df[['sunlight_hours','rainfall_mm','elevation_m']].values
scaler = StandardScaler()
X_numeric_scaled = scaler.fit_transform(X_numeric)
soil_encoder = OneHotEncoder(sparse_output=False)
soil_encoded = soil_encoder.fit_transform(df[['soil_type']])

X = np.hstack([X_numeric_scaled, soil_encoded])

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(df['species'])
num_classes = len(np.unique(y_encoded))

X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

model = Sequential([
    Dense(8, activation='relu'),
    Dense(8, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    metrics=['accuracy']
)


early_stop = EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True)

model.fit(
    X_train, y_train,
    epochs=100,
    validation_data=(X_val, y_val),
    batch_size=8,
    callbacks=[early_stop]
)

model.save('tree_prediction_model.h5')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(soil_encoder, 'soil_encoder.pkl')
joblib.dump(label_encoder, 'label_encoder.pkl')

print("Model training completed.")
print("Model and preprocessing objects saved successfully!")

