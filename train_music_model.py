import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import joblib

# Load dataset
df = pd.read_csv("data.csv")

# Select features
features = [
    'energy',
    'valence',
    'tempo',
    'danceability',
    'acousticness'
]

music_features = df[features]

# Normalize features
scaler = StandardScaler()
music_scaled = scaler.fit_transform(music_features)

# Train KNN model
model = NearestNeighbors(
    n_neighbors=5,
    metric='cosine'
)
model.fit(music_scaled)

# Save models
joblib.dump(model, "music_knn.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(df, "music_df.pkl")

print("Music ML model trained successfully")
