"""
TikTok / LinkedIn Engagement Predictor
--------------------------------------
Educational project using synthetic sample data.
The model predicts engagement_rate from information available
when a post is planned/published. Do not use likes/comments/shares/
impressions as input features: they are outcomes, causing data leakage.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("social_media_engagement_dataset.csv")
print("Dataset shape:", df.shape)
print(df.head())
print(df.info())
print(df.isnull().sum())

# 2. Basic exploration
print("\\nAverage engagement rate by platform:")
print(df.groupby("platform")["engagement_rate"].mean().sort_values(ascending=False))

# 3. Visualizations
sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="platform", y="engagement_rate")
plt.title("Engagement Rate by Platform")
plt.ylabel("Engagement rate")
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
sns.barplot(data=df, x="content_type", y="engagement_rate", hue="platform",
            errorbar=None)
plt.title("Average Engagement by Content Type and Platform")
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="followers", y="engagement_rate",
                hue="platform", alpha=0.55)
plt.xscale("log")
plt.title("Followers vs Engagement Rate")
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
sns.heatmap(df.select_dtypes(include="number").corr(), annot=True,
            cmap="coolwarm", fmt=".2f")
plt.title("Numeric Feature Correlation")
plt.tight_layout()
plt.show()

# 4. Define target and features
# Only use variables known before/at publishing time.
target = "engagement_rate"
features = [
    "platform", "content_type", "followers", "post_hour",
    "day_of_week", "hashtags_count", "caption_length",
    "video_seconds", "has_question", "topic"
]
X = df[features]
y = df[target]

categorical_features = ["platform", "content_type", "day_of_week", "topic"]
numeric_features = [
    "followers", "post_hour", "hashtags_count", "caption_length",
    "video_seconds", "has_question"
]

# 5. Preprocessing
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 6. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 7. Build and train model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300, max_depth=14, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    ))
])

model.fit(X_train, y_train)

# 8. Evaluate
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\\nMODEL PERFORMANCE")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.4f}")
print("Note: results are based on synthetic data, not real platform performance.")

# 9. Actual vs predicted visualization
plt.figure(figsize=(7, 6))
sns.scatterplot(x=y_test, y=predictions, alpha=0.6)
low = min(y_test.min(), predictions.min())
high = max(y_test.max(), predictions.max())
plt.plot([low, high], [low, high], linestyle="--")
plt.xlabel("Actual engagement rate")
plt.ylabel("Predicted engagement rate")
plt.title("Actual vs Predicted Engagement")
plt.tight_layout()
plt.show()

# 10. Predict engagement for a new planned post
new_post = pd.DataFrame([{
    "platform": "TikTok",
    "content_type": "Video",
    "followers": 25000,
    "post_hour": 19,
    "day_of_week": "Friday",
    "hashtags_count": 4,
    "caption_length": 160,
    "video_seconds": 25,
    "has_question": 1,
    "topic": "Education"
}])

predicted_rate = model.predict(new_post)[0]
print("\\nNEW POST PREDICTION")
print(f"Predicted engagement rate: {predicted_rate:.2%}")
print("This is a rough model estimate, not a guarantee of reach or engagement.")

# Optional: save the trained model
# import joblib
# joblib.dump(model, "engagement_predictor.pkl")
