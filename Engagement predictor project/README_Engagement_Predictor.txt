# TikTok / LinkedIn Engagement Predictor

## Files
- `social_media_engagement_dataset.csv`: 1,200 synthetic sample posts
- `engagement_predictor.py`: exploration, visualizations, preprocessing, model training, evaluation, and new-post prediction

## Install
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Run
Keep both files in the same folder, then:
```bash
python engagement_predictor.py
```

## Target
The model predicts `engagement_rate` (a decimal; for example, 0.05 = 5%).

## Important
The dataset is synthetic and intended for learning. It is not actual TikTok or LinkedIn data and its predictions should not be treated as reliable platform forecasts. The model intentionally excludes post-result columns such as impressions, likes, comments, shares, and saves from its features to avoid data leakage.
