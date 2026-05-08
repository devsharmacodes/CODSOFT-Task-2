# 🎬 IMDb Movie Rating Prediction Model

A comprehensive machine learning project that predicts movie ratings based on features like genre, director, actors, duration, and release year using multiple regression algorithms.

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Problem Statement](#problem-statement)
- [Features & Engineering](#features--engineering)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Models Implemented](#models-implemented)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Key Findings](#key-findings)
- [Challenges & Solutions](#challenges--solutions)
- [Future Improvements](#future-improvements)

## 🎯 Project Overview

This project develops a regression model to predict IMDb movie ratings for Indian cinema. By analyzing historical movie data including genres, directors, actors, and other features, the model estimates ratings that movies receive from users and critics.

**Objective**: Build and compare multiple ML regression models to accurately predict movie ratings and identify key factors that influence ratings.

## 📊 Dataset

**Source**: IMDb Movies India Dataset (15,509 movies)

### Original Features:
- `Name`: Movie title
- `Year`: Release year
- `Duration`: Movie length in minutes
- `Genre`: Movie genre(s)
- `Rating`: IMDb user rating (Target variable)
- `Votes`: Number of user votes
- `Director`: Director name
- `Actor 1, 2, 3`: Lead actors

### Dataset Statistics (After Cleaning):
- **Total movies**: 7,919 movies (with valid ratings)
- **Rating range**: 1.0 - 10.0
- **Average rating**: 5.83 ± 1.39
- **Most common genre**: Drama
- **Year range**: Early 1900s - 2021

## 🎯 Problem Statement

Movie ratings are subjective and influenced by multiple factors including:
- Genre preferences
- Director reputation
- Star cast popularity
- Movie duration
- Release timing
- Critical reception (votes)

**Challenge**: Build a regression model that can:
1. Accurately estimate movie ratings
2. Identify which features most influence ratings
3. Handle missing data and categorical variables
4. Generalize well to unseen movies

## 🔧 Features & Engineering

### Data Preprocessing
1. **Missing Value Handling**:
   - Dropped movies without ratings (target variable)
   - Duration: Filled with median
   - Year: Filled with median
   - Votes: Filled with 0
   - Actors/Directors: Filled with "Unknown"

2. **Feature Extraction**:
   - Duration: Extracted numeric values from strings (e.g., "109 min" → 109)
   - Year: Cleaned and converted to numeric
   - Votes: Removed commas, converted to numeric

### Feature Engineering

#### Numerical Features:
1. **VotesLog**: Log transformation of votes (handles skewness)
2. **GenreCount**: Number of genres per movie
3. **Actor1Popularity**: Number of movies by lead actor
4. **MovieAge**: Years since release (2024 - Year)
5. **HighVotes**: Binary indicator (votes > 75th percentile)

#### Categorical Features:
1. **PrimaryGenre**: First listed genre
2. **DirectorCategory**: Directors with 5+ movies vs "Other"
3. **DurationCategory**: Short/Medium/Long/VeryLong

#### Encoded Features:
- One-hot encoding for all categorical variables
- **Total engineered features**: 405 (including dummy variables)

## 🤖 Machine Learning Pipeline

Complete end-to-end pipeline:

1. **Data Loading**: Load IMDb dataset with proper encoding
2. **Exploratory Analysis**: Understand distributions and patterns
3. **Data Cleaning**: Handle missing values and inconsistencies
4. **Feature Engineering**: Create meaningful features
5. **Encoding**: One-hot encode categorical variables
6. **Train-Test Split**: 80% training, 20% testing
7. **Feature Scaling**: StandardScaler normalization
8. **Model Training**: Train 10 regression algorithms
9. **Evaluation**: Comprehensive metrics analysis
10. **Visualization**: Generate performance plots
11. **Results Export**: Save metrics and visualizations

## 🎓 Models Implemented

| Model | Type | Description |
|-------|------|-------------|
| **Linear Regression** | Linear | Basic OLS regression |
| **Ridge Regression** | Regularized Linear | L2 regularization |
| **Lasso Regression** | Regularized Linear | L1 regularization with feature selection |
| **ElasticNet** | Regularized Linear | Combined L1 & L2 regularization |
| **Decision Tree** | Tree-based | Non-linear tree structure |
| **Random Forest** | Ensemble | Bagging of decision trees |
| **Gradient Boosting** | Ensemble | Sequential boosting algorithm |
| **AdaBoost** | Ensemble | Adaptive boosting |
| **Support Vector Regression (SVR)** | Kernel-based | Non-linear regression with RBF kernel |
| **K-Nearest Neighbors** | Instance-based | Distance-based prediction |

## 📈 Evaluation Metrics

Models evaluated on:

1. **Mean Absolute Error (MAE)**: Average absolute difference
2. **Root Mean Squared Error (RMSE)**: Penalizes larger errors
3. **R² Score (Test)**: Proportion of variance explained
4. **R² Score (Train)**: Training performance (overfitting check)
5. **Explained Variance**: Variance captured by model
6. **Cross-Validation R²**: 5-fold CV for robustness

## 🏆 Results

### Model Performance Ranking

| Rank | Model | R² Score | MAE | RMSE | CV R² | Status |
|------|-------|----------|-----|------|-------|--------|
| 🥇 | **Gradient Boosting** | **0.3910** | **0.8037** | 1.0641 | 0.3713 | ✓ Best |
| 🥈 | Random Forest | 0.3545 | 0.8306 | 1.0955 | 0.3411 | ✓ Good |
| 🥉 | K-Nearest Neighbors | 0.2548 | 0.9247 | 1.1771 | 0.2427 | ⚠️ Overfitting |
| 4 | Decision Tree | 0.2388 | 0.8959 | 1.1896 | 0.2025 | ⚠️ Overfitting |
| 5 | SVR | 0.2159 | 0.9313 | 1.2074 | 0.2060 | - |
| 6 | Linear Regression | 0.2154 | 0.9340 | 1.2077 | 0.2226 | - |
| 7 | Ridge Regression | 0.2154 | 0.9340 | 1.2078 | 0.2226 | - |
| 8 | ElasticNet | 0.1784 | 0.9846 | 1.2359 | 0.1671 | - |
| 9 | AdaBoost | 0.1452 | 1.0100 | 1.2606 | 0.1622 | - |
| 10 | Lasso Regression | 0.1311 | 1.0215 | 1.2710 | 0.1250 | - |

### 🏅 Best Model: Gradient Boosting

**Performance Metrics**:
- **R² Score**: 0.391 (explains 39.1% of rating variance)
- **MAE**: 0.804 (predictions off by ±0.8 rating points on average)
- **RMSE**: 1.064
- **Cross-Validation R²**: 0.371 (consistent across folds)

**Interpretation**: 
On average, the model's predictions are within **0.8 points** of the actual rating. For example, if a movie has an actual rating of 7.0, the model typically predicts between 6.2 and 7.8.

### Key Insights

1. **Ensemble Methods Dominate**: Gradient Boosting and Random Forest significantly outperform linear models
2. **Reasonable Accuracy**: R² of 0.39 is respectable for movie ratings (inherently subjective)
3. **Consistent Performance**: CV scores close to test scores indicate good generalization
4. **Overfitting in Some Models**: Decision Tree and KNN show train-test R² gap > 0.1

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Required Libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Or install from requirements file:
```bash
pip install -r requirements.txt
```

## 💻 Usage

### Basic Usage

```bash
python movie_rating_prediction.py
```

### Output Files

The script generates:

```
outputs/
├── movie_rating_model_results.csv      # Detailed metrics for all models
├── movie_rating_model_comparison.png   # Performance comparison charts
├── predictions_vs_actual.png           # Scatter plot of predictions
├── residual_analysis.png               # Residual plots
└── feature_importance.png              # Top features (Random Forest)
```

### Using the Model Programmatically

```python
from movie_rating_prediction import MovieRatingPredictor

# Initialize predictor
predictor = MovieRatingPredictor('path/to/imdb_movies.csv')

# Run complete pipeline
predictor.run_complete_pipeline()

# Or run step by step
predictor.load_data()
predictor.explore_data()
predictor.preprocess_data()
X, y = predictor.prepare_features()
predictor.split_and_scale_data(X, y)
predictor.train_models()
results = predictor.evaluate_models()
predictor.plot_results()
```

## 🔍 Key Findings

### Factors Influencing Movie Ratings

Based on Random Forest feature importance analysis:

1. **Votes/Popularity** (VotesLog): Strong positive correlation
   - Movies with more votes tend to have higher ratings
   - Popular movies generally rate better

2. **Genre**: Significant impact
   - Drama, Biography, and Crime tend to rate higher
   - Action and Horror have more variable ratings

3. **Director Reputation**: Notable influence
   - Established directors (5+ movies) correlate with better ratings
   - Director category matters more than individual names

4. **Movie Age**: Moderate effect
   - Slight recency bias (newer movies rate marginally different)
   - Classic movies retain high ratings over time

5. **Duration**: Minor but meaningful
   - Extremely short or very long movies face challenges
   - Sweet spot around 110-140 minutes

6. **Cast Popularity**: Limited direct impact
   - Actor 1 popularity shows weak correlation
   - Star power alone doesn't guarantee ratings

### Model Insights

- **Non-linear patterns**: Tree-based models outperform linear models significantly
- **Feature interactions**: Ensemble methods capture complex relationships
- **Rating variance**: 39% explained variance indicates rating subjectivity
- **Regularization benefit**: Ridge performs identically to Linear (no overfitting issue)

## 🔧 Challenges & Solutions

### Challenge 1: High Missing Data
- **Problem**: 50% of movies missing ratings, many missing other features
- **Solution**: Strategic imputation (median for numeric, mode for categorical)

### Challenge 2: Encoding Issues
- **Problem**: Dataset contained non-UTF-8 characters
- **Solution**: Used `latin-1` encoding for proper data loading

### Challenge 3: High Dimensionality
- **Problem**: One-hot encoding created 405 features from genres/directors
- **Solution**: Grouped rare categories (Directors with <5 movies → "Other")

### Challenge 4: Categorical Explosion
- **Problem**: Thousands of unique directors and actors
- **Solution**: 
  - Focus on primary genre instead of all genres
  - Use director frequency instead of individual directors
  - Create popularity metrics instead of actor names

### Challenge 5: Subjective Target
- **Problem**: Movie ratings are inherently subjective
- **Reality**: R² of 0.39 is reasonable; 100% prediction not achievable
- **Insight**: 60% of variance comes from unmeasured factors (timing, marketing, reviews, cultural context)

## 🔮 Future Improvements

### Model Enhancements
- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Ensemble voting regressor combining top models
- [ ] Neural networks for deep feature learning
- [ ] XGBoost for potential performance boost
- [ ] Stacking ensemble (meta-learner)

### Feature Engineering
- [ ] Extract title information (Mr., Mrs., Miss.)
- [ ] Sentiment analysis on movie names
- [ ] Interaction features (Genre × Director, Actor × Director)
- [ ] Temporal features (release month, day of week)
- [ ] Competition analysis (movies released same period)
- [ ] Award nominations/wins data

### Data Augmentation
- [ ] Scrape additional metadata (budget, box office)
- [ ] Include critic reviews text (NLP)
- [ ] Add social media metrics
- [ ] Incorporate trailer view counts
- [ ] Plot summaries for content analysis

### Advanced Analysis
- [ ] SHAP values for interpretability
- [ ] Partial dependence plots
- [ ] Learning curves analysis
- [ ] Residual pattern analysis by genre
- [ ] Time-based validation (train on old, test on new)

### Deployment
- [ ] Build web interface (Streamlit/Flask)
- [ ] Create API endpoint for predictions
- [ ] Real-time rating prediction system
- [ ] Dockerize the application
- [ ] Deploy to cloud (AWS/GCP/Azure)

## 📚 References

- [IMDb Dataset](https://www.imdb.com/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [Feature Engineering Best Practices](https://machinelearningmastery.com/discover-feature-engineering-how-to-engineer-features-and-how-to-get-good-at-it/)

## 🎓 Learning Outcomes

This project demonstrates:
- **End-to-end ML pipeline**: From raw data to deployed model
- **Feature engineering**: Creating meaningful features from raw data
- **Model comparison**: Evaluating multiple algorithms systematically
- **Regression techniques**: Handling continuous target variables
- **Real-world challenges**: Missing data, encoding, high dimensionality
- **Model evaluation**: Using appropriate metrics for regression
- **Visualization**: Communicating results effectively

## 📊 Interpretation Guide

### Understanding R² Score
- **0.39 means**: Model explains 39% of rating variance
- **Remaining 61%**: Due to unmeasured factors (reviews, marketing, cultural trends, personal taste)
- **Industry context**: For movie ratings, 0.3-0.5 R² is considered good

### Understanding MAE
- **0.80 means**: Average error is ±0.8 points
- **Practical example**: 
  - Actual rating: 7.5
  - Predicted: likely between 6.7 and 8.3
  - Within 1 point: ~68% of predictions

### When to Use This Model
✅ **Good for**:
- Comparing relative quality of movies
- Identifying rating patterns
- Understanding feature importance
- Initial screening of movie potential

❌ **Not ideal for**:
- Predicting exact ratings (inherent uncertainty)
- Movies with no historical data
- Viral hits (unpredictable cultural phenomena)

## 👨‍💻 Author

Created as a comprehensive machine learning project demonstrating:
- Complete regression pipeline
- Multiple algorithm comparison  
- Real-world data challenges
- Feature engineering techniques
- Professional documentation

## 📝 License

This project is open source and available for educational purposes.

---

**Note**: Movie rating prediction is inherently challenging due to subjective nature of ratings. This model provides data-driven estimates but should not be the sole factor in decision-making.
