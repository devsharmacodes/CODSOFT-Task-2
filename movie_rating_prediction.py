"""
IMDb Movie Rating Prediction Model
===================================
A comprehensive machine learning model to predict movie ratings based on features like
genre, director, actors, duration, and year using multiple regression algorithms.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             explained_variance_score)

# Import Regression algorithms
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

class MovieRatingPredictor:
    """
    A comprehensive movie rating prediction system with multiple regression algorithms.
    """
    
    def __init__(self, data_path):
        """Initialize the predictor with data path."""
        self.data_path = data_path
        self.df = None
        self.df_clean = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        self.feature_names = []
        
    def load_data(self):
        """Load the IMDb movies dataset."""
        print("="*70)
        print("LOADING IMDb MOVIES DATASET")
        print("="*70)
        self.df = pd.read_csv(self.data_path, encoding='latin-1')
        print(f"Dataset loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        print(f"Columns: {list(self.df.columns)}")
        return self.df
    
    def explore_data(self):
        """Perform exploratory data analysis."""
        print("\n" + "="*70)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*70)
        
        print("\n1. Dataset Overview:")
        print(self.df.head(10))
        
        print("\n2. Dataset Info:")
        print(self.df.info())
        
        print("\n3. Statistical Summary:")
        print(self.df.describe())
        
        print("\n4. Missing Values:")
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df)) * 100
        missing_df = pd.DataFrame({
            'Missing Count': missing,
            'Percentage': missing_pct
        })
        print(missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False))
        
        print("\n5. Rating Distribution:")
        if 'Rating' in self.df.columns:
            print(f"Mean Rating: {self.df['Rating'].mean():.2f}")
            print(f"Median Rating: {self.df['Rating'].median():.2f}")
            print(f"Std Dev: {self.df['Rating'].std():.2f}")
            print(f"Min Rating: {self.df['Rating'].min():.2f}")
            print(f"Max Rating: {self.df['Rating'].max():.2f}")
            print(f"Non-null ratings: {self.df['Rating'].notna().sum()} / {len(self.df)}")
        
    def preprocess_data(self):
        """Clean and preprocess the data."""
        print("\n" + "="*70)
        print("DATA PREPROCESSING")
        print("="*70)
        
        df = self.df.copy()
        
        # 1. Drop rows with missing ratings (our target variable)
        print("\n1. Handling Target Variable (Rating)...")
        initial_count = len(df)
        df = df[df['Rating'].notna()]
        print(f"   Removed {initial_count - len(df)} rows with missing ratings")
        print(f"   Remaining: {len(df)} movies")
        
        # 2. Clean Duration column
        print("\n2. Cleaning Duration column...")
        if 'Duration' in df.columns:
            # Extract numeric duration from string (e.g., "109 min" -> 109)
            df['Duration'] = df['Duration'].astype(str).str.extract(r'(\d+)').astype(float)
            df['Duration'].fillna(df['Duration'].median(), inplace=True)
            print(f"   Duration range: {df['Duration'].min():.0f} - {df['Duration'].max():.0f} minutes")
        
        # 3. Clean Year column
        print("\n3. Cleaning Year column...")
        if 'Year' in df.columns:
            # Remove parentheses and convert to numeric
            df['Year'] = df['Year'].astype(str).str.replace(r'[()]', '', regex=True)
            df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
            df['Year'].fillna(df['Year'].median(), inplace=True)
            print(f"   Year range: {df['Year'].min():.0f} - {df['Year'].max():.0f}")
        
        # 4. Clean Votes column
        print("\n4. Cleaning Votes column...")
        if 'Votes' in df.columns:
            # Remove commas and convert to numeric
            df['Votes'] = df['Votes'].astype(str).str.replace(',', '')
            df['Votes'] = pd.to_numeric(df['Votes'], errors='coerce')
            df['Votes'].fillna(0, inplace=True)
            df['VotesLog'] = np.log1p(df['Votes'])  # Log transform for better distribution
            print(f"   Votes range: {df['Votes'].min():.0f} - {df['Votes'].max():.0f}")
        
        # 5. Handle Genre
        print("\n5. Processing Genre column...")
        if 'Genre' in df.columns:
            # Get the first genre (primary genre)
            df['PrimaryGenre'] = df['Genre'].fillna('Unknown').str.split(',').str[0].str.strip()
            
            # Count number of genres
            df['GenreCount'] = df['Genre'].fillna('').str.count(',') + 1
            df.loc[df['Genre'].isna(), 'GenreCount'] = 0
            
            print(f"   Unique genres: {df['PrimaryGenre'].nunique()}")
            print(f"   Top 5 genres:\n{df['PrimaryGenre'].value_counts().head()}")
        
        # 6. Handle Director
        print("\n6. Processing Director column...")
        if 'Director' in df.columns:
            df['Director'].fillna('Unknown', inplace=True)
            # Count movies by director
            director_counts = df['Director'].value_counts()
            # Directors with at least 5 movies are kept, others marked as 'Other'
            df['DirectorCategory'] = df['Director'].apply(
                lambda x: x if director_counts.get(x, 0) >= 5 else 'Other'
            )
            print(f"   Unique directors: {df['Director'].nunique()}")
            print(f"   Directors with 5+ movies: {df['DirectorCategory'].nunique()}")
        
        # 7. Handle Actors
        print("\n7. Processing Actor columns...")
        for i in [1, 2, 3]:
            col = f'Actor {i}'
            if col in df.columns:
                df[col].fillna('Unknown', inplace=True)
        
        # Create actor popularity feature (count of movies)
        if 'Actor 1' in df.columns:
            actor_counts = df['Actor 1'].value_counts()
            df['Actor1Popularity'] = df['Actor 1'].map(actor_counts).fillna(0)
            print(f"   Lead actor popularity range: {df['Actor1Popularity'].min():.0f} - {df['Actor1Popularity'].max():.0f}")
        
        # 8. Feature Engineering
        print("\n8. Feature Engineering...")
        
        # Decade feature
        if 'Year' in df.columns:
            df['Decade'] = (df['Year'] // 10) * 10
            print(f"   Created Decade feature")
        
        # Movie age (years since release)
        current_year = 2024
        if 'Year' in df.columns:
            df['MovieAge'] = current_year - df['Year']
            print(f"   Created MovieAge feature")
        
        # Duration category
        if 'Duration' in df.columns:
            df['DurationCategory'] = pd.cut(df['Duration'], 
                                           bins=[0, 90, 120, 150, 300],
                                           labels=['Short', 'Medium', 'Long', 'VeryLong'])
            print(f"   Created DurationCategory feature")
        
        # High vote indicator
        if 'Votes' in df.columns:
            df['HighVotes'] = (df['Votes'] > df['Votes'].quantile(0.75)).astype(int)
            print(f"   Created HighVotes feature")
        
        self.df_clean = df
        print(f"\n✓ Preprocessing complete. Final dataset: {len(df)} movies")
        
        return df
    
    def prepare_features(self):
        """Prepare features for modeling."""
        print("\n" + "="*70)
        print("FEATURE PREPARATION")
        print("="*70)
        
        df = self.df_clean.copy()
        
        # Select features for modeling
        feature_cols = []
        
        # Numerical features
        numerical_features = ['Duration', 'Year', 'VotesLog', 'GenreCount', 
                             'Actor1Popularity', 'MovieAge', 'HighVotes']
        feature_cols.extend([f for f in numerical_features if f in df.columns])
        
        # Categorical features to encode
        categorical_features = ['PrimaryGenre', 'DirectorCategory', 'DurationCategory']
        
        print("\n1. Encoding Categorical Features...")
        for feat in categorical_features:
            if feat in df.columns:
                # One-hot encoding for categorical features
                dummies = pd.get_dummies(df[feat], prefix=feat, drop_first=True)
                df = pd.concat([df, dummies], axis=1)
                feature_cols.extend(dummies.columns.tolist())
                print(f"   Encoded {feat}: {len(dummies.columns)} features created")
        
        # Prepare X and y
        X = df[feature_cols]
        y = df['Rating']
        
        self.feature_names = feature_cols
        
        print(f"\n2. Final Feature Set:")
        print(f"   Total features: {len(feature_cols)}")
        print(f"   Numerical features: {len([f for f in feature_cols if not any(cat in f for cat in categorical_features)])}")
        print(f"   Categorical features: {len([f for f in feature_cols if any(cat in f for cat in categorical_features)])}")
        print(f"   Target variable: Rating (continuous)")
        print(f"   Samples: {len(X)}")
        
        return X, y
    
    def split_and_scale_data(self, X, y):
        """Split data into train/test sets and scale features."""
        print("\n" + "="*70)
        print("SPLITTING AND SCALING DATA")
        print("="*70)
        
        # Handle any remaining NaN values
        if X.isnull().sum().sum() > 0:
            print(f"Warning: Found {X.isnull().sum().sum()} NaN values. Filling with median...")
            X = X.fillna(X.median())
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        print(f"Features: {self.X_train.shape[1]}")
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("Features scaled using StandardScaler")
        
        print(f"\nTarget variable statistics:")
        print(f"  Train - Mean: {self.y_train.mean():.2f}, Std: {self.y_train.std():.2f}")
        print(f"  Test  - Mean: {self.y_test.mean():.2f}, Std: {self.y_test.std():.2f}")
        
    def train_models(self):
        """Train multiple regression algorithms."""
        print("\n" + "="*70)
        print("TRAINING REGRESSION MODELS")
        print("="*70)
        
        # Define models
        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0, random_state=42),
            'Lasso Regression': Lasso(alpha=0.1, random_state=42),
            'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
            'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42),
            'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
            'AdaBoost': AdaBoostRegressor(n_estimators=100, random_state=42),
            'SVR': SVR(kernel='rbf', C=1.0),
            'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=10)
        }
        
        # Train each model
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(self.X_train_scaled, self.y_train)
            print(f"✓ {name} trained successfully!")
            
    def evaluate_models(self):
        """Evaluate all models on multiple metrics."""
        print("\n" + "="*70)
        print("MODEL EVALUATION")
        print("="*70)
        
        results_list = []
        
        for name, model in self.models.items():
            print(f"\n{'='*70}")
            print(f"Evaluating: {name}")
            print('='*70)
            
            # Predictions
            y_pred_train = model.predict(self.X_train_scaled)
            y_pred_test = model.predict(self.X_test_scaled)
            
            # Calculate metrics
            # Test set metrics
            mae = mean_absolute_error(self.y_test, y_pred_test)
            mse = mean_squared_error(self.y_test, y_pred_test)
            rmse = np.sqrt(mse)
            r2 = r2_score(self.y_test, y_pred_test)
            evs = explained_variance_score(self.y_test, y_pred_test)
            
            # Train set R2 (to check overfitting)
            r2_train = r2_score(self.y_train, y_pred_train)
            
            # Cross-validation score
            try:
                cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, 
                                          cv=5, scoring='r2')
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
            except:
                cv_mean = None
                cv_std = None
            
            # Store results
            result = {
                'Model': name,
                'MAE': mae,
                'RMSE': rmse,
                'R² Score': r2,
                'R² Train': r2_train,
                'Explained Variance': evs,
                'CV Mean R²': cv_mean,
                'CV Std': cv_std
            }
            results_list.append(result)
            
            # Print metrics
            print(f"Mean Absolute Error (MAE):    {mae:.4f}")
            print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
            print(f"R² Score (Test):              {r2:.4f}")
            print(f"R² Score (Train):             {r2_train:.4f}")
            print(f"Explained Variance Score:      {evs:.4f}")
            if cv_mean is not None:
                print(f"Cross-Validation R²:          {cv_mean:.4f} (+/- {cv_std:.4f})")
            
            # Check for overfitting
            if r2_train - r2 > 0.1:
                print(f"⚠️  Warning: Possible overfitting (Train R² - Test R² = {r2_train - r2:.4f})")
            
        # Create results DataFrame
        self.results = pd.DataFrame(results_list)
        
        print("\n" + "="*70)
        print("OVERALL RESULTS COMPARISON")
        print("="*70)
        print(self.results.to_string(index=False))
        
        # Find best model
        best_model_name = self.results.loc[self.results['R² Score'].idxmax(), 'Model']
        best_r2 = self.results['R² Score'].max()
        best_mae = self.results.loc[self.results['R² Score'].idxmax(), 'MAE']
        
        print(f"\n🏆 Best Model: {best_model_name}")
        print(f"   R² Score: {best_r2:.4f}")
        print(f"   MAE: {best_mae:.4f}")
        print(f"   (On average, predictions are off by {best_mae:.2f} rating points)")
        
        return self.results
    
    def plot_results(self):
        """Create visualizations of model performance."""
        print("\n" + "="*70)
        print("CREATING VISUALIZATIONS")
        print("="*70)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('IMDb Movie Rating Prediction - Model Performance', 
                     fontsize=16, fontweight='bold')
        
        # 1. R² Score Comparison
        ax1 = axes[0, 0]
        models_sorted = self.results.sort_values('R² Score', ascending=True)
        colors = ['red' if x < 0.3 else 'orange' if x < 0.5 else 'green' 
                 for x in models_sorted['R² Score']]
        ax1.barh(models_sorted['Model'], models_sorted['R² Score'], color=colors, alpha=0.7)
        ax1.set_xlabel('R² Score', fontweight='bold')
        ax1.set_title('Model R² Score Comparison', fontweight='bold')
        ax1.axvline(x=0.5, color='blue', linestyle='--', alpha=0.5, label='Good threshold')
        ax1.legend()
        for i, v in enumerate(models_sorted['R² Score']):
            ax1.text(v + 0.01, i, f'{v:.3f}', va='center')
        
        # 2. MAE and RMSE Comparison for Top 5 Models
        ax2 = axes[0, 1]
        top5_models = self.results.nlargest(5, 'R² Score')
        x = np.arange(len(top5_models))
        width = 0.35
        
        ax2.bar(x - width/2, top5_models['MAE'], width, label='MAE', color='skyblue')
        ax2.bar(x + width/2, top5_models['RMSE'], width, label='RMSE', color='lightcoral')
        ax2.set_xlabel('Models', fontweight='bold')
        ax2.set_ylabel('Error', fontweight='bold')
        ax2.set_title('Top 5 Models - Error Metrics', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(top5_models['Model'], rotation=45, ha='right')
        ax2.legend()
        
        # 3. Train vs Test R² (Overfitting Check)
        ax3 = axes[1, 0]
        models_subset = self.results.nlargest(7, 'R² Score')
        x = np.arange(len(models_subset))
        width = 0.35
        
        ax3.bar(x - width/2, models_subset['R² Train'], width, label='Train R²', color='lightgreen')
        ax3.bar(x + width/2, models_subset['R² Score'], width, label='Test R²', color='lightblue')
        ax3.set_xlabel('Models', fontweight='bold')
        ax3.set_ylabel('R² Score', fontweight='bold')
        ax3.set_title('Train vs Test R² - Overfitting Check', fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(models_subset['Model'], rotation=45, ha='right')
        ax3.legend()
        ax3.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
        
        # 4. Cross-Validation Scores
        ax4 = axes[1, 1]
        cv_data = self.results[self.results['CV Mean R²'].notna()].nlargest(7, 'CV Mean R²')
        ax4.barh(cv_data['Model'], cv_data['CV Mean R²'], 
                xerr=cv_data['CV Std'], color='mediumpurple', capsize=5, alpha=0.7)
        ax4.set_xlabel('Cross-Validation R² Score', fontweight='bold')
        ax4.set_title('Cross-Validation Performance (5-Fold)', fontweight='bold')
        ax4.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Good threshold')
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-2\movie_rating_model_comparison.png', 
                   dpi=300, bbox_inches='tight')
        print("✓ Model comparison plot saved: movie_rating_model_comparison.png")
        
        # Predictions vs Actual plot for best model
        best_model_name = self.results.loc[self.results['R² Score'].idxmax(), 'Model']
        best_model = self.models[best_model_name]
        y_pred = best_model.predict(self.X_test_scaled)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(self.y_test, y_pred, alpha=0.5, s=20)
        ax.plot([self.y_test.min(), self.y_test.max()], 
               [self.y_test.min(), self.y_test.max()], 
               'r--', lw=2, label='Perfect Prediction')
        ax.set_xlabel('Actual Rating', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted Rating', fontsize=12, fontweight='bold')
        ax.set_title(f'Actual vs Predicted Ratings - {best_model_name}', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add R² score as text
        r2 = r2_score(self.y_test, y_pred)
        mae = mean_absolute_error(self.y_test, y_pred)
        ax.text(0.05, 0.95, f'R² = {r2:.4f}\nMAE = {mae:.4f}', 
               transform=ax.transAxes, fontsize=12,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-2\predictions_vs_actual.png', 
                   dpi=300, bbox_inches='tight')
        print("✓ Predictions vs Actual plot saved: predictions_vs_actual.png")
        
        # Residuals plot
        residuals = self.y_test - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.5, s=20)
        axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0].set_xlabel('Predicted Rating', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Residuals', fontsize=12, fontweight='bold')
        axes[0].set_title('Residual Plot', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Residuals distribution
        axes[1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Residuals', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes[1].set_title('Residuals Distribution', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-2\residual_analysis.png', 
                   dpi=300, bbox_inches='tight')
        print("✓ Residual analysis plot saved: residual_analysis.png")
        
        # Feature importance for Random Forest (if available)
        if 'Random Forest' in self.models:
            rf_model = self.models['Random Forest']
            feature_importance = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': rf_model.feature_importances_
            }).sort_values('Importance', ascending=False).head(15)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.barh(feature_importance['Feature'], feature_importance['Importance'], 
                   color='steelblue', alpha=0.7)
            ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
            ax.set_title('Top 15 Most Important Features - Random Forest', 
                        fontsize=14, fontweight='bold')
            ax.invert_yaxis()
            
            plt.tight_layout()
            plt.savefig(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-2\feature_importance.png', 
                       dpi=300, bbox_inches='tight')
            print("✓ Feature importance plot saved: feature_importance.png")
        
        plt.close('all')
        
    def save_results(self):
        """Save evaluation results to CSV."""
        self.results.to_csv(r'C:\Users\as330\OneDrive\Desktop\GIT\CODSOFT-Task-2\movie_rating_model_results.csv', index=False)
        print("\n✓ Results saved to: movie_rating_model_results.csv")
        
    def run_complete_pipeline(self):
        """Execute the complete ML pipeline."""
        print("\n" + "="*70)
        print("IMDb MOVIE RATING PREDICTION - COMPLETE PIPELINE")
        print("="*70)
        
        # Load data
        self.load_data()
        
        # Explore data
        self.explore_data()
        
        # Preprocess
        self.preprocess_data()
        
        # Prepare features
        X, y = self.prepare_features()
        
        # Split and scale
        self.split_and_scale_data(X, y)
        
        # Train models
        self.train_models()
        
        # Evaluate models
        self.evaluate_models()
        
        # Plot results
        self.plot_results()
        
        # Save results
        self.save_results()
        
        print("\n" + "="*70)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\nFiles created:")
        print("  • movie_rating_model_results.csv")
        print("  • movie_rating_model_comparison.png")
        print("  • predictions_vs_actual.png")
        print("  • residual_analysis.png")
        print("  • feature_importance.png")


def main():
    """Main execution function."""
    # Initialize predictor
    predictor = MovieRatingPredictor(r'C:\Users\as330\OneDrive\Desktop\GIT\IMDb Movies India.csv')
    
    # Run complete pipeline
    predictor.run_complete_pipeline()


if __name__ == "__main__":
    main()
