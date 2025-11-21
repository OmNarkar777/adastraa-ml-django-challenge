from django.shortcuts import render
from django.http import HttpResponseBadRequest, FileResponse
import os
import pandas as pd
import numpy as np
import re
from dateutil import parser
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def clean_df(df):
    """Clean the dataframe"""
    df = df.copy()
    
    # Parse Ad_Date
    def parse_date_flexible(date_str):
        try:
            return parser.parse(str(date_str))
        except:
            return pd.NaT
    
    df['Ad_Date'] = df['Ad_Date'].apply(parse_date_flexible)
    df = df.dropna(subset=['Ad_Date'])
    
    # Normalize categorical fields
    for col in ['Campaign_Name', 'Keyword', 'Location', 'Device']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip()
    
    # Clean Cost field
    if 'Cost' in df.columns:
        df['Cost_clean'] = df['Cost'].astype(str).apply(lambda x: re.sub(r'[^\d.]', '', x))
        df['Cost_clean'] = pd.to_numeric(df['Cost_clean'], errors='coerce')
    
    # Clean Conversion_Rate
    if 'Conversion Rate' in df.columns:
        df['Conversion_Rate_clean'] = pd.to_numeric(
            df['Conversion Rate'].astype(str).str.replace('%', ''), errors='coerce'
        )
    
    # Recompute conversion rate
    if 'Conversions' in df.columns and 'Clicks' in df.columns:
        df['conversion_rate_recomputed'] = df['Conversions'] / df['Clicks'].replace(0, np.nan)
    
    df = df.drop_duplicates()
    
    # Impute missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
    
    return df


def fe(df):
    """Feature engineering"""
    df = df.copy()
    
    # Date features
    if 'Ad_Date' in df.columns:
        df['year'] = df['Ad_Date'].dt.year
        df['month'] = df['Ad_Date'].dt.month
        df['day'] = df['Ad_Date'].dt.day
        df['weekday'] = df['Ad_Date'].dt.weekday
        df['is_weekend'] = (df['weekday'] >= 5).astype(int)
        df['day_of_year'] = df['Ad_Date'].dt.dayofyear
    
    # Interaction features
    if 'Cost_clean' in df.columns and 'Clicks' in df.columns:
        df['cost_per_click'] = df['Cost_clean'] / df['Clicks'].replace(0, np.nan)
    
    if 'Clicks' in df.columns and 'Impressions' in df.columns:
        df['ctr'] = df['Clicks'] / df['Impressions'].replace(0, np.nan)
    
    if 'Leads' in df.columns and 'Clicks' in df.columns:
        df['lead_rate'] = df['Leads'] / df['Clicks'].replace(0, np.nan)
    
    # Log transformations
    for col in ['Cost_clean', 'Impressions', 'Clicks', 'Leads', 'Conversions']:
        if col in df.columns:
            df[f'{col}_log1p'] = np.log1p(df[col])
    
    # Frequency encoding
    for col in ['Campaign_Name', 'Keyword', 'Location']:
        if col in df.columns:
            freq_map = df[col].value_counts().to_dict()
            df[f'{col}_freq'] = df[col].map(freq_map)
            df[f'{col}_grouped'] = df[col].where(df[f'{col}_freq'] >= 5, 'rare')
    
    df = df.fillna(0)
    df = df.replace([np.inf, -np.inf], 0)
    
    return df


# Load and prepare model at module level
_MODEL = None
_SCALER = None
_IMPUTER = None
_FEATURE_COLS = None

def _load_model():
    """Load model data once at startup"""
    global _MODEL, _SCALER, _IMPUTER, _FEATURE_COLS
    
    if _MODEL is not None:
        return
    
    # Load training data
    train_path = os.path.join(BASE_DIR, 'train.csv')
    if not os.path.exists(train_path):
        raise FileNotFoundError("train.csv not found in project root")
    
    train = pd.read_csv(train_path)
    
    # Clean Sale_Amount
    train['Sale_Amount'] = train['Sale_Amount'].astype(str).apply(lambda x: re.sub(r'[^\d.]', '', x))
    train['Sale_Amount'] = pd.to_numeric(train['Sale_Amount'], errors='coerce')
    train = train.dropna(subset=['Sale_Amount'])
    
    # Clean and engineer features
    train_clean = clean_df(train)
    train_fe = fe(train_clean)
    
    # Define features
    _FEATURE_COLS = [
        'Clicks', 'Impressions', 'Leads', 'Conversions',
        'Cost_clean', 'Conversion_Rate_clean',
        'year', 'month', 'day', 'weekday', 'is_weekend', 'day_of_year',
        'cost_per_click', 'ctr', 'lead_rate', 'conversion_rate_recomputed',
        'Cost_clean_log1p', 'Impressions_log1p', 'Clicks_log1p',
        'Leads_log1p', 'Conversions_log1p',
        'Campaign_Name_freq', 'Keyword_freq', 'Location_freq'
    ]
    
    X = train_fe[_FEATURE_COLS]
    y = train_fe['Sale_Amount']
    
    # Train preprocessing
    _IMPUTER = SimpleImputer(strategy='median')
    _SCALER = StandardScaler()
    
    X_imputed = _IMPUTER.fit_transform(X)
    X_scaled = _SCALER.fit_transform(X_imputed)
    
    # Train model
    _MODEL = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    _MODEL.fit(X_scaled, y)


def predict(df):
    """Make predictions"""
    _load_model()
    
    df_clean = clean_df(df)
    df_fe = fe(df_clean)
    
    X = df_fe[_FEATURE_COLS]
    X_imputed = _IMPUTER.transform(X)
    X_scaled = _SCALER.transform(X_imputed)
    
    return _MODEL.predict(X_scaled)


def upload_view(request):
    message = None
    download_url = None
    
    if request.method == 'POST' and request.FILES.get('file'):
        f = request.FILES['file']
        
        if not f.name.lower().endswith('.csv'):
            return HttpResponseBadRequest('Only .csv files allowed')
        
        temp_path = os.path.join(BASE_DIR, 'uploaded.csv')
        with open(temp_path, 'wb') as dest:
            for chunk in f.chunks():
                dest.write(chunk)
        
        try:
            df = pd.read_csv(temp_path)
        except Exception as e:
            return HttpResponseBadRequest(f'CSV parse error: {str(e)}')
        
        if 'Sale_Amount' in df.columns:
            return HttpResponseBadRequest('Uploaded file must NOT contain Sale_Amount column.')
        
        try:
            # Make predictions
            predictions = predict(df)
            
            # Create output
            out = df.copy()
            predicted_values = [f'${p:.0f}' for p in predictions]
            out.insert(8, 'Predicted_Sale_Amount', predicted_values)
            
            # Save predictions
            predictions_path = os.path.join(BASE_DIR, 'predictions.csv')
            out.to_csv(predictions_path, index=False)
            
            download_url = '/download_predictions/'
            message = 'Success! Predictions generated.'
            
        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            return HttpResponseBadRequest(f'Prediction error: {str(e)}<br><pre>{error_details}</pre>')
        
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    return render(request, 'upload.html', {'message': message, 'download_url': download_url})


def download_predictions(request):
    path = os.path.join(BASE_DIR, 'predictions.csv')
    if not os.path.exists(path):
        return HttpResponseBadRequest('No predictions yet. Please upload a file first.')
    return FileResponse(open(path, 'rb'), as_attachment=True, filename='predictions.csv')