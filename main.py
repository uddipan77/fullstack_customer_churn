from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np
import io
from typing import Optional, List
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

# Enable CORS for React frontend
"""
That block turns on CORS (Cross-Origin Resource Sharing) so your browser will allow your 
React app (running on a different origin) to call your FastAPI API.

Browsers enforce the same-origin policy (scheme + host + port must match). Your React dev
 server is at http://localhost:3000, your API is likely at http://localhost:8000, 
 so they’re different origins. Without CORS, the browser would block fetch/XHR calls.
"""
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load preprocessing pipeline
print("Loading preprocessing pipeline...")
try:
    scaler = joblib.load('models/scaler.pkl')
    print("✓ Scaler loaded")
except Exception as e:
    print(f"✗ Scaler failed: {e}")
    raise e

try:
    label_encoders = joblib.load('models/label_encoders.pkl')
    print("✓ Label encoders loaded")
except Exception as e:
    print(f"✗ Label encoders failed: {e}")
    raise e

try:
    feature_columns = joblib.load('models/feature_columns.pkl')
    print("✓ Feature columns loaded")
except Exception as e:
    print(f"✗ Feature columns failed: {e}")
    raise e

try:
    numerical_columns = joblib.load('models/numerical_columns.pkl')
    print("✓ Numerical columns loaded")
except Exception as e:
    print(f"✗ Numerical columns failed: {e}")
    raise e

# Load all trained models with error handling
print("\nLoading trained models...")
models = {}

try:
    models['KNN'] = joblib.load('models/knn_model.pkl')
    print("✓ KNN model loaded")
except Exception as e:
    print(f"✗ KNN model failed: {e}")

try:
    models['SVM'] = joblib.load('models/svm_model.pkl')
    print("✓ SVM model loaded")
except Exception as e:
    print(f"✗ SVM model failed: {e}")

try:
    models['Random Forest'] = joblib.load('models/random_forest_model.pkl')
    print("✓ Random Forest model loaded")
except Exception as e:
    print(f"✗ Random Forest model failed: {e}")

try:
    models['Logistic Regression'] = joblib.load('models/logistic_regression_model.pkl')
    print("✓ Logistic Regression model loaded")
except Exception as e:
    print(f"✗ Logistic Regression model failed: {e}")

try:
    models['Decision Tree'] = joblib.load('models/decision_tree_model.pkl')
    print("✓ Decision Tree model loaded")
except Exception as e:
    print(f"✗ Decision Tree model failed: {e}")

try:
    models['AdaBoost'] = joblib.load('models/adaboost_model.pkl')
    print("✓ AdaBoost model loaded")
except Exception as e:
    print(f"✗ AdaBoost model failed: {e}")

# Try to load Gradient Boosting with special handling
try:
    models['Gradient Boosting'] = joblib.load('models/gradient_boosting_model.pkl')
    print("✓ Gradient Boosting model loaded")
except Exception as e:
    print(f"⚠️ Gradient Boosting model failed (version compatibility): {e}")
    print("   Skipping Gradient Boosting model...")

print(f"\n✓ {len(models)} models loaded successfully!")
if len(models) == 0:
    raise Exception("No models could be loaded! Please check your model files.")

# Load model metrics with error handling
try:
    model_metrics = joblib.load('models/model_metrics.pkl')
    print("✓ Model metrics loaded")
except Exception as e:
    print(f"⚠️ Model metrics failed: {e}")
    # Create default metrics if file doesn't exist
    model_metrics = {}
    for model_name in models.keys():
        model_metrics[model_name] = 0.85  # Default accuracy

class CustomerData(BaseModel):
    MonthlyCharges: float
    PaperlessBilling: str
    SeniorCitizen: int
    PaymentMethod: str
    MultipleLines: str
    PhoneService: str
    gender: str
    StreamingTV: str
    StreamingMovies: str
    InternetService: str
    Partner: str
    Dependents: str
    DeviceProtection: str
    OnlineBackup: str
    TotalCharges: float
    TechSupport: str
    OnlineSecurity: str
    tenure: int
    Contract: str

class PredictionRequest(BaseModel):
    customer_data: CustomerData
    model_name: str

def preprocess_data(data_dict):
    """Preprocess input data using saved encoders and scaler"""
    df = pd.DataFrame([data_dict])
    
    # Apply label encoders to categorical columns
    categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                       'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                       'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
                       'PaperlessBilling', 'PaymentMethod']
    
    for col in categorical_cols:
        if col in df.columns and col in label_encoders:
            # Handle unseen categories
            try:
                df[col] = label_encoders[col].transform(df[col].astype(str))
            except ValueError as e:
                print(f"Warning: Unseen category in {col}, using default value")
                # If unseen category, use the first class as default
                df[col] = 0
    
    # Scale numerical features
    if numerical_columns:
        df[numerical_columns] = scaler.transform(df[numerical_columns])
    
    # Ensure columns are in the same order as training
    df = df.reindex(columns=feature_columns, fill_value=0)
    
    return df

@app.get("/")
async def root():
    return {
        "message": "Customer Churn Prediction API", 
        "models": list(models.keys()),
        "status": "Running",
        "total_models": len(models)
    }

@app.get("/models")
async def get_available_models():
    """Get list of available models with their accuracies"""
    model_info = []
    for name in models.keys():
        model_info.append({
            "name": name,
            "accuracy": f"{model_metrics.get(name, 0):.4f}"
        })
    return {"models": model_info}

@app.post("/predict")
async def predict_churn(request: PredictionRequest):
    """Predict churn for a single customer"""
    try:
        if request.model_name not in models:
            available_models = list(models.keys())
            raise HTTPException(
                status_code=400, 
                detail=f"Model '{request.model_name}' not found. Available models: {available_models}"
            )
        
        # Convert Pydantic model to dict
        customer_dict = request.customer_data.dict()
        
        # Preprocess data
        processed_data = preprocess_data(customer_dict)
        
        # Make prediction
        model = models[request.model_name]
        prediction = model.predict(processed_data)[0]
        
        # Get prediction probabilities (if model supports it)
        try:
            prediction_proba = model.predict_proba(processed_data)[0]
            probabilities = {
                "no_churn": float(prediction_proba),
                "churn": float(prediction_proba[1])
            }
        except Exception as e:
            print(f"Model {request.model_name} doesn't support predict_proba: {e}")
            # Some models might not support predict_proba
            probabilities = {
                "no_churn": 1.0 - float(prediction),
                "churn": float(prediction)
            }
        
        return {
            "prediction": int(prediction),
            "prediction_text": "Will Churn" if prediction == 1 else "Will Not Churn",
            "probability": probabilities,
            "model_used": request.model_name,
            "model_accuracy": f"{model_metrics.get(request.model_name, 0):.4f}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict-batch")
async def predict_batch(file: UploadFile = File(...), model_name: str = "Random Forest"):
    """Predict churn for batch of customers from Excel file"""
    try:
        if model_name not in models:
            available_models = list(models.keys())
            raise HTTPException(
                status_code=400, 
                detail=f"Model '{model_name}' not found. Available models: {available_models}"
            )
        
        # Read Excel file
        contents = await file.read()
        df = pd.read_excel(io.BytesIO(contents))
        
        # Verify required columns
        required_cols = ['MonthlyCharges', 'PaperlessBilling', 'SeniorCitizen', 'PaymentMethod',
                        'MultipleLines', 'PhoneService', 'gender', 'StreamingTV', 'StreamingMovies',
                        'InternetService', 'Partner', 'Dependents', 'DeviceProtection', 'OnlineBackup',
                        'TotalCharges', 'TechSupport', 'OnlineSecurity', 'tenure', 'Contract']
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise HTTPException(status_code=400, detail=f"Missing columns: {missing_cols}")
        
        # Store original data for output
        original_df = df.copy()
        
        # Preprocess each row
        predictions = []
        probabilities = []
        
        for idx, row in df.iterrows():
            try:
                processed_data = preprocess_data(row.to_dict())
                model = models[model_name]
                pred = model.predict(processed_data)[0]
                predictions.append(pred)
                
                # Get probabilities if available
                try:
                    prob = model.predict_proba(processed_data)[0]
                    probabilities.append(prob[1])  # Probability of churn
                except:
                    probabilities.append(float(pred))
                    
            except Exception as e:
                print(f"Error processing row {idx}: {e}")
                # If preprocessing fails for this row, predict no churn as default
                predictions.append(0)
                probabilities.append(0.0)
        
        # Add predictions to original dataframe
        original_df['Churn_Prediction'] = predictions
        original_df['Churn_Probability'] = probabilities
        original_df['Churn_Text'] = original_df['Churn_Prediction'].map({0: 'Will Not Churn', 1: 'Will Churn'})
        original_df['Model_Used'] = model_name
        original_df['Model_Accuracy'] = model_metrics.get(model_name, 0)
        
        # Create Excel file in memory
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            original_df.to_excel(writer, sheet_name='Churn_Predictions', index=False)
            
            # Add a summary sheet
            summary_df = pd.DataFrame({
                'Metric': ['Total Customers', 'Predicted to Churn', 'Predicted to Stay', 'Churn Rate', 'Model Used', 'Model Accuracy'],
                'Value': [
                    len(original_df),
                    sum(predictions),
                    len(predictions) - sum(predictions),
                    f"{(sum(predictions)/len(predictions)*100):.2f}%",
                    model_name,
                    f"{model_metrics.get(model_name, 0):.4f}"
                ]
            })
            summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        output.seek(0)
        
        return StreamingResponse(
            io.BytesIO(output.getvalue()),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment; filename=churn_predictions.xlsx"}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": len(models),
        "available_models": list(models.keys())
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
