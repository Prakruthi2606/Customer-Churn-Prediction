# Customer churn predictor

## Run locally
    pip install -r requirements.txt
    python train.py        # needs telecom_churn_data.csv; creates model.joblib
    streamlit run app.py

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload app.py, train.py, requirements.txt,
   model.joblib and this README.
2. Go to https://share.streamlit.io, sign in with GitHub and choose to create an app.
3. Pick the repository and branch, and set the main file to app.py.
4. In advanced settings choose Python 3.12, then deploy.

If you retrain, commit the new model.joblib, and keep the library versions in
requirements.txt equal to the ones you trained with.
