import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer churn predictor", layout="wide")


@st.cache_resource
def load():
    return joblib.load("model.joblib")


bundle = load()
model, threshold = bundle["model"], bundle["threshold"]


def score(frame):
    return model.predict_proba(frame[bundle["columns"]])[:, 1]


st.title("Customer churn predictor")
single, batch, about = st.tabs(["One customer", "Upload a CSV", "Model performance"])
yn = ["No", "Yes"]

with single:
    a, b, c = st.columns(3)
    with a:
        st.subheader("Customer")
        row = {
            "gender": st.selectbox("Gender", ["Female", "Male"]),
            "SeniorCitizen": int(st.selectbox("Senior citizen", yn) == "Yes"),
            "Partner": st.selectbox("Partner", yn),
            "Dependents": st.selectbox("Dependents", yn),
            "tenure": st.slider("Tenure (months)", 0, 72, 12),
        }
    with b:
        st.subheader("Services")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        row["PhoneService"] = phone
        row["MultipleLines"] = (st.selectbox("Multiple lines", yn)
                                if phone == "Yes" else "No phone service")
        net = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        row["InternetService"] = net
        for col, label in [("OnlineSecurity", "Online security"),
                           ("OnlineBackup", "Online backup"),
                           ("DeviceProtection", "Device protection"),
                           ("TechSupport", "Tech support"),
                           ("StreamingTV", "Streaming TV"),
                           ("StreamingMovies", "Streaming movies")]:
            row[col] = (st.selectbox(label, yn) if net != "No"
                        else "No internet service")
    with c:
        st.subheader("Billing")
        row["Contract"] = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        row["PaperlessBilling"] = st.selectbox("Paperless billing", ["Yes", "No"])
        row["PaymentMethod"] = st.selectbox("Payment method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        row["MonthlyCharges"] = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
        row["TotalCharges"] = st.number_input(
            "Total charges", 0.0, 20000.0, float(row["MonthlyCharges"] * row["tenure"]))

        prob = score(pd.DataFrame([row]))[0]
        st.metric("Churn probability", f"{prob:.0%}")
        if prob >= threshold:
            st.error("Likely to churn. Consider a retention offer.")
        else:
            st.success("Likely to stay.")

with batch:
    st.write("Upload customers with the same columns as the training data.")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        try:
            data = pd.read_csv(file)
            missing = set(bundle["columns"]) - set(data.columns)
            if missing:
                st.error(f"Add these columns and upload again: {', '.join(sorted(missing))}")
            else:
                data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
                data["churn_probability"] = score(data)
                data["likely_to_churn"] = data["churn_probability"] >= threshold
                data = data.sort_values("churn_probability", ascending=False)
                st.dataframe(data)
                st.download_button("Download results", data.to_csv(index=False),
                                   "churn_predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Couldn't score this file. Check the column values. Details: {e}")

with about:
    st.write(f"Model: {bundle['name']}. Customers at {threshold:.0%} or higher are flagged.")
    for col, (k, v) in zip(st.columns(5), bundle["metrics"].items()):
        col.metric(k, f"{v:.3f}")
