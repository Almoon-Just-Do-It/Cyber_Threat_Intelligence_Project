import os
import io
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Cyber Threat Intelligence Predictor",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Cyber Threat Intelligence Prediction")
st.write(
    "Enter cyber threat intelligence text or upload a CSV with a "
    "`text` column. The model predicts which entity categories may "
    "be present in each text."
)

MODEL_PATH = os.path.join("models", "cti_multilabel_model.joblib")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. First run: python src\\train_model.py")
    st.stop()

bundle = load_model()
vectorizer = bundle["vectorizer"]
classifier = bundle["classifier"]
classes = bundle["classes"]
default_threshold = float(bundle.get("threshold", 0.35))

threshold = st.slider(
    "Prediction threshold",
    min_value=0.10,
    max_value=0.90,
    value=default_threshold,
    step=0.05,
    help="Lower values return more possible categories; higher values are stricter."
)

tab1, tab2 = st.tabs(["Single text prediction", "CSV batch prediction"])

def predict_frame(texts):
    matrix = vectorizer.transform(texts)
    probabilities = classifier.predict_proba(matrix)
    output = []
    for row in probabilities:
        ranked = sorted(
            zip(classes, row),
            key=lambda item: item[1],
            reverse=True
        )
        selected = [
            {"Category": label, "Confidence": round(float(score) * 100, 2)}
            for label, score in ranked if score >= threshold
        ]
        if not selected and ranked:
            selected = [{
                "Category": ranked[0][0],
                "Confidence": round(float(ranked[0][1]) * 100, 2)
            }]
        output.append((ranked, selected))
    return output

with tab1:
    text_input = st.text_area(
        "Paste cyber threat intelligence text",
        height=180,
        placeholder="Example: APT35 used phishing techniques to target government accounts..."
    )
    if st.button("Predict threat categories", type="primary"):
        if not text_input.strip():
            st.warning("Please enter some text.")
        else:
            ranked, selected = predict_frame([text_input])[0]
            st.subheader("Predicted categories")
            if selected:
                st.dataframe(pd.DataFrame(selected), use_container_width=True)
            else:
                st.info("No category passed the selected threshold.")
            st.caption("These are model confidence scores, not proof that an attack occurred.")
            st.subheader("Top category scores")
            chart_df = pd.DataFrame(ranked[:10], columns=["Category", "Score"])
            chart_df = chart_df.set_index("Category")
            st.bar_chart(chart_df)

with tab2:
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            if "text" not in df.columns:
                st.error("CSV must contain a column named: text")
            else:
                st.write("Preview", df.head())
                if st.button("Predict uploaded CSV", type="primary"):
                    texts = df["text"].fillna("").astype(str).tolist()
                    valid_indices = [i for i, value in enumerate(texts) if value.strip()]
                    valid_texts = [texts[i] for i in valid_indices]
                    predictions = predict_frame(valid_texts) if valid_texts else []

                    result_rows = []
                    prediction_map = {idx: selected for idx, (_, selected) in zip(valid_indices, predictions)}
                    for idx, value in enumerate(texts):
                        selected = prediction_map.get(idx, [])
                        result_rows.append({
                            "text": value,
                            "predicted_categories": "; ".join(
                                item["Category"] for item in selected
                            ),
                            "confidence_scores": "; ".join(
                                f'{item["Category"]}:{item["Confidence"]}%'
                                for item in selected
                            )
                        })

                    result_df = pd.DataFrame(result_rows)
                    st.subheader("Prediction results")
                    st.dataframe(result_df.head(100), use_container_width=True)
                    st.download_button(
                        "Download prediction results",
                        data=result_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="cti_predictions.csv",
                        mime="text/csv"
                    )
        except Exception as exc:
            st.error(f"Could not process CSV: {exc}")

st.divider()
st.caption(
    "Research prototype only. Predictions depend on the supplied dataset "
    "and should be reviewed by a cybersecurity analyst."
)
