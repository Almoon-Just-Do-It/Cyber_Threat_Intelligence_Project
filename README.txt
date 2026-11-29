# Cyber Threat Intelligence Prediction System

This project uses the uploaded archive's `train.jsonl`, `test.jsonl`, and
`validation.jsonl` files. It predicts entity categories present in a CTI text
using multi-label text classification.

## Windows setup

1. Extract this project ZIP.
2. Open Command Prompt in the extracted `Cyber_Threat_Intelligence_Project` folder.
3. Run:

```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src\train_model.py
streamlit run app.py
```

4. Open the local Streamlit URL shown in the terminal (usually http://localhost:8501).

## Dataset format

The supplied JSONL records contain `text` and `entities`. Each entity has a
`label`. The model learns which labels are present in each text. This is
multi-label text classification, not network packet intrusion detection and
not exact span-level named entity recognition.

## CSV dashboard input

CSV uploads must contain a column named `text`.

## Important

Confidence scores are model scores, not verified probabilities that an attack
occurred. Evaluate the report and review predictions before operational use.
