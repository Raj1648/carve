# CARVE

Setup- 
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

source files:
carve_engine.py: ingestion, claims, embeddings, retrieval, rerank, NLI, conflicts, verdicts
app.py: Streamlit UI


Run--------->
.venv\Scripts\activate
streamlit run app.py

Limitations
- Optional OCR not included; scanned PDFs flagged.
- Web search uses DDGS; may be rate-limited.

