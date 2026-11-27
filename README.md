# CodeAlpha Task 2 — FAQ Chatbot

An FAQ chatbot that preprocesses question text and ranks FAQ candidates with TF-IDF vectors and cosine similarity.

## Features
- Chat-style Streamlit interface
- Configurable similarity threshold
- FAQ dataset editable through `faqs.csv`
- Confidence-aware fallback instead of confidently inventing answers
- Cached NLP index for efficient repeat queries

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Customize
Edit `faqs.csv` using the columns `question,answer`. Keep each answer grounded in your approved source material. Restart the app after editing.
