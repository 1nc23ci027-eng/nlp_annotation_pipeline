# NLP Annotation Pipeline

A structured pipeline for building annotated NLP datasets, comparing human, LLM, and model annotations, and generating evaluation reports.

## Project structure

```
nlp_annotation_pipeline/
├── data/
│   ├── raw/
│   ├── processed/
│   └── annotations/
├── src/
│   ├── data_collection.py
│   ├── preprocessor.py
│   ├── llm_annotator.py
│   ├── evaluator.py
│   └── visualizer.py
├── guidelines/
│   └── annotation_guidelines.md
├── outputs/
├── requirements.txt
└── main.py
```

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Streamlit UI

```bash
streamlit run streamlit_app.py
```

## Flask UI

```bash
python flask_app.py
```

Then open http://127.0.0.1:8501 in your browser.

## Notes

- Add your API keys to environment variables before using LLM or Twitter collection features.
  - `OPENAI_API_KEY` for OpenAI
  - `ANTHROPIC_API_KEY` for Anthropic
- The Streamlit and Flask apps can load multiple built-in sample datasets or a CSV with a `text` column.
- This repository provides a flexible skeleton for sentiment, emotion, and topic annotation tasks.
