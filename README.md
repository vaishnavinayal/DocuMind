# DocuMind AI

### An AI-Powered Intelligent Document Processing, Information Extraction, Summarisation and Text-to-Speech System

**Final-Year B.Tech CSE Project**

---

## Project Overview

DocuMind AI is a comprehensive, locally-hosted web application that automates the processing of business documents. It combines OCR, machine learning classification, rule-based information extraction, abstractive/extractive summarisation, and text-to-speech to provide an end-to-end document intelligence pipeline — all without relying on paid APIs or external LLM services.

## Problem Statement

Organisations handle large volumes of documents daily — invoices, receipts, letters, reports and general documents. Manual processing is slow, error-prone and expensive. DocuMind AI addresses this by automating text extraction, document categorisation, structured data extraction and summarisation through a single, easy-to-use web interface.

## Objectives

1. Build a web-based document processing system supporting PDF, JPG, JPEG and PNG files.
2. Implement hybrid text extraction using PyMuPDF (digital PDFs) and EasyOCR (scanned documents/images).
3. Train a machine-learning document classifier using TF-IDF + SVM on a synthetic multi-category dataset.
4. Extract structured information (entities, invoice/receipt fields) using regex and rule-based NLP.
5. Generate concise document summaries using a pretrained HuggingFace Transformer model with an extractive fallback.
6. Provide text-to-speech playback of generated summaries.
7. Store processing history in SQLite and offer CSV/Excel/PDF export capabilities.
8. Present results through a professional, responsive dark-themed web interface with analytics dashboards.

## Features

| Module | Key Features |
|---|---|
| **Upload & OCR** | Drag-and-drop upload; file validation; PyMuPDF digital extraction; EasyOCR for scanned content; OpenCV preprocessing (grayscale, denoise, threshold, deskew); page-wise text display |
| **Classification** | TF-IDF vectorisation + CalibratedClassifierCV(LinearSVC); 5 categories; confidence scores; trained on 250+ synthetic samples |
| **Information Extraction** | Persons, organisations, dates, locations, monetary values, emails, phone numbers; invoice/receipt-specific fields (vendor, invoice #, GSTIN, subtotal, tax, total); total validation; editable fields |
| **Summarisation** | Abstractive (distilbart-cnn-12-6) with extractive TF-IDF fallback; short/detailed modes; key points and keyword extraction; handles long documents via chunking |
| **Text-to-Speech** | pyttsx3 (local/offline) + gTTS (online) backends; browser audio player with play/pause/replay/download controls |
| **History & Export** | SQLite storage; search; CSV, Excel, TXT and PDF export; delete with confirmation |
| **Analytics** | Category distribution chart; monthly activity chart; stats cards; powered by Chart.js |
| **UI/UX** | Dark/light theme toggle; responsive sidebar navigation; professional SaaS design; toast notifications |

## System Architecture

```
┌────────────────────────────────────────────────────┐
│                   Browser (UI)                     │
│   HTML5 / CSS3 / JavaScript / Chart.js             │
└──────────────────────┬─────────────────────────────┘
                       │  HTTP
┌──────────────────────▼─────────────────────────────┐
│               Flask Web Server (app.py)            │
│   Routes · API endpoints · File handling           │
├────────┬──────────┬──────────┬──────────┬──────────┤
│  OCR   │ Classify │ Extract  │Summarise │   TTS    │
│ Engine │   (SVM)  │  (Regex) │(HF/TFIDF)│(pyttsx3) │
├────────┴──────────┴──────────┴──────────┴──────────┤
│              SQLite Database (history)              │
└────────────────────────────────────────────────────┘
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.10+ | Core language |
| Flask | Web framework |
| SQLite | Database |
| PyMuPDF (fitz) | PDF text extraction |
| EasyOCR | Optical character recognition |
| OpenCV | Image preprocessing |
| scikit-learn | Document classification (TF-IDF + SVM) |
| HuggingFace Transformers | Abstractive summarisation (distilbart-cnn-12-6) |
| pyttsx3 / gTTS | Text-to-speech |
| Chart.js | Analytics charts |
| HTML5 / CSS3 / JavaScript | Frontend |
| openpyxl / fpdf2 | Excel and PDF export |

## Dataset Information

The document classifier is trained on a **supplementary synthetic dataset** containing **250+ text samples** across five categories:

- **Invoice** (52 samples) — invoice numbers, line items, taxes, totals, GSTINs
- **Receipt** (52 samples) — store receipts, payment confirmations, transaction details
- **Letter** (52 samples) — formal/business letters, applications, recommendations
- **Report** (52 samples) — financial reports, incident reports, research reports
- **General Document** (52 samples) — meeting minutes, SOPs, manuals, FAQs

> **Note:** This is a synthetic dataset created specifically for this project, not a public benchmark. It demonstrates the ML pipeline and achieves high accuracy on its own distribution but may need fine-tuning for production use on real-world documents.

## ML Training Procedure

1. **Vectorisation:** TF-IDF with max 5000 features, unigrams + bigrams, sublinear TF scaling
2. **Classifier:** `CalibratedClassifierCV(LinearSVC(max_iter=10000), cv=3)` — provides calibrated probability estimates
3. **Split:** 80% train / 20% test with stratification
4. **Evaluation:** Classification report, confusion matrix, per-class precision/recall/F1

## Installation Instructions

```bash
# 1. Clone or download the project
cd DocuMind-AI

# 2. (Recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the document classifier
python training/train_classifier.py

# 5. Run the application
python app.py

# 6. Open in browser
#    http://localhost:5000
```

## Model Download Instructions

The HuggingFace summarisation model (`sshleifer/distilbart-cnn-12-6`, ~1.2 GB) downloads automatically on first use. If the download fails or the machine lacks internet, the system falls back to extractive summarisation using TF-IDF sentence scoring. All other modules remain fully functional.

## Commands

```bash
# Train classifier
python training/train_classifier.py

# Evaluate classifier
python training/evaluate_classifier.py

# Run application
python app.py

# Run tests
python -m pytest tests/ -v
```

## Project Structure

```
DocuMind-AI/
├── app.py                          # Flask application (main entry point)
├── config.py                       # Configuration
├── requirements.txt                # Python dependencies
├── README.md
├── .gitignore
├── database/
│   ├── __init__.py
│   └── db.py                       # SQLite operations
├── models/
│   ├── __init__.py
│   ├── ocr_engine.py               # PyMuPDF + EasyOCR hybrid
│   ├── document_classifier.py      # TF-IDF + SVM classifier
│   ├── summarizer.py               # HuggingFace + extractive fallback
│   ├── information_extractor.py    # Regex-based entity extraction
│   └── tts_engine.py               # pyttsx3 + gTTS
├── training/
│   ├── __init__.py
│   ├── train_classifier.py         # Training script + synthetic dataset
│   └── evaluate_classifier.py      # Evaluation script
├── utils/
│   ├── __init__.py
│   ├── validators.py               # File validation
│   ├── image_processing.py         # OpenCV preprocessing
│   ├── pdf_utils.py                # PyMuPDF utilities
│   └── export_utils.py             # CSV/Excel/TXT/PDF export
├── templates/
│   ├── base.html                   # Layout with sidebar
│   ├── dashboard.html
│   ├── upload.html
│   ├── results.html
│   ├── history.html
│   ├── analytics.html
│   └── settings.html
├── static/
│   ├── css/style.css
│   ├── js/app.js
│   ├── js/charts.js
│   ├── uploads/                    # Uploaded files
│   ├── audio/                      # TTS audio files
│   └── exports/                    # Export files
└── tests/
    ├── __init__.py
    ├── test_routes.py
    ├── test_extraction.py
    └── test_classifier.py
```

## Limitations

- **Synthetic training data** — classifier is trained on generated samples, not a large-scale real-world dataset
- **OCR accuracy** — depends on input image quality; heavily degraded/skewed images may extract poorly
- **Summarisation model** — requires ~1.2 GB download on first run; falls back to extractive if unavailable
- **TTS quality** — depends on available system voices (pyttsx3) or internet (gTTS)
- **Entity extraction** — uses rule-based regex patterns, not a trained NER model; may miss unusual formats
- **Language** — designed for English documents primarily
- **Single-user** — no authentication system; intended for local demonstration

## Future Enhancements

- Multi-language OCR and TTS support
- Cloud deployment (Docker, AWS/GCP)
- User authentication and role-based access
- Trained NER model for entity extraction
- Document comparison and version tracking
- Batch processing with progress tracking
- REST API for third-party integration
- Advanced analytics with trend analysis

## License

MIT License — free for academic and personal use.

## Acknowledgments

- [Flask](https://flask.palletsprojects.com/) web framework
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) for optical character recognition
- [HuggingFace Transformers](https://huggingface.co/transformers/) for summarisation models
- [scikit-learn](https://scikit-learn.org/) for machine learning
- [PyMuPDF](https://pymupdf.readthedocs.io/) for PDF processing
- [Chart.js](https://www.chartjs.org/) for data visualisation
