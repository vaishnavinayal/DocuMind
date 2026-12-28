#!/usr/bin/env python
"""Evaluate the trained document classifier."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from config import Config


def main():
    print("=" * 60)
    print("  DocuMind AI — Classifier Evaluation")
    print("=" * 60)

    vec_path = os.path.join(Config.MODEL_PATH, 'tfidf_vectorizer.joblib')
    clf_path = os.path.join(Config.MODEL_PATH, 'document_classifier.joblib')

    if not os.path.exists(vec_path) or not os.path.exists(clf_path):
        print("ERROR: Model files not found. Run train_classifier.py first.")
        return

    vectorizer = joblib.load(vec_path)
    classifier = joblib.load(clf_path)
    print("Model loaded successfully.\n")

    # Small demonstration test set (2 per category)
    test_samples = [
        ("Invoice No: INV-9999 Date: 2024-12-01 Bill To: Demo Corp Item: Consulting Qty: 10 Rate: $100 Subtotal: $1000 Tax: $80 Total: $1080 Due Date: 2025-01-01", "Invoice"),
        ("TAX INVOICE GSTIN: 29AABCT9999L1ZM Vendor: TestCo Pvt Ltd Invoice Number: TI-5555 Qty: 5 Unit Price: Rs.200 CGST: Rs.90 Total: Rs.1090", "Invoice"),
        ("RECEIPT Store: TestMart Date: 2024-11-15 Item: Groceries $45.00 Tax: $3.60 Total: $48.60 Payment: Cash Change: $1.40 Thank you!", "Receipt"),
        ("Payment Receipt No: PR-888 Received from: Jane Doe Amount: $2500 For: Monthly Rent Payment Method: Bank Transfer Date: 2024-10-01", "Receipt"),
        ("Dear Sir, I am writing to request a transfer to the Mumbai branch. I have been working in Delhi for three years and my family has relocated. Please consider my application. Yours sincerely, Ramesh Gupta", "Letter"),
        ("To Whom It May Concern, This certifies that Ms. Test Employee has been employed since 2020 as Senior Developer with annual salary of $90,000. Issued for bank loan purposes. Sincerely, HR Manager", "Letter"),
        ("QUARTERLY REPORT Q4 2024 Executive Summary: Revenue grew 15% YoY. Net profit margin 20%. Key findings include strong APAC growth. Methodology: GAAP analysis. Conclusion: On track for annual targets. Recommendation: Increase marketing spend.", "Report"),
        ("INCIDENT REPORT IR-2024-999 Date: Oct 2024 Location: Building C Description: Water leak in server room. Root Cause: Pipe corrosion. Corrective Action: Replace piping, install leak sensors. Status: Resolved.", "Report"),
        ("MEETING MINUTES Date: Nov 2024 Attendees: Team Alpha Agenda: Sprint review, backlog grooming. Discussion: Completed 15 stories, 3 carried over. Action Items: Update documentation by Friday. Next Meeting: Dec 5.", "General Document"),
        ("STANDARD OPERATING PROCEDURE SOP-100 Title: Equipment Calibration. Purpose: Ensure measurement accuracy. Scope: All lab instruments. Procedure: 1. Check calibration schedule. 2. Run reference standards. 3. Record results. 4. Flag deviations.", "General Document"),
    ]

    texts = [s[0] for s in test_samples]
    labels = [s[1] for s in test_samples]

    X = vectorizer.transform(texts)
    preds = classifier.predict(X)
    probas = classifier.predict_proba(X)

    acc = accuracy_score(labels, preds)
    print(f"Accuracy on demo test set: {acc:.2%}\n")
    print("Per-sample results:")
    for i, (txt, true, pred) in enumerate(zip(texts, labels, preds)):
        conf = max(probas[i])
        status = "✓" if true == pred else "✗"
        print(f"  {status} True: {true:<20s} Pred: {pred:<20s} Conf: {conf:.2%}  ({txt[:60]}...)")

    print(f"\nClassification Report:\n{classification_report(labels, preds)}")
    print(f"Confusion Matrix:\n{confusion_matrix(labels, preds, labels=classifier.classes_)}")


if __name__ == '__main__':
    main()
