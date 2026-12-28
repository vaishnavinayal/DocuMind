"""Tests for document classifier."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from models.document_classifier import DocumentClassifier


class TestClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = DocumentClassifier()

    def test_classify_returns_dict(self):
        r = self.clf.classify("This is a test document with some content.")
        self.assertIn('category', r)
        self.assertIn('confidence', r)
        self.assertIn('all_scores', r)

    def test_empty_text(self):
        r = self.clf.classify("")
        self.assertEqual(r['category'], 'General Document')

    def test_confidence_range(self):
        r = self.clf.classify("Invoice number INV-123 Total amount $500 Tax $50 Due date January 2025")
        self.assertGreaterEqual(r['confidence'], 0.0)
        self.assertLessEqual(r['confidence'], 1.0)

    def test_classify_invoice(self):
        if not self.clf.is_loaded():
            self.skipTest("Model not trained yet")
        r = self.clf.classify("Invoice No INV-2024-999 Bill To: Customer Corp Qty 10 Unit Price $25 Subtotal $250 Tax $25 Total $275 Due Date 2024-12-31 Payment Terms Net 30")
        self.assertEqual(r['category'], 'Invoice')

    def test_classify_receipt(self):
        if not self.clf.is_loaded():
            self.skipTest("Model not trained yet")
        r = self.clf.classify("RECEIPT Store: QuickMart Items: Milk $3.99 Bread $2.49 Total $6.48 Cash Payment Change $3.52 Thank you visit again")
        self.assertEqual(r['category'], 'Receipt')

    def test_all_scores_keys(self):
        if not self.clf.is_loaded():
            self.skipTest("Model not trained yet")
        r = self.clf.classify("Some document text for testing classification.")
        for cat in DocumentClassifier.CATEGORIES:
            self.assertIn(cat, r['all_scores'])


if __name__ == '__main__':
    unittest.main()
