"""Tests for information extraction."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from models.information_extractor import InformationExtractor


class TestExtraction(unittest.TestCase):
    def setUp(self):
        self.ext = InformationExtractor()

    def test_extract_emails(self):
        r = self.ext.extract("Contact us at info@example.com or support@test.org")
        emails = [e['value'] for e in r['general']['emails']]
        self.assertIn('info@example.com', emails)
        self.assertIn('support@test.org', emails)

    def test_extract_phones(self):
        r = self.ext.extract("Call +1-234-567-8901 or (555) 123-4567")
        phones = [p['value'] for p in r['general']['phone_numbers']]
        self.assertTrue(len(phones) >= 1)

    def test_extract_dates(self):
        r = self.ext.extract("Meeting on January 15, 2024 and 2024-03-20")
        dates = [d['value'] for d in r['general']['dates']]
        self.assertTrue(len(dates) >= 1)

    def test_extract_money(self):
        r = self.ext.extract("Total cost was $1,234.56 plus €500")
        money = [m['value'] for m in r['general']['monetary_values']]
        self.assertTrue(len(money) >= 1)

    def test_invoice_fields(self):
        text = "Invoice #12345 Date: 2024-01-15 Subtotal: $500.00 Tax: $50.00 Total: $550.00"
        r = self.ext.extract(text, 'Invoice')
        self.assertIn('invoice_number', r['document_specific'])
        self.assertNotEqual(r['document_specific']['invoice_number']['value'], 'Not found')

    def test_gstin(self):
        r = self.ext.extract("GSTIN: 29AABCT1332L1ZM", 'Invoice')
        self.assertEqual(r['document_specific']['gstin']['value'], '29AABCT1332L1ZM')

    def test_empty_text(self):
        r = self.ext.extract("")
        self.assertIn('general', r)
        self.assertEqual(len(r['general']['emails']), 0)

    def test_no_crash_on_normal_text(self):
        r = self.ext.extract("The quick brown fox jumps over the lazy dog. This is normal text without entities.")
        self.assertIsInstance(r, dict)


if __name__ == '__main__':
    unittest.main()
