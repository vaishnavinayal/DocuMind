"""Tests for Flask routes."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest, json, tempfile, io
from app import app
from database.db import init_db


class TestRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config['TESTING'] = True
        init_db()

    def setUp(self):
        self.client = app.test_client()

    def test_dashboard(self):
        r = self.client.get('/')
        self.assertEqual(r.status_code, 200)

    def test_upload_page(self):
        r = self.client.get('/upload')
        self.assertEqual(r.status_code, 200)

    def test_history_page(self):
        r = self.client.get('/history')
        self.assertEqual(r.status_code, 200)

    def test_analytics_page(self):
        r = self.client.get('/analytics')
        self.assertEqual(r.status_code, 200)

    def test_settings_page(self):
        r = self.client.get('/settings')
        self.assertEqual(r.status_code, 200)

    def test_api_stats(self):
        r = self.client.get('/api/stats')
        self.assertEqual(r.status_code, 200)
        data = json.loads(r.data)
        self.assertIn('total', data)

    def test_upload_no_file(self):
        r = self.client.post('/api/upload')
        self.assertEqual(r.status_code, 400)

    def test_upload_invalid_ext(self):
        data = {'document': (io.BytesIO(b'hello'), 'test.txt')}
        r = self.client.post('/api/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(r.status_code, 400)

    def test_results_404(self):
        r = self.client.get('/results/99999')
        self.assertEqual(r.status_code, 404)

    def test_delete_nonexistent(self):
        r = self.client.delete('/api/documents/99999')
        self.assertEqual(r.status_code, 200)


if __name__ == '__main__':
    unittest.main()
