"""SQLite database module for DocuMind AI."""

import sqlite3
import json
import os
import logging
from datetime import datetime

from config import Config

logger = logging.getLogger(__name__)


def get_db_connection():
    """Get a database connection with Row factory."""
    conn = sqlite3.connect(Config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    """Initialize the database and create tables if they don't exist."""
    try:
        conn = get_db_connection()
        conn.execute('''
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_type TEXT,
                num_pages INTEGER DEFAULT 1,
                upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                extracted_text TEXT,
                category TEXT,
                confidence REAL,
                extracted_fields TEXT,
                summary TEXT,
                key_points TEXT,
                keywords TEXT,
                processing_time REAL,
                original_path TEXT,
                metadata TEXT
            )
        ''')
        conn.commit()
        conn.close()
        logger.info("Database initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise


def _row_to_dict(row):
    """Convert a sqlite3.Row to a dict, parsing JSON fields."""
    if row is None:
        return None
    d = dict(row)
    for field in ('extracted_fields', 'metadata'):
        if d.get(field):
            try:
                d[field] = json.loads(d[field])
            except (json.JSONDecodeError, TypeError):
                pass
    for field in ('key_points', 'keywords'):
        if d.get(field):
            try:
                d[field] = json.loads(d[field])
            except (json.JSONDecodeError, TypeError):
                d[field] = []
        else:
            d[field] = []
    return d


def save_document(filename, file_type, num_pages, extracted_text, category,
                   confidence, extracted_fields, summary, key_points,
                   keywords, processing_time, original_path='', metadata=None):
    """Save a processed document to the database. Returns the new doc_id."""
    try:
        conn = get_db_connection()
        ef_json = json.dumps(extracted_fields) if isinstance(extracted_fields, (dict, list)) else extracted_fields
        kp_json = json.dumps(key_points) if isinstance(key_points, (dict, list)) else key_points
        kw_json = json.dumps(keywords) if isinstance(keywords, (dict, list)) else keywords
        md_json = json.dumps(metadata) if isinstance(metadata, (dict, list)) else metadata

        cursor = conn.execute('''
            INSERT INTO documents
                (filename, file_type, num_pages, extracted_text, category,
                 confidence, extracted_fields, summary, key_points, keywords,
                 processing_time, original_path, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (filename, file_type, num_pages, extracted_text, category,
              confidence, ef_json, summary, kp_json, kw_json,
              processing_time, original_path, md_json))
        conn.commit()
        doc_id = cursor.lastrowid
        conn.close()
        logger.info(f"Saved document '{filename}' with id {doc_id}")
        return doc_id
    except Exception as e:
        logger.error(f"Failed to save document: {e}")
        raise


def get_document(doc_id):
    """Retrieve a single document by ID."""
    try:
        conn = get_db_connection()
        row = conn.execute('SELECT * FROM documents WHERE id = ?', (doc_id,)).fetchone()
        conn.close()
        return _row_to_dict(row)
    except Exception as e:
        logger.error(f"Failed to get document {doc_id}: {e}")
        return None


def get_all_documents():
    """Retrieve all documents, most recent first."""
    try:
        conn = get_db_connection()
        rows = conn.execute('SELECT * FROM documents ORDER BY upload_date DESC').fetchall()
        conn.close()
        return [_row_to_dict(r) for r in rows]
    except Exception as e:
        logger.error(f"Failed to get all documents: {e}")
        return []


def search_documents(query):
    """Search documents by filename or extracted text."""
    try:
        conn = get_db_connection()
        like = f'%{query}%'
        rows = conn.execute(
            'SELECT * FROM documents WHERE filename LIKE ? OR extracted_text LIKE ? ORDER BY upload_date DESC',
            (like, like)
        ).fetchall()
        conn.close()
        return [_row_to_dict(r) for r in rows]
    except Exception as e:
        logger.error(f"Failed to search documents: {e}")
        return []


def delete_document(doc_id):
    """Delete a document by ID."""
    try:
        conn = get_db_connection()
        conn.execute('DELETE FROM documents WHERE id = ?', (doc_id,))
        conn.commit()
        changes = conn.total_changes
        conn.close()
        logger.info(f"Deleted document {doc_id}")
        return True
    except Exception as e:
        logger.error(f"Failed to delete document {doc_id}: {e}")
        return False


def get_category_stats():
    """Get document counts per category."""
    try:
        conn = get_db_connection()
        rows = conn.execute(
            'SELECT category, COUNT(*) as cnt FROM documents GROUP BY category'
        ).fetchall()
        conn.close()
        return {row['category']: row['cnt'] for row in rows if row['category']}
    except Exception as e:
        logger.error(f"Failed to get category stats: {e}")
        return {}


def get_recent_documents(limit=10):
    """Get the most recent documents."""
    try:
        conn = get_db_connection()
        rows = conn.execute(
            'SELECT * FROM documents ORDER BY upload_date DESC LIMIT ?', (limit,)
        ).fetchall()
        conn.close()
        return [_row_to_dict(r) for r in rows]
    except Exception as e:
        logger.error(f"Failed to get recent documents: {e}")
        return []


def get_total_count():
    """Get total number of documents."""
    try:
        conn = get_db_connection()
        row = conn.execute('SELECT COUNT(*) as cnt FROM documents').fetchone()
        conn.close()
        return row['cnt'] if row else 0
    except Exception as e:
        logger.error(f"Failed to get total count: {e}")
        return 0


def update_document(doc_id, **kwargs):
    """Update specific fields of a document."""
    try:
        conn = get_db_connection()
        sets = []
        vals = []
        for key, value in kwargs.items():
            if key in ('extracted_fields', 'metadata') and isinstance(value, (dict, list)):
                value = json.dumps(value)
            elif key in ('key_points', 'keywords') and isinstance(value, (list,)):
                value = json.dumps(value)
            sets.append(f"{key} = ?")
            vals.append(value)
        vals.append(doc_id)
        sql = f"UPDATE documents SET {', '.join(sets)} WHERE id = ?"
        conn.execute(sql, vals)
        conn.commit()
        conn.close()
        logger.info(f"Updated document {doc_id}: {list(kwargs.keys())}")
        return True
    except Exception as e:
        logger.error(f"Failed to update document {doc_id}: {e}")
        return False


def get_monthly_stats():
    """Get document counts per month."""
    try:
        conn = get_db_connection()
        rows = conn.execute('''
            SELECT strftime('%Y-%m', upload_date) as month, COUNT(*) as count
            FROM documents
            GROUP BY month
            ORDER BY month DESC
            LIMIT 12
        ''').fetchall()
        conn.close()
        return [{'month': r['month'], 'count': r['count']} for r in rows]
    except Exception as e:
        logger.error(f"Failed to get monthly stats: {e}")
        return []
