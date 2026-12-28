"""PDF utilities using PyMuPDF (fitz)."""

import os
import logging

logger = logging.getLogger(__name__)


def extract_text_pymupdf(filepath):
    """Extract text from each page of a PDF using PyMuPDF.

    Returns:
        dict: {'pages': [{'page_num': int, 'text': str}],
               'full_text': str, 'num_pages': int}
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.error("PyMuPDF (fitz) is not installed.")
        return {'pages': [], 'full_text': '', 'num_pages': 0}

    try:
        doc = fitz.open(filepath)
        pages = []
        all_text_parts = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text") or ''
            pages.append({'page_num': page_num + 1, 'text': text.strip()})
            all_text_parts.append(text.strip())
        doc.close()
        full_text = '\n\n'.join(all_text_parts)
        return {'pages': pages, 'full_text': full_text, 'num_pages': len(pages)}
    except Exception as e:
        logger.error(f"Failed to extract text from PDF: {e}")
        return {'pages': [], 'full_text': '', 'num_pages': 0}


def is_scanned_pdf(filepath):
    """Check if a PDF is likely scanned (very little extractable text)."""
    try:
        import fitz
        doc = fitz.open(filepath)
        total_chars = 0
        num_pages = len(doc)
        for page in doc:
            text = page.get_text("text") or ''
            total_chars += len(text.strip())
        doc.close()
        if num_pages == 0:
            return True
        avg_chars = total_chars / num_pages
        return avg_chars < 50
    except Exception as e:
        logger.error(f"Error checking if PDF is scanned: {e}")
        return False


def get_pdf_metadata(filepath):
    """Return PDF metadata dictionary."""
    try:
        import fitz
        doc = fitz.open(filepath)
        meta = doc.metadata or {}
        doc.close()
        return meta
    except Exception as e:
        logger.error(f"Error reading PDF metadata: {e}")
        return {}


def get_pdf_page_count(filepath):
    """Return the number of pages in a PDF."""
    try:
        import fitz
        doc = fitz.open(filepath)
        count = len(doc)
        doc.close()
        return count
    except Exception as e:
        logger.error(f"Error getting PDF page count: {e}")
        return 0


def pdf_has_images(filepath):
    """Check if the PDF contains embedded images."""
    try:
        import fitz
        doc = fitz.open(filepath)
        for page in doc:
            if page.get_images(full=True):
                doc.close()
                return True
        doc.close()
        return False
    except Exception as e:
        logger.error(f"Error checking PDF images: {e}")
        return False
