"""Hybrid OCR engine using PyMuPDF for digital PDFs and EasyOCR for scanned content."""

import os
import logging
import numpy as np

logger = logging.getLogger(__name__)


class OCREngine:
    """Extract text from PDFs and images using PyMuPDF + EasyOCR."""

    def __init__(self):
        self.reader = None  # Lazy-loaded EasyOCR reader

    def _ensure_reader(self):
        """Lazy-load the EasyOCR reader."""
        if self.reader is None:
            try:
                import easyocr
                self.reader = easyocr.Reader(['en'], gpu=False, verbose=False)
                logger.info("EasyOCR reader initialized.")
            except Exception as e:
                logger.error(f"Failed to initialize EasyOCR: {e}")
                raise RuntimeError(f"EasyOCR initialization failed: {e}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, filepath):
        """Main entry point – detect file type and route.

        Returns:
            dict with keys: pages, full_text, num_pages, method
        """
        ext = os.path.splitext(filepath)[1].lower()
        if ext == '.pdf':
            return self.extract_from_pdf(filepath)
        elif ext in ('.png', '.jpg', '.jpeg'):
            return self.extract_from_image(filepath)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    def extract_from_pdf(self, filepath):
        """Extract text from a PDF.

        Strategy:
        1. Try PyMuPDF digital extraction first.
        2. For pages with < 50 chars, fall back to OCR.
        """
        from utils.pdf_utils import extract_text_pymupdf

        result = extract_text_pymupdf(filepath)
        pages = result.get('pages', [])
        num_pages = result.get('num_pages', 0)
        if num_pages == 0:
            return {'pages': [], 'full_text': '', 'num_pages': 0, 'method': 'digital'}

        final_pages = []
        methods_used = set()

        for page_info in pages:
            page_num = page_info['page_num']
            text = page_info['text']

            if len(text.strip()) >= 50:
                # Sufficient text extracted digitally
                final_pages.append({
                    'page_num': page_num,
                    'text': text,
                    'method': 'digital'
                })
                methods_used.add('digital')
            else:
                # Try OCR on this page
                ocr_text = self._ocr_pdf_page(filepath, page_num - 1)  # 0-indexed
                if ocr_text and len(ocr_text.strip()) > len(text.strip()):
                    final_pages.append({
                        'page_num': page_num,
                        'text': ocr_text.strip(),
                        'method': 'ocr'
                    })
                    methods_used.add('ocr')
                else:
                    final_pages.append({
                        'page_num': page_num,
                        'text': text,
                        'method': 'digital'
                    })
                    methods_used.add('digital')

        full_text = '\n\n'.join(p['text'] for p in final_pages)
        if len(methods_used) > 1:
            method = 'mixed'
        elif 'ocr' in methods_used:
            method = 'ocr'
        else:
            method = 'digital'

        return {
            'pages': final_pages,
            'full_text': full_text,
            'num_pages': num_pages,
            'method': method
        }

    def extract_from_image(self, filepath):
        """Extract text from an image using EasyOCR."""
        try:
            from utils.image_processing import preprocess_for_ocr
            preprocessed = preprocess_for_ocr(filepath)
        except Exception as e:
            logger.warning(f"Image preprocessing failed, using raw image: {e}")
            preprocessed = None

        if preprocessed is not None:
            text, confidence = self._ocr_image(preprocessed)
        else:
            # Try reading raw image
            try:
                import cv2
                raw = cv2.imread(filepath)
                if raw is not None:
                    text, confidence = self._ocr_image(raw)
                else:
                    text, confidence = '', 0.0
            except Exception:
                text, confidence = '', 0.0

        return {
            'pages': [{'page_num': 1, 'text': text.strip(), 'method': 'ocr'}],
            'full_text': text.strip(),
            'num_pages': 1,
            'method': 'ocr',
            'confidence': confidence
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ocr_pdf_page(self, pdf_path, page_index):
        """Convert a single PDF page to image and OCR it."""
        try:
            from utils.image_processing import convert_pdf_page_to_image
            img = convert_pdf_page_to_image(pdf_path, page_index)
            if img is None:
                return ''
            text, _ = self._ocr_image(img)
            return text
        except Exception as e:
            logger.warning(f"OCR on PDF page {page_index} failed: {e}")
            return ''

    def _ocr_image(self, image):
        """Run EasyOCR on a numpy array.

        Returns:
            (combined_text, average_confidence)
        """
        self._ensure_reader()
        try:
            results = self.reader.readtext(image)
            if not results:
                return '', 0.0
            texts = []
            confidences = []
            for (bbox, text, conf) in results:
                texts.append(text)
                confidences.append(conf)
            combined = ' '.join(texts)
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
            return combined, avg_conf
        except Exception as e:
            logger.error(f"EasyOCR readtext failed: {e}")
            return '', 0.0
