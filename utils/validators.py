"""File validation utilities for DocuMind AI."""

import os
import logging

from config import Config

logger = logging.getLogger(__name__)

MIME_MAP = {
    'pdf': 'application/pdf',
    'png': 'image/png',
    'jpg': 'image/jpeg',
    'jpeg': 'image/jpeg',
}


def get_file_extension(filename):
    """Return lowercased extension without dot."""
    if '.' in filename:
        return filename.rsplit('.', 1)[1].lower()
    return ''


def allowed_file(filename):
    """Check if the file extension is allowed."""
    return get_file_extension(filename) in Config.ALLOWED_EXTENSIONS


def validate_file_size(content_length):
    """Validate file size against MAX_FILE_SIZE.
    Returns (is_valid, error_message).
    """
    if content_length is None:
        return True, ''
    if content_length > Config.MAX_FILE_SIZE:
        max_mb = Config.MAX_FILE_SIZE / (1024 * 1024)
        size_mb = content_length / (1024 * 1024)
        return False, f'File size ({size_mb:.1f} MB) exceeds maximum allowed size ({max_mb:.0f} MB).'
    return True, ''


def validate_mime_type(mime_type):
    """Validate MIME type. Returns (is_valid, error_message)."""
    if mime_type is None:
        return True, ''  # Cannot verify — allow
    if mime_type in Config.ALLOWED_MIME_TYPES:
        return True, ''
    return False, f'File type "{mime_type}" is not supported. Allowed: PDF, PNG, JPG, JPEG.'


def validate_upload(file):
    """Comprehensive upload validation.
    *file* is a werkzeug FileStorage object.
    Returns (is_valid, error_message).
    """
    if file is None or file.filename is None or file.filename.strip() == '':
        return False, 'No file selected.'

    if not allowed_file(file.filename):
        ext = get_file_extension(file.filename) or '(none)'
        return False, f'File extension ".{ext}" is not supported. Allowed: PDF, PNG, JPG, JPEG.'

    mime_ok, mime_msg = validate_mime_type(file.content_type)
    if not mime_ok:
        return False, mime_msg

    # Check content length from headers if available
    if hasattr(file, 'content_length') and file.content_length:
        size_ok, size_msg = validate_file_size(file.content_length)
        if not size_ok:
            return False, size_msg

    return True, ''
