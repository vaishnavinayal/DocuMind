import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    """Configuration class for the DocuMind AI Flask application."""

    SECRET_KEY = os.environ.get('SECRET_KEY')
    BASE_DIR = BASE_DIR
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
    AUDIO_FOLDER = os.path.join(BASE_DIR, 'static', 'audio')
    EXPORT_FOLDER = os.path.join(BASE_DIR, 'static', 'exports')
    DATABASE_PATH = os.path.join(BASE_DIR, 'database', 'documind.db')
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
    ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg'}
    ALLOWED_MIME_TYPES = {'application/pdf', 'image/png', 'image/jpeg', 'image/jpg'}
    MODEL_PATH = os.path.join(BASE_DIR, 'training', 'saved_models')
    LOG_FILE = os.path.join(BASE_DIR, 'app.log')


def ensure_directories():
    """Create all required directories if they do not exist."""
    directories = [
        Config.UPLOAD_FOLDER,
        Config.AUDIO_FOLDER,
        Config.EXPORT_FOLDER,
        Config.MODEL_PATH,
        os.path.dirname(Config.DATABASE_PATH),
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


ensure_directories()
