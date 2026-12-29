"""DocuMind AI — Flask application (main entry point)."""

import os
import sys
import json
import time
import uuid
import logging
from datetime import datetime, timezone

from flask import (Flask, render_template, request, jsonify,
                   send_file, redirect, url_for, abort)
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

load_dotenv()

from config import Config, ensure_directories

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Config.LOG_FILE, encoding='utf-8'),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config['SECRET_KEY'] = Config.SECRET_KEY
app.config['MAX_CONTENT_LENGTH'] = Config.MAX_FILE_SIZE

ensure_directories()

from database.db import (init_db, save_document, get_document,
                          get_all_documents, search_documents,
                          delete_document, get_category_stats,
                          get_recent_documents, get_total_count,
                          update_document, get_monthly_stats)
init_db()

# ---------------------------------------------------------------------------
# Lazy-loaded ML singletons
# ---------------------------------------------------------------------------
_ocr = _clf = _summ = _ext = _tts = None

def get_ocr():
    global _ocr
    if _ocr is None:
        from models.ocr_engine import OCREngine
        _ocr = OCREngine()
    return _ocr

def get_clf():
    global _clf
    if _clf is None:
        from models.document_classifier import DocumentClassifier
        _clf = DocumentClassifier()
    return _clf

def get_summ():
    global _summ
    if _summ is None:
        from models.summarizer import DocumentSummarizer
        _summ = DocumentSummarizer()
    return _summ

def get_ext():
    global _ext
    if _ext is None:
        from models.information_extractor import InformationExtractor
        _ext = InformationExtractor()
    return _ext

def get_tts():
    global _tts
    if _tts is None:
        from models.tts_engine import TTSEngine
        _tts = TTSEngine()
    return _tts

# ---------------------------------------------------------------------------
# Template helpers
# ---------------------------------------------------------------------------
@app.context_processor
def inject_now():
    return {'now': datetime.now(timezone.utc)}

# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------

@app.route('/')
def dashboard():
    total = get_total_count()
    categories = get_category_stats()
    recent = get_recent_documents(5)
    stats = {
        'total': total,
        'categories': categories,
        'recent_count': len(recent),
    }
    return render_template('dashboard.html', stats=stats, recent_docs=recent)


@app.route('/upload')
def upload_page():
    return render_template('upload.html')


@app.route('/results/<int:doc_id>')
def results_page(doc_id):
    doc = get_document(doc_id)
    if not doc:
        abort(404)

    # Build pages list
    meta = doc.get('metadata') or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except (json.JSONDecodeError, TypeError):
            meta = {}
    pages = meta.get('pages', [])
    if not pages and doc.get('extracted_text'):
        pages = [{'page_num': 1, 'text': doc['extracted_text'], 'method': 'digital'}]

    entities = doc.get('extracted_fields') or {}
    if isinstance(entities, str):
        try:
            entities = json.loads(entities)
        except (json.JSONDecodeError, TypeError):
            entities = {}

    return render_template('results.html', document=doc, pages=pages, entities=entities)


@app.route('/history')
def history_page():
    q = request.args.get('q', '').strip()
    docs = search_documents(q) if q else get_all_documents()
    return render_template('history.html', documents=docs, query=q)


@app.route('/analytics')
def analytics_page():
    return render_template('analytics.html')


@app.route('/settings')
def settings_page():
    return render_template('settings.html')

# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.route('/api/upload', methods=['POST'])
def api_upload():
    if 'document' not in request.files:
        return jsonify(success=False, error='No file uploaded.'), 400

    file = request.files['document']
    if not file or not file.filename:
        return jsonify(success=False, error='Empty filename.'), 400

    from utils.validators import validate_upload
    ok, msg = validate_upload(file)
    if not ok:
        return jsonify(success=False, error=msg), 400

    try:
        start = time.time()
        orig_name = file.filename
        ext = orig_name.rsplit('.', 1)[-1].lower() if '.' in orig_name else ''
        safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(orig_name)}"
        save_path = os.path.join(Config.UPLOAD_FOLDER, safe_name)
        file.save(save_path)
        logger.info(f"File saved: {save_path}")

        # --- Extract text ---
        ocr_result = get_ocr().extract(save_path)
        full_text = ocr_result.get('full_text', '')
        pages = ocr_result.get('pages', [])
        num_pages = ocr_result.get('num_pages', 1)

        # --- Classify ---
        clf_result = get_clf().classify(full_text)
        category = clf_result['category']
        confidence = clf_result['confidence']

        # --- Extract info ---
        entities = get_ext().extract(full_text, category)

        # --- Summarise ---
        summ_result = get_summ().summarize(full_text, mode='short')
        summary = summ_result['summary']
        key_points = summ_result['key_points']
        keywords = summ_result['keywords']

        processing_time = round(time.time() - start, 2)

        metadata = {
            'pages': pages,
            'ocr_method': ocr_result.get('method', ''),
            'summarization_method': summ_result.get('method', ''),
            'classifier_loaded': get_clf().is_loaded(),
        }

        doc_id = save_document(
            filename=orig_name,
            file_type=ext,
            num_pages=num_pages,
            extracted_text=full_text,
            category=category,
            confidence=confidence,
            extracted_fields=entities,
            summary=summary,
            key_points=key_points,
            keywords=keywords,
            processing_time=processing_time,
            original_path=save_path,
            metadata=metadata,
        )

        logger.info(f"Document processed: id={doc_id}, category={category}, time={processing_time}s")
        return jsonify(success=True, doc_id=doc_id, filename=orig_name,
                       message='Document processed successfully.')
    except Exception as e:
        logger.exception("Upload processing failed")
        return jsonify(success=False, error=str(e)), 500


@app.route('/api/documents/<int:doc_id>', methods=['DELETE'])
def api_delete(doc_id):
    doc = get_document(doc_id)
    if doc and doc.get('original_path') and os.path.exists(doc['original_path']):
        try:
            os.remove(doc['original_path'])
        except OSError:
            pass
    ok = delete_document(doc_id)
    return jsonify(success=ok)


@app.route('/api/documents/<int:doc_id>/export/csv')
def api_export_csv(doc_id):
    doc = get_document(doc_id)
    if not doc:
        return jsonify(error='Not found'), 404
    from utils.export_utils import export_to_csv
    out = os.path.join(Config.EXPORT_FOLDER, f"doc_{doc_id}_{uuid.uuid4().hex[:6]}.csv")
    export_to_csv(doc, out)
    return send_file(out, as_attachment=True,
                     download_name=f"{doc['filename']}_export.csv")


@app.route('/api/documents/<int:doc_id>/export/excel')
def api_export_excel(doc_id):
    doc = get_document(doc_id)
    if not doc:
        return jsonify(error='Not found'), 404
    from utils.export_utils import export_to_excel
    out = os.path.join(Config.EXPORT_FOLDER, f"doc_{doc_id}_{uuid.uuid4().hex[:6]}.xlsx")
    path = export_to_excel(doc, out)
    name = f"{doc['filename']}_export" + ('.xlsx' if path.endswith('.xlsx') else '.csv')
    return send_file(path, as_attachment=True, download_name=name)


@app.route('/api/documents/<int:doc_id>/summary/txt')
def api_summary_txt(doc_id):
    doc = get_document(doc_id)
    if not doc:
        return jsonify(error='Not found'), 404
    from utils.export_utils import export_summary_to_txt
    out = os.path.join(Config.EXPORT_FOLDER, f"summary_{doc_id}.txt")
    export_summary_to_txt(doc, out)
    return send_file(out, as_attachment=True,
                     download_name=f"{doc['filename']}_summary.txt")


@app.route('/api/documents/<int:doc_id>/summary/pdf')
def api_summary_pdf(doc_id):
    doc = get_document(doc_id)
    if not doc:
        return jsonify(error='Not found'), 404
    from utils.export_utils import export_summary_to_pdf
    out = os.path.join(Config.EXPORT_FOLDER, f"summary_{doc_id}.pdf")
    path = export_summary_to_pdf(doc, out)
    name = f"{doc['filename']}_summary" + ('.pdf' if path.endswith('.pdf') else '.txt')
    return send_file(path, as_attachment=True, download_name=name)


@app.route('/api/tts', methods=['POST'])
def api_tts():
    data = request.get_json(silent=True) or {}
    text = data.get('text', '')
    lang = data.get('lang', 'en')
    doc_id = data.get('doc_id', 0)

    if not text.strip():
        return jsonify(success=False, error='No text provided.'), 400

    out_name = f"tts_{doc_id}_{uuid.uuid4().hex[:8]}"
    out_path = os.path.join(Config.AUDIO_FOLDER, out_name)
    result = get_tts().generate_speech(text, out_path, lang)

    if result['success']:
        audio_url = '/static/audio/' + os.path.basename(result['audio_path'])
        return jsonify(success=True, audio_url=audio_url, format=result['format'])
    return jsonify(success=False, error=result.get('error', 'TTS failed.')), 500


@app.route('/api/stats')
def api_stats():
    return jsonify(
        total=get_total_count(),
        categories=get_category_stats(),
        monthly=get_monthly_stats(),
        recent=[_serialise_doc(d) for d in get_recent_documents(10)],
    )


@app.route('/api/summarize/<int:doc_id>', methods=['POST'])
def api_summarize(doc_id):
    doc = get_document(doc_id)
    if not doc:
        return jsonify(success=False, error='Document not found.'), 404

    data = request.get_json(silent=True) or {}
    mode = data.get('mode', 'short')
    result = get_summ().summarize(doc.get('extracted_text', ''), mode)

    update_document(doc_id,
                    summary=result['summary'],
                    key_points=result['key_points'],
                    keywords=result['keywords'])

    return jsonify(success=True, **result)


@app.route('/api/update-fields/<int:doc_id>', methods=['POST'])
def api_update_fields(doc_id):
    doc = get_document(doc_id)
    if not doc:
        return jsonify(success=False, error='Not found.'), 404
    data = request.get_json(silent=True) or {}
    ef = doc.get('extracted_fields') or {}
    if isinstance(ef, str):
        try:
            ef = json.loads(ef)
        except (json.JSONDecodeError, TypeError):
            ef = {}
    ds = ef.get('document_specific', {})
    for key, val in data.items():
        if key in ds:
            ds[key]['value'] = val
    ef['document_specific'] = ds
    update_document(doc_id, extracted_fields=ef)
    return jsonify(success=True)

# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(e):
    if request.path.startswith('/api/'):
        return jsonify(error='Not found'), 404
    return render_template('base.html', error_code=404, error_message='Page not found'), 404


@app.errorhandler(413)
def too_large(e):
    return jsonify(success=False, error='File too large. Maximum size is 50 MB.'), 413


@app.errorhandler(500)
def server_error(e):
    if request.path.startswith('/api/'):
        return jsonify(error='Internal server error'), 500
    return render_template('base.html', error_code=500, error_message='Internal server error'), 500

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _serialise_doc(doc):
    """Make a document dict JSON-safe."""
    d = dict(doc) if not isinstance(doc, dict) else doc.copy()
    for k, v in d.items():
        if isinstance(v, datetime):
            d[k] = v.isoformat()
    return d

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("\n  DocuMind AI — Starting server …")
    print("  Open http://localhost:5000 in your browser.\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
