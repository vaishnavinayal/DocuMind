"""Export utilities for CSV, Excel, TXT, and PDF."""

import csv
import os
import logging
import json

logger = logging.getLogger(__name__)


def _safe(val, default=''):
    """Return val if truthy, else default."""
    if val is None:
        return default
    return val


def format_extracted_fields_for_export(extracted_fields):
    """Flatten extracted fields dict into rows of [Field, Value, Confidence]."""
    rows = []
    if not extracted_fields or not isinstance(extracted_fields, dict):
        return rows

    general = extracted_fields.get('general', {})
    for entity_type, entities in general.items():
        if isinstance(entities, list):
            for ent in entities:
                rows.append([
                    entity_type.replace('_', ' ').title(),
                    ent.get('value', ''),
                    ent.get('confidence', '')
                ])

    doc_specific = extracted_fields.get('document_specific', {})
    for field_name, info in doc_specific.items():
        if isinstance(info, dict):
            rows.append([
                field_name.replace('_', ' ').title(),
                info.get('value', 'Not found'),
                info.get('confidence', '')
            ])

    return rows


def export_to_csv(document_data, output_path):
    """Export document data to a CSV file. Returns the output path."""
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Property', 'Value'])
            writer.writerow(['Filename', _safe(document_data.get('filename'))])
            writer.writerow(['File Type', _safe(document_data.get('file_type'))])
            writer.writerow(['Pages', _safe(document_data.get('num_pages'))])
            writer.writerow(['Upload Date', _safe(document_data.get('upload_date'))])
            writer.writerow(['Category', _safe(document_data.get('category'))])
            writer.writerow(['Confidence', f"{(document_data.get('confidence') or 0) * 100:.1f}%"])
            writer.writerow(['Processing Time', f"{_safe(document_data.get('processing_time'), 0):.2f}s"])
            writer.writerow([])
            writer.writerow(['--- Extracted Information ---', ''])

            ef = document_data.get('extracted_fields', {})
            if isinstance(ef, str):
                try:
                    ef = json.loads(ef)
                except (json.JSONDecodeError, TypeError):
                    ef = {}

            field_rows = format_extracted_fields_for_export(ef)
            if field_rows:
                writer.writerow(['Field', 'Value', 'Confidence'])
                for row in field_rows:
                    writer.writerow(row)

            writer.writerow([])
            writer.writerow(['--- Summary ---', ''])
            writer.writerow(['Summary', _safe(document_data.get('summary'))])

            kp = document_data.get('key_points', [])
            if isinstance(kp, str):
                try:
                    kp = json.loads(kp)
                except (json.JSONDecodeError, TypeError):
                    kp = []
            if kp:
                writer.writerow([])
                writer.writerow(['--- Key Points ---'])
                for point in kp:
                    writer.writerow([f'• {point}'])

        logger.info(f"CSV exported to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"CSV export failed: {e}")
        raise


def export_to_excel(document_data, output_path):
    """Export document data to Excel. Falls back to CSV if openpyxl missing."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment, PatternFill
    except ImportError:
        logger.warning("openpyxl not installed – falling back to CSV export.")
        csv_path = output_path.rsplit('.', 1)[0] + '.csv'
        return export_to_csv(document_data, csv_path)

    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        wb = Workbook()
        ws = wb.active
        ws.title = "Document Info"

        header_font = Font(bold=True, size=12)
        header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
        header_text = Font(bold=True, color="FFFFFF")

        ws.append(["DocuMind AI - Document Export"])
        ws['A1'].font = Font(bold=True, size=14)
        ws.append([])

        info = [
            ("Filename", _safe(document_data.get('filename'))),
            ("File Type", _safe(document_data.get('file_type'))),
            ("Pages", _safe(document_data.get('num_pages'))),
            ("Upload Date", _safe(document_data.get('upload_date'))),
            ("Category", _safe(document_data.get('category'))),
            ("Confidence", f"{(document_data.get('confidence') or 0) * 100:.1f}%"),
            ("Processing Time", f"{_safe(document_data.get('processing_time'), 0):.2f}s"),
        ]
        for label, value in info:
            ws.append([label, str(value)])
            ws[f'A{ws.max_row}'].font = Font(bold=True)

        ws.append([])
        ws.append(["Extracted Information"])
        ws[f'A{ws.max_row}'].font = header_font

        ef = document_data.get('extracted_fields', {})
        if isinstance(ef, str):
            try:
                ef = json.loads(ef)
            except (json.JSONDecodeError, TypeError):
                ef = {}

        field_rows = format_extracted_fields_for_export(ef)
        if field_rows:
            row_num = ws.max_row + 1
            ws.append(["Field", "Value", "Confidence"])
            for cell in ws[ws.max_row]:
                cell.font = header_text
                cell.fill = header_fill
            for row in field_rows:
                ws.append(row)

        ws.append([])
        ws.append(["Summary"])
        ws[f'A{ws.max_row}'].font = header_font
        ws.append([_safe(document_data.get('summary'))])

        kp = document_data.get('key_points', [])
        if isinstance(kp, str):
            try:
                kp = json.loads(kp)
            except (json.JSONDecodeError, TypeError):
                kp = []
        if kp:
            ws.append([])
            ws.append(["Key Points"])
            ws[f'A{ws.max_row}'].font = header_font
            for point in kp:
                ws.append([f"• {point}"])

        ws.column_dimensions['A'].width = 25
        ws.column_dimensions['B'].width = 50
        ws.column_dimensions['C'].width = 15

        wb.save(output_path)
        logger.info(f"Excel exported to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Excel export failed: {e}")
        raise


def export_summary_to_txt(document_data, output_path):
    """Write a formatted text summary file."""
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("  DocuMind AI — Document Summary\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Filename : {_safe(document_data.get('filename'))}\n")
            f.write(f"Category : {_safe(document_data.get('category'))}\n")
            f.write(f"Confidence: {(document_data.get('confidence') or 0) * 100:.1f}%\n")
            f.write(f"Pages    : {_safe(document_data.get('num_pages'))}\n")
            f.write(f"Date     : {_safe(document_data.get('upload_date'))}\n\n")

            f.write("-" * 60 + "\n")
            f.write("SUMMARY\n")
            f.write("-" * 60 + "\n")
            f.write(_safe(document_data.get('summary'), 'No summary available.') + "\n\n")

            kp = document_data.get('key_points', [])
            if isinstance(kp, str):
                try:
                    kp = json.loads(kp)
                except (json.JSONDecodeError, TypeError):
                    kp = []
            if kp:
                f.write("-" * 60 + "\n")
                f.write("KEY POINTS\n")
                f.write("-" * 60 + "\n")
                for i, point in enumerate(kp, 1):
                    f.write(f"  {i}. {point}\n")
                f.write("\n")

            kw = document_data.get('keywords', [])
            if isinstance(kw, str):
                try:
                    kw = json.loads(kw)
                except (json.JSONDecodeError, TypeError):
                    kw = []
            if kw:
                f.write("-" * 60 + "\n")
                f.write("KEYWORDS\n")
                f.write("-" * 60 + "\n")
                f.write(", ".join(kw) + "\n")

        logger.info(f"TXT summary exported to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"TXT export failed: {e}")
        raise


def export_summary_to_pdf(document_data, output_path):
    """Generate a simple PDF summary. Falls back to TXT if fpdf2 is missing."""
    try:
        from fpdf import FPDF
    except ImportError:
        logger.warning("fpdf2 not installed – falling back to TXT export.")
        txt_path = output_path.rsplit('.', 1)[0] + '.txt'
        return export_summary_to_txt(document_data, txt_path)

    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Title
        pdf.set_font('Helvetica', 'B', 18)
        pdf.cell(0, 12, 'DocuMind AI - Document Summary', new_x="LMARGIN", new_y="NEXT", align='C')
        pdf.ln(5)

        # Metadata
        pdf.set_font('Helvetica', '', 11)
        meta_lines = [
            f"Filename: {_safe(document_data.get('filename'))}",
            f"Category: {_safe(document_data.get('category'))}",
            f"Confidence: {(document_data.get('confidence') or 0) * 100:.1f}%",
            f"Pages: {_safe(document_data.get('num_pages'))}",
            f"Date: {_safe(document_data.get('upload_date'))}",
        ]
        for line in meta_lines:
            pdf.cell(0, 7, line, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

        # Summary
        pdf.set_font('Helvetica', 'B', 13)
        pdf.cell(0, 9, 'Summary', new_x="LMARGIN", new_y="NEXT")
        pdf.set_font('Helvetica', '', 10)
        summary_text = _safe(document_data.get('summary'), 'No summary available.')
        # Encode to latin-1 safe characters
        safe_text = summary_text.encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 6, safe_text)
        pdf.ln(4)

        # Key points
        kp = document_data.get('key_points', [])
        if isinstance(kp, str):
            try:
                kp = json.loads(kp)
            except (json.JSONDecodeError, TypeError):
                kp = []
        if kp:
            pdf.set_font('Helvetica', 'B', 13)
            pdf.cell(0, 9, 'Key Points', new_x="LMARGIN", new_y="NEXT")
            pdf.set_font('Helvetica', '', 10)
            for i, point in enumerate(kp, 1):
                safe_p = str(point).encode('latin-1', 'replace').decode('latin-1')
                pdf.multi_cell(0, 6, f"  {i}. {safe_p}")
            pdf.ln(4)

        # Keywords
        kw = document_data.get('keywords', [])
        if isinstance(kw, str):
            try:
                kw = json.loads(kw)
            except (json.JSONDecodeError, TypeError):
                kw = []
        if kw:
            pdf.set_font('Helvetica', 'B', 13)
            pdf.cell(0, 9, 'Keywords', new_x="LMARGIN", new_y="NEXT")
            pdf.set_font('Helvetica', '', 10)
            kw_text = ", ".join(str(k) for k in kw)
            safe_kw = kw_text.encode('latin-1', 'replace').decode('latin-1')
            pdf.multi_cell(0, 6, safe_kw)

        pdf.output(output_path)
        logger.info(f"PDF summary exported to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"PDF export failed: {e}")
        raise
