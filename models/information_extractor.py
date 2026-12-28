"""Intelligent information extraction using regex and rule-based NLP."""

import re
import logging

logger = logging.getLogger(__name__)


class InformationExtractor:
    """Extract structured information from document text."""

    def extract(self, text, category='General Document'):
        """Extract entities and document-specific fields.

        Returns:
            dict with general, document_specific, validation, warnings
        """
        if not text:
            return self._empty_result()

        result = {
            'general': self._extract_general(text),
            'document_specific': {},
            'validation': {'total_check': {'status': 'not_applicable', 'message': ''}},
            'warnings': [],
        }

        if category in ('Invoice', 'Receipt'):
            result['document_specific'] = self._extract_invoice_receipt(text)
            result['validation'] = self._validate_totals(result['document_specific'])
            result['warnings'] = self._generate_warnings(result['document_specific'])

        return result

    # ------------------------------------------------------------------
    # General entity extraction
    # ------------------------------------------------------------------

    def _extract_general(self, text):
        return {
            'persons': self._extract_persons(text),
            'organizations': self._extract_orgs(text),
            'dates': self._extract_dates(text),
            'locations': self._extract_locations(text),
            'monetary_values': self._extract_money(text),
            'emails': self._extract_emails(text),
            'phone_numbers': self._extract_phones(text),
        }

    # --- emails ---
    def _extract_emails(self, text):
        pattern = r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}'
        return [{'value': m, 'confidence': 'high'} for m in set(re.findall(pattern, text))]

    # --- phone numbers ---
    def _extract_phones(self, text):
        patterns = [
            r'\+?\d{1,3}[\s\-]?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}',
            r'\(\d{3}\)\s?\d{3}[\-\s]?\d{4}',
            r'\b\d{3}[\-\.\s]\d{3}[\-\.\s]\d{4}\b',
            r'\+91[\s\-]?\d{10}\b',
            r'\b\d{10}\b',
        ]
        found = set()
        for pat in patterns:
            for m in re.findall(pat, text):
                cleaned = re.sub(r'[^\d+() \-]', '', m).strip()
                digits = re.sub(r'\D', '', cleaned)
                if 7 <= len(digits) <= 15:
                    found.add(cleaned)
        return [{'value': v, 'confidence': 'high'} for v in found]

    # --- dates ---
    def _extract_dates(self, text):
        patterns = [
            # DD/MM/YYYY or MM/DD/YYYY
            r'\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b',
            # YYYY-MM-DD
            r'\b\d{4}[\-/]\d{1,2}[\-/]\d{1,2}\b',
            # Month DD, YYYY
            r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
            # DD-Mon-YYYY  (e.g. 15-Jan-2024)
            r'\b\d{1,2}[\-\s](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\-\s,]\s*\d{2,4}\b',
            # Mon DD, YYYY abbreviated
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b',
        ]
        found = set()
        for pat in patterns:
            for m in re.findall(pat, text, re.IGNORECASE):
                found.add(m.strip())
        return [{'value': v, 'confidence': 'medium'} for v in found]

    # --- monetary values ---
    def _extract_money(self, text):
        patterns = [
            r'[\$\£\€\₹]\s?[\d,]+\.?\d*',
            r'\b(?:USD|INR|GBP|EUR|Rs\.?|INR)\s?[\d,]+\.?\d*',
            r'[\d,]+\.?\d*\s?(?:USD|INR|GBP|EUR)',
        ]
        found = set()
        for pat in patterns:
            for m in re.findall(pat, text, re.IGNORECASE):
                found.add(m.strip())
        return [{'value': v, 'confidence': 'high'} for v in found]

    # --- persons ---
    def _extract_persons(self, text):
        patterns = [
            r'(?:Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.|Shri|Smt)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})',
            r'(?:Name|From|To|Attn|Attention|Prepared\s+by|Approved\s+by)\s*[:\-]\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})',
            r'(?:Dear)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})',
        ]
        found = set()
        for pat in patterns:
            for m in re.findall(pat, text):
                name = m.strip()
                if len(name) > 2:
                    found.add(name)
        return [{'value': v, 'confidence': 'medium'} for v in found]

    # --- organisations ---
    def _extract_orgs(self, text):
        suffixes = (
            r'(?:Ltd|LLC|Inc|Corp|Corporation|Company|Co|Pvt|Private|Limited|'
            r'Industries|Technologies|Solutions|Services|Enterprises|Group|'
            r'University|Institute|Bank|Hospital|Foundation|Association)\b\.?'
        )
        pattern = rf'([A-Z][\w&\'\-\. ]*?\s+{suffixes})'
        found = set()
        for m in re.findall(pattern, text):
            name = m[0].strip() if isinstance(m, tuple) else m.strip()
            if len(name) > 3:
                found.add(name)
        # Also look for explicit labels
        label_pat = r'(?:Company|Organization|Organisation|Vendor|Supplier|Firm)\s*[:\-]\s*(.+?)(?:\n|$)'
        for m in re.findall(label_pat, text, re.IGNORECASE):
            name = m.strip().rstrip('.')
            if 3 < len(name) < 80:
                found.add(name)
        return [{'value': v, 'confidence': 'medium'} for v in found]

    # --- locations ---
    def _extract_locations(self, text):
        label_pat = r'(?:Address|City|State|Location|Country|Place|Headquarters)\s*[:\-]\s*(.+?)(?:\n|$)'
        found = set()
        for m in re.findall(label_pat, text, re.IGNORECASE):
            loc = m.strip().rstrip('.')
            if 2 < len(loc) < 100:
                found.add(loc)
        # Pin / ZIP codes
        for m in re.findall(r'\b\d{5,6}\b', text):
            pass  # don't add raw zip codes as locations
        return [{'value': v, 'confidence': 'low'} for v in found]

    # ------------------------------------------------------------------
    # Invoice / Receipt specific fields
    # ------------------------------------------------------------------

    def _extract_invoice_receipt(self, text):
        return {
            'vendor_name': self._find_vendor(text),
            'invoice_number': self._find_invoice_number(text),
            'invoice_date': self._find_invoice_date(text),
            'due_date': self._find_due_date(text),
            'gstin': self._find_gstin(text),
            'subtotal': self._find_subtotal(text),
            'tax_amount': self._find_tax(text),
            'total_amount': self._find_total(text),
            'currency': self._find_currency(text),
        }

    def _find_vendor(self, text):
        pats = [
            r'(?:From|Vendor|Supplier|Company|Bill\s*From|Issued\s*by|Seller)\s*[:\-]\s*(.+?)(?:\n|$)',
        ]
        for p in pats:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                return {'value': m.group(1).strip(), 'confidence': 'medium'}
        # Fallback: first non-empty line that looks like a name
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        for line in lines[:5]:
            if re.match(r'^[A-Z][\w\s&.\'\-]{3,60}$', line) and not re.search(r'\d{3,}', line):
                return {'value': line, 'confidence': 'low'}
        return {'value': 'Not found', 'confidence': 'not_found'}

    def _find_invoice_number(self, text):
        pats = [
            r'(?:Invoice|Inv|Bill|Receipt)\s*(?:#|No\.?|Number|Num)\s*[:\-]?\s*([A-Za-z0-9\-/]+)',
            r'(?:Reference|Ref)\s*(?:#|No\.?|Number)\s*[:\-]?\s*([A-Za-z0-9\-/]+)',
        ]
        for p in pats:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                return {'value': m.group(1).strip(), 'confidence': 'high'}
        return {'value': 'Not found', 'confidence': 'not_found'}

    def _find_invoice_date(self, text):
        pats = [
            r'(?:Invoice\s*Date|Bill\s*Date|Receipt\s*Date|Date\s*of\s*Issue|Dated?)\s*[:\-]?\s*(\S+(?:\s+\S+){0,3})',
        ]
        for p in pats:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                raw = m.group(1).strip().rstrip('.')
                # Quick sanity: should contain a digit
                if re.search(r'\d', raw):
                    return {'value': raw, 'confidence': 'high'}
        # Fallback: first date-like pattern
        dates = self._extract_dates(text)
        if dates:
            return {'value': dates[0]['value'], 'confidence': 'medium'}
        return {'value': 'Not found', 'confidence': 'not_found'}

    def _find_due_date(self, text):
        pats = [
            r'(?:Due\s*Date|Payment\s*Due|Pay\s*By|Due)\s*[:\-]?\s*(\S+(?:\s+\S+){0,3})',
        ]
        for p in pats:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                raw = m.group(1).strip().rstrip('.')
                if re.search(r'\d', raw):
                    return {'value': raw, 'confidence': 'medium'}
        return {'value': 'Not found', 'confidence': 'not_found'}

    def _find_gstin(self, text):
        m = re.search(r'\b(\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d][A-Z])\b', text)
        if m:
            return {'value': m.group(1), 'confidence': 'high'}
        m = re.search(r'(?:GSTIN|GST\s*(?:No|Number|#|IN))\s*[:\-]?\s*([A-Z0-9]{15})', text, re.IGNORECASE)
        if m:
            return {'value': m.group(1), 'confidence': 'medium'}
        return {'value': 'Not found', 'confidence': 'not_found'}

    def _find_subtotal(self, text):
        pats = [
            r'(?:Sub\s*[\-]?\s*Total|Subtotal)\s*[:\-]?\s*(?:Rs\.?|INR|\$|£|€|₹)?\s?([\d,]+\.?\d*)',
        ]
        for p in pats:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                return {'value': m.group(1).strip(), 'confidence': 'medium'}
        return {'value': 'Not found', 'confidence': 'not_found'}

    def _find_tax(self, text):
        pats = [
            r'(?:Tax\s*Amount|Total\s*Tax|CGST\s*\+?\s*SGST|IGST|VAT)[\s(%]*[^:\n]{0,20}[:\-]?\s*(?:Rs\.?|INR|\$|£|€|₹)?\s?([\d,]+\.?\d*)',
            r'(?:Tax)\s*\([^)]*\)\s*[:\-]?\s*(?:Rs\.?|INR|\$|£|€|₹)?\s?([\d,]+\.?\d*)',
            r'(?:GST|Tax)\s*[:\-]?\s*(?:Rs\.?|INR|\$|£|€|₹)?\s?([\d,]+\.?\d*)',
        ]
        for p in pats:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                val = m.group(1).strip()
                if re.search(r'\d', val):
                    return {'value': val, 'confidence': 'medium'}
        return {'value': 'Not found', 'confidence': 'not_found'}

    def _find_total(self, text):
        pats = [
            r'(?:Grand\s*Total|Total\s*Amount|Amount\s*Due|Balance\s*Due|Net\s*Amount|Total\s*Payable)\s*[:\-]?\s*(?:Rs\.?|INR|\$|£|€|₹)?\s?([\d,]+\.?\d*)',
            r'(?<![Ss]ub)(?:Total)\s*[:\-]?\s*(?:Rs\.?|INR|\$|£|€|₹)?\s?([\d,]+\.?\d*)',
        ]
        for p in pats:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                val = m.group(1).strip()
                if re.search(r'\d', val):
                    return {'value': val, 'confidence': 'high'}
        return {'value': 'Not found', 'confidence': 'not_found'}

    def _find_currency(self, text):
        cur_map = {
            '$': 'USD', '₹': 'INR', '£': 'GBP', '€': 'EUR',
        }
        for symbol, code in cur_map.items():
            if symbol in text:
                return {'value': code, 'confidence': 'high'}
        code_pat = r'\b(USD|INR|GBP|EUR|Rs\.?)\b'
        m = re.search(code_pat, text, re.IGNORECASE)
        if m:
            val = m.group(1).upper().rstrip('.')
            if val == 'RS':
                val = 'INR'
            return {'value': val, 'confidence': 'high'}
        return {'value': 'Not found', 'confidence': 'not_found'}

    # ------------------------------------------------------------------
    # Validation & warnings
    # ------------------------------------------------------------------

    def _validate_totals(self, fields):
        """Check if subtotal + tax ≈ total."""
        subtotal = self._parse_amount(fields.get('subtotal', {}).get('value'))
        tax = self._parse_amount(fields.get('tax_amount', {}).get('value'))
        total = self._parse_amount(fields.get('total_amount', {}).get('value'))

        if subtotal is not None and tax is not None and total is not None:
            expected = subtotal + tax
            if total > 0 and abs(expected - total) / total < 0.02:
                return {'total_check': {'status': 'valid',
                                        'message': f'Subtotal ({subtotal}) + Tax ({tax}) = {expected:.2f} ≈ Total ({total})'}}
            else:
                return {'total_check': {'status': 'invalid',
                                        'message': f'Subtotal ({subtotal}) + Tax ({tax}) = {expected:.2f} ≠ Total ({total})'}}
        return {'total_check': {'status': 'not_applicable',
                                'message': 'Insufficient data to validate totals.'}}

    @staticmethod
    def _parse_amount(value):
        """Parse a monetary string to float, or None."""
        if not value or value == 'Not found':
            return None
        cleaned = re.sub(r'[^\d.]', '', value)
        try:
            return float(cleaned)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _generate_warnings(fields):
        warnings = []
        critical = ['invoice_number', 'invoice_date', 'total_amount']
        for field in critical:
            info = fields.get(field, {})
            if info.get('value') == 'Not found':
                warnings.append(f"Missing: {field.replace('_', ' ').title()}")
        return warnings

    # ------------------------------------------------------------------
    # Empty result helper
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_result():
        return {
            'general': {
                'persons': [], 'organizations': [], 'dates': [],
                'locations': [], 'monetary_values': [], 'emails': [],
                'phone_numbers': [],
            },
            'document_specific': {},
            'validation': {'total_check': {'status': 'not_applicable', 'message': ''}},
            'warnings': [],
        }
