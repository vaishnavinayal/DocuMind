"""Text-to-Speech engine with pyttsx3 (local) and gTTS (online) backends."""

import os
import re
import logging

logger = logging.getLogger(__name__)


class TTSEngine:
    """Generate speech audio from text."""

    def __init__(self):
        self.engines_available = []
        self._check_engines()

    def _check_engines(self):
        """Probe which TTS backends are importable."""
        try:
            import pyttsx3
            self.engines_available.append('pyttsx3')
        except Exception:
            pass
        try:
            from gtts import gTTS  # noqa: F401
            self.engines_available.append('gtts')
        except Exception:
            pass
        logger.info(f"TTS engines available: {self.engines_available}")

    # ------------------------------------------------------------------

    def generate_speech(self, text, output_path, lang='en'):
        """Generate an audio file from *text*.

        Returns dict: success, audio_path, format, engine, error
        """
        if not text or not text.strip():
            return self._fail('No text provided.')

        clean = self._clean_text(text)

        # Try pyttsx3 first (fully offline)
        if 'pyttsx3' in self.engines_available:
            result = self._generate_pyttsx3(clean, output_path, lang)
            if result['success']:
                return result

        # Fallback: gTTS (needs internet, produces MP3)
        if 'gtts' in self.engines_available:
            result = self._generate_gtts(clean, output_path, lang)
            if result['success']:
                return result

        return self._fail('No working TTS engine available. Install pyttsx3 or gTTS.')

    def get_supported_languages(self):
        """Return list of language codes supported by available engines."""
        langs = ['en']
        if 'gtts' in self.engines_available:
            if 'hi' not in langs:
                langs.append('hi')
        if 'pyttsx3' in self.engines_available:
            try:
                import pyttsx3
                engine = pyttsx3.init()
                voices = engine.getProperty('voices')
                for v in voices:
                    if 'hindi' in v.name.lower():
                        if 'hi' not in langs:
                            langs.append('hi')
                        break
                engine.stop()
            except Exception:
                pass
        return langs

    # ------------------------------------------------------------------
    # Private backends
    # ------------------------------------------------------------------

    def _generate_pyttsx3(self, text, output_path, lang):
        wav_path = os.path.splitext(output_path)[0] + '.wav'
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            engine.setProperty('volume', 0.9)

            if lang == 'hi':
                voices = engine.getProperty('voices')
                hindi = next((v for v in voices
                              if 'hindi' in v.name.lower()), None)
                if hindi:
                    engine.setProperty('voice', hindi.id)

            engine.save_to_file(text, wav_path)
            engine.runAndWait()
            engine.stop()

            if os.path.exists(wav_path) and os.path.getsize(wav_path) > 100:
                return {
                    'success': True,
                    'audio_path': wav_path,
                    'format': 'wav',
                    'engine': 'pyttsx3',
                    'error': None
                }
            return self._fail('pyttsx3 produced empty file.', engine='pyttsx3')
        except Exception as e:
            logger.warning(f"pyttsx3 failed: {e}")
            return self._fail(str(e), engine='pyttsx3')

    def _generate_gtts(self, text, output_path, lang):
        mp3_path = os.path.splitext(output_path)[0] + '.mp3'
        try:
            from gtts import gTTS
            tts = gTTS(text=text[:5000], lang=lang)
            tts.save(mp3_path)
            if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 100:
                return {
                    'success': True,
                    'audio_path': mp3_path,
                    'format': 'mp3',
                    'engine': 'gtts',
                    'error': None
                }
            return self._fail('gTTS produced empty file.', engine='gtts')
        except Exception as e:
            logger.warning(f"gTTS failed: {e}")
            return self._fail(str(e), engine='gtts')

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_text(text):
        """Normalise text for TTS."""
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'[^\w\s.,;:!?\'"()\-]', '', text)
        return text[:5000]

    @staticmethod
    def _fail(msg, engine=''):
        return {
            'success': False,
            'audio_path': '',
            'format': '',
            'engine': engine,
            'error': msg
        }
