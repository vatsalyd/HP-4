"""Offline review-export and CER checks. No model downloads or inference."""
import contextlib
import io
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_precision_review import export_review, review_page
from score_whisper_dev import language_status, normalize_text, parser, score_text
from rime_dev import build_manifest, create_pair_review, read_csv, write_csv
from test_contracts import wav_bytes, wav_info


class ParallelHelpers(unittest.TestCase):
    def test_normalization_preserves_native_marks_and_removes_punctuation(self):
        self.assertEqual(normalize_text('  अहाँक नाम की अछि।  MEETING! '), 'अहाँक नाम की अछि meeting')
        self.assertEqual(normalize_text('Cafe\u0301!'), 'café')

    def test_cer_does_not_clamp_or_invent_empty_references(self):
        self.assertEqual(score_text('ABC!', 'abc')['cer'], 0.)
        self.assertEqual(score_text('abc', '')['cer'], 1.)
        self.assertGreater(score_text('a', 'abcdef')['cer'], 1.)
        with self.assertRaises(ValueError):
            score_text('!!!', 'words')

    def test_maithili_asr_fallback_is_explicitly_a_proxy(self):
        for strategy in ('auto', 'hi'):
            with self.assertRaises(ValueError):
                language_status('mai', strategy, '')
            self.assertEqual(language_status('mai', strategy, 'Disclosed dev proxy; approval not recorded'),
                             'provisional_language_proxy')
        self.assertEqual(language_status('hi', 'hi', ''), 'specified_language')

    def test_asr_defaults_to_cpu_and_rejects_nonexistent_maithili_token(self):
        command = ['--samples','samples.csv','--audio-root','run','--output','out',
                   '--text-language','mai','--whisper-language','auto']
        self.assertEqual(parser().parse_args(command).device, 'cpu')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(command[:-1]+['mai'])

    def test_export_contains_only_selected_original_audio_and_preserves_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            blobs = [wav_bytes(16), wav_bytes(32)]
            source = [dict(audio={'bytes': blob}, transcript=f'word {i}', speakerID='a') for i,blob in enumerate(blobs)]
            with mock.patch.dict(sys.modules, {'soundfile': types.SimpleNamespace(info=wav_info)}):
                manifest, _ = build_manifest(source, root/'baseline', expected_source_rows=2)
            review = create_pair_review(manifest, count=1, reviewers=1, review_dir=manifest.parent/'dev_review')
            archive = export_review(manifest.parent, root/'review.zip')
            selected = read_csv(review/'reviewer_A.csv')[0]
            with zipfile.ZipFile(archive) as zipped:
                audio_names = [name for name in zipped.namelist() if name.startswith('audio/')]
                self.assertEqual(audio_names, [selected['audio_path']])
                self.assertIn(zipped.read(audio_names[0]), blobs)
                self.assertIn('Download completed reviewer CSV', zipped.read('review.html').decode('utf-8'))
                self.assertEqual(zipped.read('dev_review/reviewer_A.csv'), (review/'reviewer_A.csv').read_bytes())
            with self.assertRaises(FileExistsError):
                export_review(manifest.parent, archive)
            rows = read_csv(review/'reviewer_A.csv')
            rows[0]['transcript']='changed reference'
            write_csv(review/'reviewer_A.csv',rows,list(rows[0]))
            with self.assertRaises(ValueError):
                export_review(manifest.parent,root/'bad.zip')
            self.assertFalse((root/'bad.zip').exists())

    def test_review_page_escapes_script_text_and_preserves_reference_fields(self):
        row = dict(pair_id='mai_test',transcript='अहाँ __KEY__ </script>',audio_path='audio/example.wav',
                   audio_clean='',words_match='',language_maithili='',notes='')
        page = review_page([row], 'A', 'fixture')
        self.assertEqual(page.count('</script>'), 1)
        self.assertIn('\\u003c/script>', page)
        self.assertIn('__KEY__', page)
        self.assertIn('reviewer_A.csv', page)


if __name__ == '__main__':
    unittest.main()
