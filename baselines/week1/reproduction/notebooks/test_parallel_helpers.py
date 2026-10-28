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
from score_whisper_dev import language_status, normalize_text, parser, score_text, termination_status
from score_voice_listening import score as score_listening
from rime_dev import build_manifest, create_pair_review, read_csv, write_csv, sha256_file, create_tts_review
from test_contracts import wav_bytes, wav_info


class ParallelHelpers(unittest.TestCase):
    def test_capped_baseline_audio_remains_in_listening_denominator(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            audio=root/'samples'/'baseline_tts'/'dev.wav'
            audio.parent.mkdir(parents=True)
            audio.write_bytes(wav_bytes(20))
            sample=dict(system='baseline_tts',sentence_id='dev_1',reference_text='word',
                        audio_path=audio.relative_to(root).as_posix(), audio_sha256=sha256_file(audio),
                        length_cap_detected='True',diagnostic_only='False')
            write_csv(audio.parent/'samples.csv',[sample],list(sample))
            review=create_tts_review(root,systems=('baseline_tts',))
            rows=read_csv(review/'reviewer_A.csv')
            for row in rows: row.update(intelligible='0',natural='0')
            write_csv(review/'reviewer_A.csv',rows,list(rows[0]))
            result=score_listening(review)
            self.assertEqual(result['sentences'],1)
            self.assertEqual(result['length_capped_items'],1)
            self.assertEqual(result['intelligible_rate'],0.)

    def test_single_voice_reviewer_needs_no_second_sheet_and_preserves_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'audio').mkdir()
            originals, votes = [], []
            for i in range(2):
                audio = root/'audio'/f'{i}.wav'
                audio.write_bytes(wav_bytes(16+i))
                row = dict(sample_id=f'sample_{i}', audio_path=f'audio/{i}.wav')
                originals.append(dict(**row, audio_sha256=sha256_file(audio)))
                votes.append(dict(**row, intelligible=str(i), natural='1'))
            write_csv(root/'private_key.csv', originals, list(originals[0]))
            write_csv(root/'reviewer_A.csv', votes, list(votes[0]))
            result = score_listening(root)
            self.assertEqual(result['native_reviewers'],1)
            self.assertEqual(result['intelligible_rate'],.5)
            self.assertEqual(result['natural_rate'],1.)
            votes[0]['intelligible']=''
            write_csv(root/'reviewer_A.csv', votes, list(votes[0]))
            with self.assertRaises(ValueError): score_listening(root)
            votes[0]['intelligible']='1'
            write_csv(root/'reviewer_A.csv', votes, list(votes[0]))
            (root/'audio'/'0.wav').write_bytes(wav_bytes(50))
            with self.assertRaises(ValueError): score_listening(root)

    def test_normalization_preserves_native_marks_and_removes_punctuation(self):
        self.assertEqual(normalize_text('  अहाँक नाम की अछि।  MEETING! '), 'अहाँक नाम की अछि meeting')
        self.assertEqual(normalize_text('Cafe\u0301!'), 'café')

    def test_cer_does_not_clamp_or_invent_empty_references(self):
        self.assertEqual(score_text('ABC!', 'abc')['cer'], 0.)
        self.assertEqual(score_text('abc', '')['cer'], 1.)
        self.assertGreater(score_text('a', 'abcdef')['cer'], 1.)
        with self.assertRaises(ValueError):
            score_text('!!!', 'words')

    def test_asr_length_cap_uses_generated_steps_and_checks_eos(self):
        # Prompt tokens do not consume the max_new_tokens budget.
        self.assertFalse(termination_status([1]*444, 439, 2, 440)['asr_length_capped'])
        self.assertTrue(termination_status([1]*444, 440, 2, 440)['asr_length_capped'])
        self.assertFalse(termination_status([1]*443+[2], 440, 2, 440)['asr_length_capped'])
        self.assertFalse(termination_status([1, 3], 1, [2, 3], 440)['asr_length_capped'])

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
