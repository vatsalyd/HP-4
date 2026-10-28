"""Offline tests for matching human ratings to predictions and correlation edge cases."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from part4_first_scores import spearman, prepare, score, keyed
from rime_dev import read_csv, sha256_file, write_csv
from test_contracts import wav_bytes


class FirstScores(unittest.TestCase):
    def test_correlation_handles_ties_constants_and_reversed_order(self):
        self.assertAlmostEqual(spearman([1., 2., 2., 4.], [1., 2., 2., 4.]), 1.)
        self.assertAlmostEqual(spearman([1., 2., 3.], [5., 3., 1.]), -1.)
        self.assertEqual(spearman([2., 2., 2.], [1., 2., 3.]), 0.)
        with self.assertRaises(ValueError): spearman([1.], [1.])
        with self.assertRaises(ValueError): keyed([dict(id='x'), dict(id='x')], 'id')

    def test_shuffled_rating_rows_use_ids_and_changed_text_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            part2, root = Path(folder)/'part2', Path(folder)/'part4'
            (part2/'audio').mkdir(parents=True)
            reference = part2/'reference.wav'; reference.write_bytes(wav_bytes(100))
            rows=[]
            for lang in ('hi', 'ta'):
                for index in range(3):
                    audio=part2/'audio'/f'{lang}_{index}.wav'; audio.write_bytes(wav_bytes(100+index))
                    rows.append(dict(sentence_id=f'{lang}_{index}', language=lang, voice_id=f'v{index}',
                        reference_text='intended words', audio_path=audio.relative_to(part2).as_posix(),
                        audio_sha256=sha256_file(audio), enrollment_path='reference.wav',
                        enrollment_sha256=sha256_file(reference)))
            write_csv(part2/'samples_all.csv', rows, list(rows[0]))
            with contextlib.redirect_stdout(io.StringIO()): prepare(part2, root)
            predictions=[]
            for row in read_csv(root/'manifest.csv'):
                value=int(row['clip_id'][-1])+1
                predictions.append(dict(clip_id=row['clip_id'], language=row['language'],
                    audio_sha256=row['audio_sha256'], naturalness=value, pronunciation=value, speaker_similarity=value))
            write_csv(root/'predictions.csv', predictions, list(predictions[0]))
            for lang in ('hi', 'ta'):
                path=root/'review'/f'ratings_{lang}.csv'
                ratings=list(reversed(read_csv(path)))
                for row in ratings:
                    value=str(int(row['clip_id'][-1])+1)
                    row.update(naturalness=value, pronunciation=value, speaker_similarity=value)
                write_csv(path, ratings, list(ratings[0]))
            with contextlib.redirect_stdout(io.StringIO()): result=score(root)
            self.assertAlmostEqual(result['equal_combination_mean'], 1.)
            path=root/'review'/'ratings_hi.csv'
            ratings=read_csv(path); ratings[0]['text']='edited words'
            write_csv(path, ratings, list(ratings[0]))
            with self.assertRaises(ValueError): score(root)


if __name__ == '__main__':
    unittest.main()
