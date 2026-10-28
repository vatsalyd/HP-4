"""Offline metadata/protocol tests; these do not prove GPU/model execution."""
import contextlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_part2_dev import choose_rows, member_bytes
from part2_common import freeze_json, LANGUAGES, PINS
from part2_convert import conversion_jobs
from part2_listening import prepare, score
from rime_dev import read_csv, sha256_file, write_csv
from test_contracts import wav_bytes


class Part2Baseline(unittest.TestCase):
    def test_duration_selection_and_independent_short_text(self):
        rows = [['1','one.wav','enrollment text','', '', '160000','MALE'],
                ['2','two.wav','these are five different text words','','','80000','MALE']]
        enrollment, text = choose_rows(rows)
        self.assertEqual(enrollment[1],'one.wav')
        self.assertEqual(text[1],'two.wav')
        with self.assertRaises(ValueError): choose_rows(rows[:1])

    def test_tar_member_is_read_without_extracting_arbitrary_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            archive=Path(folder)/'source.tar.gz'
            with tarfile.open(archive,'w:gz') as tar:
                data=wav_bytes(20)
                member=tarfile.TarInfo('dev/reference.wav');member.size=len(data)
                tar.addfile(member,io.BytesIO(data))
            self.assertEqual(member_bytes(archive,'reference.wav'),data)
            with self.assertRaises(ValueError): member_bytes(archive,'../reference.wav')

    def test_protocol_freeze_accepts_json_tuple_roundtrip_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'protocol.json'
            freeze_json(path,dict(pins=PINS,steps=25))
            freeze_json(path,dict(pins=PINS,steps=25))
            with self.assertRaises(ValueError): freeze_json(path,dict(pins=PINS,steps=5))

    def test_nine_jobs_and_language_listening_preserve_all_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            voices=[]
            for language in LANGUAGES:
                enrollment=root/'enrollments'/f'{language}.wav';enrollment.parent.mkdir(exist_ok=True)
                enrollment.write_bytes(wav_bytes(160000))
                voices.append(dict(voice_id=f'voice_{language}',enrollment_language=language,
                    audio_path=enrollment.relative_to(root).as_posix(),audio_sha256=sha256_file(enrollment),duration_seconds='10'))
                run=root/'tts'/language
                audio=run/'samples'/'public_parler'/'dev.wav';audio.parent.mkdir(parents=True)
                audio.write_bytes(wav_bytes(40))
                row=dict(reference_text='five example words for a check',audio_path=audio.relative_to(run).as_posix(),audio_sha256=sha256_file(audio))
                write_csv(audio.parent/'samples.csv',[row],list(row))
            write_csv(root/'enrollments.csv',voices,list(voices[0]))
            jobs=conversion_jobs(root)
            self.assertEqual(len(jobs),9)
            self.assertEqual(len({j['sentence_id'] for j in jobs}),9)
            self.assertEqual(sum(j['language']!=j['voice']['enrollment_language'] for j in jobs),6)
            rows=[]
            for job in jobs:
                audio=root/'converted'/(job['sentence_id']+'.wav');audio.parent.mkdir(exist_ok=True)
                audio.write_bytes(wav_bytes(50))
                rows.append(dict(sentence_id=job['sentence_id'],language=job['language'],
                    reference_text='words',audio_path=audio.relative_to(root).as_posix(),
                    audio_sha256=sha256_file(audio),length_cap_detected='False'))
            write_csv(root/'samples_all.csv',rows,list(rows[0]))
            with contextlib.redirect_stdout(io.StringIO()): prepare(root)
            for language in LANGUAGES:
                path=root/'listening'/f'reviewer_{language}.csv'
                sheet=read_csv(path)
                for row in sheet: row.update(natural='1',pronunciation_native='0')
                write_csv(path,sheet,list(sheet[0]))
            with contextlib.redirect_stdout(io.StringIO()): result=score(root)
            for language in LANGUAGES:
                self.assertEqual(result['by_target_language'][language]['items'],3)
                self.assertEqual(result['by_target_language'][language]['natural_rate'],1.)
                self.assertEqual(result['by_target_language'][language]['native_pronunciation_rate'],0.)


if __name__ == '__main__':
    unittest.main()
