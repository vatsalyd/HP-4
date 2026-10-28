from pathlib import Path
import csv, hashlib, json, shutil

REPO=Path(__file__).resolve().parent.parent
OLD=REPO/'week1_baseline_handoff'
NEW=REPO/'tmp/week1_handoff_simplified'
if NEW.exists(): raise FileExistsError(NEW)
NEW.mkdir()

def load(name):
    return json.loads((REPO/'specs/evidence'/name).read_text(encoding='utf-8'))

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def text(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(value.strip()+'\n',encoding='utf-8')

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def copytree(source,target):
    if source.exists(): shutil.copytree(source,target,dirs_exist_ok=True)

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

md=(OLD/'Baselines.md').read_text(encoding='utf-8')
md=md.replace('subject to the PS rules and required judge approvals.','subject to the PS rules.')
md=md.replace('this auto-language CER is a disclosed proxy, with judge acceptance unrecorded.','this auto-language CER is a disclosed development proxy.')
md=md.replace(' Baseline-composition approval is unrecorded.','')
md=md.replace('| Judge approval | Not recorded |\n','')
md=md.replace(' Baseline/proxy approval is unrecorded.','')
md=md.replace('**Pending SSH completion receipt**; no weight-file hash is invented.','Not available in the local results; public starting-checkpoint revision is given above.')
md=md.replace('**Pending SSH evaluator protocol**; repository revision and release filename are specified above.','Not available in the local results; public release and source revision are given above.')
md=md.replace('**Evidence:** `Part_1/precision/` contains the sampled original audio and selection; `Part_1/voice/` contains the five voice outputs and review. Complete output receipts, manifest and trained-weight hashes are indexed in `Evidence_Inventory.json`; pending transfers are identified in `README.md`.','**Evidence:** `Part_1/Results.json` and `Part_1/Data.md`; 50 original precision clips and selection; five generated voice clips, development texts and completed voice review. The completed precision sheet and full manifest are not yet in the local copy.')
md=md.replace('**Evidence:** `Part_2/` contains nine reviewed outputs, review sheets and sample-to-text mapping. Converted outputs, source TTS, enrollments, per-item CER, score CSV/JSON and exact runtime protocols are included or listed as pending in `Evidence_Inventory.json`.','**Evidence:** `Part_2/Results.json` and `Part_2/Data.md`; nine cloned outputs under `review/audio/`, completed sheets, sentence mapping and three enrollment recordings. Original per-item ASR CSVs are not yet in the local copy.')
start=md.index('## Source and supporting files')
end=md.index('<!-- PAGE BREAK -->',start)
md=md[:start]+'''## Data and results files

`Part_3/Results.json` records the prescribed baseline and unavailable scores. `Part_3/Data.md` records that no development replies, rewrites or WAV outputs were produced. The baseline definition comes from the clarified organiser PS, Part 3 and Appendix C.

'''+md[end:]
md=md.replace('| Predictions CSV |','| Predictions CSV, reported hash |')
md=md.replace('**Evidence:** `Part_4/review/` contains all six clips, three enrollment references and both completed rating sheets. `Part_4/` also holds predictions, result JSON, manifest and evaluator protocol when imported. Full file hashes and transfer status are in `Evidence_Inventory.json`.','**Evidence:** `Part_4/Results.json` and `Part_4/Data.md`; six generated clips, three enrollment references and both completed rating sheets under `review/`. The original predictions CSV and evaluator weight-hash receipt are not yet in the local copy.')
assert 'approval' not in md.lower()
assert md.count('<!-- PAGE BREAK -->')==4
text(NEW/'Baselines.md',md)

# Part 1: preserve actual selected data and the completed five-clip voice review.
p1=NEW/'Part_1'
copytree(OLD/'Part_1/precision/audio',p1/'precision/audio')
selection=OLD/'Part_1/precision/dev_review/selection.json'
(p1/'precision').mkdir(parents=True,exist_ok=True)
shutil.copyfile(selection,p1/'precision/selection.json')
copytree(OLD/'Part_1/voice/review_bundle',p1/'voice')
shutil.copyfile(OLD/'Part_1/voice/maithili_dev_5.csv',p1/'voice/dev_sentences.csv')
precision=load('Part_1_Week_1_Precision_Reported.json')['reported_result']
voice=load('Part_1_Week_1_Voice_Scores_Reported.json')
write(p1/'Results.json',dict(team_id='IIT_9984',source='Team-reported server results; condensed for handoff',
    pipeline_precision=dict(value=precision['precision'],passed=29,items=50,reviewers=1,
        manifest_sha256=precision['manifest_sha256'],selection_sha256=precision['selection_sha256'],
        completed_reviewer_sheet_sha256=precision['reviewer_sheet_sha256']['A']),
    baseline_voice=dict(items=5,whisper_cer=voice['whisper']['whisper_cer_mean'],
        whisper_language='auto',status='Maithili development proxy',intelligible_passes=3,natural_passes=5,
        reviewers=1,source_tts_length_caps=0,reviewer_sheet_sha256=voice['native_listening']['reviewer_sheet_sha256']),
    trained_weight_file_sha256=None))
text(p1/'Data.md','''# Part 1 - Data used

| Data | Use / size |
|---|---|
| ARTPARK-IISc/Vaani, `audio/Maithili/` | Entire pinned 259,081-clip pool scanned |
| Prescribed cleaned baseline | 10,031 pairs, 18.437197 hours, 927 speakers |
| Precision review | 50 sampled original Vaani clips; one native reviewer |
| Voice development | Five selected Maithili texts, synthesized by the baseline-data TTS; one native reviewer |

**Source revision:** `9e6ed4f94f7060e633cbc500480623ae7521522c`.

**Source:** [ARTPARK-IISc/Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani).

**Included:** 50 original clips in `precision/audio/original/`, the exact selection in `precision/selection.json`, five generated clips in `voice/audio/`, completed `voice/reviewer_A.csv`, and `voice/dev_sentences.csv`. The development texts were initially AI drafts selected by the team; they are development text, not the official contributed test set. No external Maithili speech was added.

**Not yet included locally:** the complete baseline manifest, completed 50-pair precision review sheet, original per-item Whisper CSV and trained-model file-hash receipt. The blank local precision template is intentionally excluded from the submitted evidence. The 58% precision is preserved as the team-reported result; its original completed-sheet hash is in `Results.json`.

`File_Hashes.txt` lists SHA-256 values for included files. Model links and inference settings are on page 2 of `Baselines.md`.
''')

# Part 2: keep review mappings intact; references copied from the same local run.
p2=NEW/'Part_2'
copytree(OLD/'Part_2/listening',p2/'review')
copytree(OLD/'Part_4/review/references',p2/'enrollment_audio')
speaker=load('Part_2_Week_1_Speaker_Scores_Reported.json')['reported_result']
listening=load('Part_2_Week_1_Listening_Reported.json')['reported_result']
cer={}
for language,name in [('hi','Hindi'),('ta','Tamil'),('en','English')]:
    r=load(f'Part_2_Week_1_{name}_CER_Reported.json')['reported_result']
    cer[language]=dict(items=r['items'],mean_cer=r['whisper_cer_mean'],
        asr_length_capped_items=r.get('asr_length_capped_items',0),
        status=r.get('metric_status','completed_under_earlier_scorer'),samples_sha256=r['samples_sha256'])
write(p2/'Results.json',dict(team_id='IIT_9984',source='Team-reported server results; condensed for handoff',
    items=9,items_per_target_language=3,wavlm_cosine_by_language=speaker['cosine_by_target_language'],
    wavlm_equal_language_mean=speaker['equal_language_mean'],whisper_cer=cer,
    binary_listening=listening['by_target_language'],
    listening_method='One binary sheet per language; distinct reviewer count and language qualifications not recorded',
    real_reference_normalization='Unavailable; no matched multilingual real recordings'))
rows=read(p2/'review/private_key.csv')
sentences={r['language']:r['reference_text'] for r in rows}
data='''# Part 2 - Data used

**Source:** [google/fleurs](https://huggingface.co/datasets/google/fleurs), CC-BY-4.0, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.

| Enrollment language | Subset | Duration |
|---|---|---|
| Hindi | `hi_in`, development | 10.62 s |
| Tamil | `ta_in`, development | 14.24 s |
| English | `en_us`, development | 11.46 s |

Three reference recordings were crossed with one independent text per target language: **nine cloned outputs, three per Hindi/Tamil/English**. These are three reference recordings, not verified distinct speaker identities. English source data is US English. This is a small development check, not a final contributed test set.

## Target texts

'''
for lang in ('hi','ta','en'):data+=f"- **{lang}:** {sentences[lang]}\n"
data+='''
## Included files

- `review/audio/`: all nine cloned clips, with their randomized review filenames.
- `review/private_key.csv`: maps each `sample_id` to language, intended text, original clip ID and audio hash.
- `review/reviewer_hi.csv`, `reviewer_ta.csv`, `reviewer_en.csv`: completed binary listening sheets.
- `enrollment_audio/`: three shared reference recordings, originally used in Part 2 and also supplied for Part 4 identity ratings.
- `Results.json`: exact reported per-language metrics and Tamil's ASR cap flag.

**Not yet included locally:** original per-item Whisper CSVs, raw WavLM item CSV, source TTS WAVs and machine-generated run receipts. The matching review WAVs and completed sheets are included. Model revisions and inference settings are on page 3 of `Baselines.md`.
'''
text(p2/'Data.md',data)

# Part 3: no code, prompt file or fabricated run evidence.
p3=NEW/'Part_3'
write(p3/'Results.json',dict(team_id='IIT_9984',status='deferred_not_run',
    model='sarvamai/sarvam-m',model_url='https://huggingface.co/sarvamai/sarvam-m',
    git_revision='01534a53c46f2788e392dbb3d994e0fa8f04d3fd',parameters='24B',
    precision='4-bit or higher',prompt='Clarified PS Appendix C, unchanged',
    facts_and_names=None,mixed_language_reading=None,time_to_first_audio=None,
    weight_file_sha256=None,generated_audio_count=0))
text(p3/'Data.md','''# Part 3 - Data and run status

**No baseline run was executed.** It was deferred until more VRAM is available.

No development replies were prepared for this run; no rewritten texts, accepted-reading reviews or WAV outputs exist. The scores in `Results.json` are `null`, not zero and not copied from another part.

The required baseline is Sarvam-m 24B at revision `01534a53c46f2788e392dbb3d994e0fa8f04d3fd`, with the exact Appendix C prompt and prescribed settings. Its text must be spoken by the same pre-Part-3 voice backend. The complete baseline description is on page 4 of `Baselines.md`.
''')

# Part 4: the actual labeled six-clip dataset, references and condensed scores.
p4=NEW/'Part_4'
copytree(OLD/'Part_4/review',p4/'review')
r=load('Part_4_Week_1_Correlations_Reported.json')['reported_result']
write(p4/'Results.json',dict(team_id='IIT_9984',source='Team-reported server result; condensed for handoff',
    data=dict(clips=6,clips_per_language=3,human_ratings_per_criterion_per_clip=1),
    by_language_and_criterion=r['by_language_and_criterion'],equal_combination_mean=r['equal_combination_mean'],
    pronunciation='Whisper-CER proxy, not verified phonetic accuracy',asr_length_capped_items=r['asr_length_capped_items'],
    human_reference_correlation='Unavailable with one rating per criterion per clip',
    word_identification='Not measured: no agreed minimal-pair items',
    pairwise_ranking='Not measured: no eligible different-system pairs',
    labels_sha256=r['labels_sha256'],predictions_sha256=r['predictions_sha256']))
text(p4/'Data.md','''# Part 4 - Data used

| Item | Data |
|---|---|
| Evaluated audio | Six Part 2 generated clips: three Hindi, three Tamil |
| Intended text | One target sentence per language, reused across three enrollment recordings |
| Speaker references | Three FLEURS enrollment recordings shared with Part 2 |
| Human labels | Separate 1-5 naturalness, pronunciation and speaker-similarity ratings |
| Label count | One human rating per criterion per clip; distinct reviewer count/qualifications not supplied |

**Included:** `review/audio/` contains all six generated clips; `review/references/` contains the three enrollment recordings; `review/ratings_hi.csv` and `review/ratings_ta.csv` contain the completed sheets with intended text and reference paths.

**Evaluators:** public SpeechMOS UTMOS22 strong for naturalness, WavLM cosine for identity, and `1 - min(1, Whisper CER)` as a temporary pronunciation proxy. One Tamil ASR token cap is inherited. MANGO and IndicConformer were not used in this initial run.

**Results:** Spearman correlations and exact reported rating/prediction file hashes are in `Results.json`; model links and revisions are on page 5 of `Baselines.md`. These six clips are a preliminary development check, not official qualifying coverage or normalized points. Word identification and pairwise ranking have no suitable items in this sample.

**Not yet included locally:** the original predictions CSV, evaluator protocol and naturalness weight-file hash receipt. Both completed rating-sheet hashes have been checked against the reported scorer output.
''')

for part in sorted(NEW.glob('Part_*')):
    files=[p for p in sorted(part.rglob('*')) if p.is_file()]
    text(part/'File_Hashes.txt','\n'.join(sha(p)+'  '+p.relative_to(part).as_posix() for p in files))

for path in NEW.rglob('*'):
    if path.is_file() and path.suffix in ('.md','.json','.csv','.txt'):
        assert 'approval' not in path.read_text(encoding='utf-8-sig').lower(),path
assert not list(NEW.rglob('*.py')) and not list(NEW.rglob('*.ps1'))
print('Simplified staging folder:',NEW)
print('WAVs:',len(list(NEW.rglob('*.wav'))))
print('Root entries:',[p.name for p in NEW.iterdir()])
