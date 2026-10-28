# Week 1 baseline handoff

**Team ID: IIT_9984**

| Track | Lead part | Part 1 language |
|---|---|---|
| Track 1 | Part 3 | Maithili |

## Proposed plan

### Part 1 - Improve the data, then teach the voice

We will start with the permitted Vaani Maithili pool. IndicConformer will propose transcriptions for clips with missing or unreliable text. We will check its decisions on development data, remove unusable recordings and keep an automatic, reproducible selection procedure. Native Maithili words will remain in Devanagari and English words in Latin script. No external or synthetic Maithili speech will be added to training.

We will then adapt Indic Parler-TTS Pretrained to the selected data. To measure whether the data improvement helps, we will compare it with the same TTS recipe trained on the prescribed baseline manifest. Development checks will cover transcript precision, intelligibility, naturalness, retained hours and speaker coverage. The initial baseline already provides a starting point for these comparisons.

### Part 2 - Keep the language and change the voice

For the developed system, we will use the Part 1-adapted TTS with Seed-VC voice conversion. The TTS produces the requested words; Seed-VC converts the result into the enrolled person's voice using a short reference recording. The system must support Hindi, Tamil, Indian English and Maithili. Our initial public comparison uses the original, unmodified Indic Parler-TTS Pretrained checkpoint with public Seed-VC. We will track language-wise intelligibility, speaker similarity, naturalness and pronunciation.

### Part 3 - Lead research on mixed-language reading

Our lead work will address Hindi-English and Tamil-English replies, including language switches, names, numbers, dates and IDs. We will select and train a learned reading component and compare it with the PS-fixed Sarvam-m rewrite baseline using the same voice backend. Whisper-large-v3 will later support ASR/read-back diagnostics and error analysis; it is not itself a text-rewriting component. We will investigate lookahead and buffering only after establishing a working comparison, then measure complete-system time to first audio alongside reading quality.

### Part 4 - Check quality automatically

Our planned evaluator stack is UTMOS for naturalness, WavLM for speaker similarity and IndicConformer-based pronunciation analysis. Native ratings will be used to check whether the scores agree with what people hear. The initial run reported here uses public SpeechMOS UTMOS22 strong, WavLM and a disclosed Whisper-CER pronunciation proxy. We will later improve the pronunciation evaluator and test meaningful word contrasts.

### Integration and research flexibility

We will preserve model revisions, data manifests, settings, outputs and review sheets so that each baseline can be reproduced. Parts 1, 2 and 4 have initial development measurements. We could not run Part 3's Sarvam-m baseline with the GPU capacity currently available. Further research may lead to changes in this plan, subject to the PS rules.

<!-- PAGE BREAK -->
<div style="break-before: page; page-break-before: always;"></div>

# Part 1 - Data and baseline voice

**Two controls:** prescribed Vaani cleaning for precision; the planned TTS recipe trained on that manifest for voice.

## Models and data

| Role | Public checkpoint / source | Git revision |
|---|---|---|
| TTS starting weights | [ai4bharat/indic-parler-tts-pretrained](https://huggingface.co/ai4bharat/indic-parler-tts-pretrained) | `faa38664b5cd23884dfa2a80ecd36a8c10f606e1` |
| Voice CER | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) | `06f233fe06e710322aca913c1bc4249a0d71fce1` |
| Maithili speech | [ARTPARK-IISc/Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani), `audio/Maithili/` | `9e6ed4f94f7060e633cbc500480623ae7521522c` |

**Full pool scan:** 146 shards; 259,081 clips. **Retained:** 10,031 unique pairs, 18.437197 hours, 927 speakers. Excluded: 247,953 empty original transcripts; 1,097 restricted-marker transcripts. The 50-pair review does not reduce the training manifest.

**Cleaning:** keep every originally non-empty transcript; reject the three restricted markers case-insensitively; remove other angle/square tags while retaining enclosed spoken words; delete curly-braced text and `--`; collapse whitespace; drop newly empty text; keep original audio once. No ASR corrections were added to this baseline.

**Baseline manifest SHA-256**

`271fdc8a630b9fd8b3a90a30622ab00ff51279d68cdee39ce5224909b6629c36`

## First development scores

| Measurement | Result | Development sample |
|---|---|---|
| Pair precision | **0.58 / 58%** | 29 of 50 pairs pass all three checks; one native reviewer |
| Mean per-item Whisper CER | **0.927993 / 92.80%** | Five generated Maithili clips; auto-language proxy |
| Intelligibility pass | **3/5 / 60%** | One native review sheet |
| Naturalness pass | **5/5 / 100%** | Binary check; not MOS/CMOS |
| Source TTS length caps | **0/5** | All generated clips retained |

**Training:** configured one-pass budget of 1,254 optimizer updates; batch 1, accumulation 8; last decoder layer, final normalization and output heads trainable; RTX 3060 12 GB. The completed run is `baseline_tts_3060_minimal_v4`.

**Inference:** checkpoint sampling settings, one beam, seed 42 with deterministic per-sentence offsets, maximum 2,048 new audio tokens; 44.1 kHz output. Whisper: transcription, greedy/one beam, maximum 440 new tokens; NFC, lowercase, punctuation removal and collapsed whitespace; arithmetic mean of item CER.

**Trained-weight file SHA-256:** Not available in the local results; public starting-checkpoint revision is given above.

**Status:** preliminary development results. Whisper has no Maithili token; this auto-language CER is a disclosed development proxy. Final voice-gain comparison must use a matched final recipe.

**Evidence:** `Part_1/Results.json` and `Part_1/Data.md`; 50 original precision clips, selection and completed `Part_1/precision/reviewer_A.csv`; five generated voice clips, development texts and completed voice review. The full manifest is not yet in the local copy.

<!-- PAGE BREAK -->
<div style="break-before: page; page-break-before: always;"></div>

# Part 2 - Public cloning baseline

**Pipeline:** original public Indic Parler-TTS Pretrained -> public Seed-VC. No team fine-tuning is used for this comparison.

## Exact public pins

| Role | Checkpoint / code | Git revision |
|---|---|---|
| TTS | [ai4bharat/indic-parler-tts-pretrained](https://huggingface.co/ai4bharat/indic-parler-tts-pretrained) | `faa38664b5cd23884dfa2a80ecd36a8c10f606e1` |
| Description tokenizer | [google/flan-t5-large](https://huggingface.co/google/flan-t5-large) | `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a` |
| Seed-VC weights | [Plachta/Seed-VC](https://huggingface.co/Plachta/Seed-VC) | `257283f9f41585055e8f858fba4fd044e5caed6e` |
| Seed-VC code | [Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc) | `51383efd921027683c89e5348211d93ff12ac2a8` |
| Voice style encoder | [funasr/campplus](https://huggingface.co/funasr/campplus) | `e4b6ede7ce16997aff4ae69fbca1f0175e2afede` |
| Content encoder | [openai/whisper-small](https://huggingface.co/openai/whisper-small) | `973afd24965f72e36ca33b3055d56a652f456b4d` |
| Vocoder | [nvidia/bigvgan_v2_22khz_80band_256x](https://huggingface.co/nvidia/bigvgan_v2_22khz_80band_256x) | `633ff708ed5b74903e86ff1298cf4a98e921c513` |
| Speaker metric | [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv) | `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e` |
| CER metric | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) | `06f233fe06e710322aca913c1bc4249a0d71fce1` |

**Data:** [google/fleurs](https://huggingface.co/datasets/google/fleurs), CC-BY-4.0, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`; development subsets `hi_in`, `ta_in`, `en_us`. Three reference recordings (10.62 s, 14.24 s, 11.46 s) crossed with one independent text per target language produce nine outputs. FLEURS does not establish three distinct speaker identities. English data is US English, not Indian-English ground truth.

## First development scores

| Target | Clips | WavLM cosine | Mean Whisper CER | Natural passes | Pronunciation passes |
|---|---|---|---|---|---|
| Hindi | 3 | **0.867754** | **16.43%** | **2/3** | **1/3** |
| Tamil | 3 | **0.873448** | **107.21%, provisional** | **2/3** | **2/3** |
| English | 3 | **0.823403** | **3.74%** | **2/3** | **3/3** |

**Equal-language WavLM mean: 0.854868.** No matched multilingual real-speaker recordings are available for PS normalization. These are raw cosine values and CER, not competition points. Listening uses one binary sheet per language; distinct reviewer count and language qualifications were not supplied.

**Inference:** TTS checkpoint sampling, one beam, seed 42 with sentence offsets; Seed-VC offline v1, 25 diffusion steps, CFG 0.7, length 1.0, FP16, no F0 conditioning. Weight file: `DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth`. WavLM uses 16 kHz normalized embeddings and cosine. Whisper forces `hi`/`ta`/`en`, transcribes greedily with one beam and a 440-token budget; CER normalization matches Part 1.

**Status:** one Tamil ASR output reached its token cap; all three Tamil clips remain in the unclamped CER. No source TTS caps were reported.

**Evidence:** `Part_2/Results.json` and `Part_2/Data.md`; nine cloned outputs under `review/audio/`, completed sheets, sentence mapping and three enrollment recordings. Original per-item ASR CSVs are not yet in the local copy.

<!-- PAGE BREAK -->
<div style="break-before: page; page-break-before: always;"></div>

# Part 3 - PS-fixed reading baseline

**Run status:** Due to insufficient GPU capacity currently available to the team, we could not run the prescribed Sarvam-m 24B baseline. Part 3 scores are therefore unavailable, and no audio outputs have been produced.

## Exact baseline

| Item | Specification |
|---|---|
| Model | [sarvamai/sarvam-m](https://huggingface.co/sarvamai/sarvam-m), 24B parameters, Apache-2.0 |
| PS-fixed Git revision | `01534a53c46f2788e392dbb3d994e0fa8f04d3fd` |
| Tokenizer / chat template | Same pinned revision; model's original template unchanged |
| Precision | 4-bit or higher, as prescribed |
| Input languages | Hindi-English and Tamil-English agent replies |
| Prompt | Exact Appendix C prompt as the only user message; no system message |
| Thinking | Disabled |
| Decoding | Greedy; temperature 0; one beam; no repetition penalty; at most 1,024 new tokens |
| Text passed to voice | Only newly generated text, special tokens removed; no further rewriting |
| Voice backend | Same Part 2 voice checkpoint from before Part 3 training; hash to be recorded when frozen |

**Flow:** raw reply -> Sarvam-m Appendix C rewrite -> unchanged pre-Part-3 voice backend -> cloned speech. Whisper-large-v3 is an optional read-back diagnostic, not this fixed text baseline.

## Scores and evidence status

| Required measurement / artifact | Current status |
|---|---|
| Facts and names heard correctly | **Not measured** |
| Mixed-language reading: right language, same person, natural | **Not measured** |
| Complete-pipeline time to first audio | **Not measured** |
| Development replies / accepted readings | Not prepared for this baseline run |
| Generated rewrites and WAV outputs | None |
| Downloaded weight-file SHA-256 | Not available; model has not been run |
| Frozen pre-Part-3 voice weight SHA-256 | Not yet frozen |

The baseline is named now; that does not fulfil the requested first-score run. All values remain explicitly pending rather than using scores from Part 2 or a smaller substitute model.

## Data and results files

`Part_3/Results.json` records the prescribed baseline and unavailable scores. `Part_3/Data.md` records that no development replies, rewrites or WAV outputs were produced. The baseline definition comes from the clarified organiser PS, Part 3 and Appendix C.

<!-- PAGE BREAK -->
<div style="break-before: page; page-break-before: always;"></div>

# Part 4 - Public evaluator first scores

**Data:** six generated Part 2 clips: three Hindi and three Tamil, with enrollment references. One separate 1-5 human rating per criterion per clip. MANGO and IndicConformer were not used for these first correlations.

## Evaluators actually used

| Criterion | Implementation / checkpoint | Git revision |
|---|---|---|
| Naturalness | [tarepan/SpeechMOS v1.2.0](https://github.com/tarepan/SpeechMOS/tree/ed25eacbfa42b99156c36ebec67a733b5dbb9b79), UTMOS22 strong | `ed25eacbfa42b99156c36ebec67a733b5dbb9b79` |
| Speaker similarity | [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv) | `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e` |
| Pronunciation proxy | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3), `1 - min(1, CER)` | `06f233fe06e710322aca913c1bc4249a0d71fce1` |

**Naturalness weights:** [utmos22_strong_step7459_v1.pt](https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt), public UTMOS-derived transferred weights. This is the SpeechMOS reimplementation, not a verified bit-identical run of the original fairseq UTMOS stack.

**Naturalness weight-file SHA-256:** Not available in the local results; public release and source revision are given above.

## First development correlations

| Criterion | Hindi Spearman | Tamil Spearman |
|---|---|---|
| Naturalness | **0.50** | **1.00** |
| Pronunciation proxy | **0.50** | **-0.50** |
| Speaker similarity | **-0.866025** | **0.866025** |
| Equal mean over all six combinations | **0.25** | **Not a percentage or PS points** |

**Inference and scoring:** UTMOS runs in evaluation mode on each full mono clip and resamples to 16 kHz. Speaker cosine and forced-language CER are reused from the matching Part 2 audio hashes. Spearman uses tied average ranks and the separate human rating for that criterion. Constant vectors would score zero; none occurred here.

**Limits:** three clips per language; one human rating per criterion/clip; distinct reviewer count and language qualifications unrecorded. The pronunciation proxy inherits one Tamil ASR token cap. Word identification, eligible different-system pairwise rankings and inter-listener reference correlation are unavailable. No official qualifying coverage or normalized points are claimed.

## Evidence fingerprints

| File | SHA-256 |
|---|---|
| Hindi ratings | `a73c590445196670c3e7467358c26f67917b97438c48da3b05ce338dd9601bf7` |
| Tamil ratings | `bf6223754f05e77f31acc515dd6973a75054dd81c28d2532c7d40214710fee9d` |
| Predictions CSV, reported hash | `bc5bcacbcc21395728c6495342f93e4a9a71882041ed289a2b02fb299d35f065` |

**Evidence:** `Part_4/Results.json` and `Part_4/Data.md`; six generated clips, three enrollment references and both completed rating sheets under `review/`. The original predictions CSV and evaluator weight-hash receipt are not yet in the local copy.
