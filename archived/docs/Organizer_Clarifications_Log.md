# Organizer clarification log and implementation consequences

> **Revision notice — 23 October 2026:** The revised `InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf` and supplied Discord removal of the size cap supersede incompatible earlier answers. The newly supplied Track 2 Q&A itself contains intermediate rules that the revised PS replaces. See the source-precedence and change tables in the [new Track 1 guide](Track_1_Deep_Understanding_Guide.md) and [new Track 2 guide](Track_2_Deep_Understanding_Guide.md). Entries below are a historical log and must not override an explicit revised rule.

**Rime, Inter IIT Tech Meet 15.0 | Shared source of resolved questions and remaining ambiguities**

Version 1.0 · Integrated 21 October 2026 · Source: [Rime Lab Doubt Session: Track 1 Q&A](../Rime%20Lab%20Doubt%20Session_%20Track%201%20Q%26A.pdf), abbreviated **QA**, 3 PDF pages. The session date is not stated in the supplied document. All three pages were read and visually checked.

## 1. Authority and scope

Read the [problem statement](../Rime.pdf), **PS**, together with these organizer clarifications. Clear answers govern the specific issues they address. The [supporting breakdown](../Rime_Inter_IIT_15_Complete_Breakdown_and_Strategy.pdf) remains advisory. An ambiguous short answer is recorded as ambiguous rather than silently expanding it into permission to ignore an explicit PS rule.

The general/cross-track answers apply to both tracks. Recording/consent clarifications inform both tracks where the same recording rules apply. Track 1 part-specific permissions do not change Track 2's label, API, round, or control restrictions. The concluding encouragement to exercise discretion does not delete the written metrics, required deliverables, deadlines or freeze rules.

Affected specifications: [Track 1](Track_1_Execution_Spec.md), [Track 2](Track_2_Execution_Spec.md), [comparison](Track_Comparison_Spec.md), [prerequisites and stack](Prerequisites_Tech_Stack_Skills_and_Research_Spec.md), and [research opportunities and manual gaps](Research_Opportunities_and_Manual_Gaps_Spec.md).

## 2. Complete answer register

**Resolved** means the stated issue has an actionable answer. **Qualified** means the permission is clear but needs a documented implementation choice. **Open** means the Q&A itself leaves the policy unsettled or explicitly asks for another check.

| ID | Page / topic | Organizer clarification | Status and implementation consequence |
|---|---|---|---|
| QA-01 | 1 / cross-track normalization | No objective measure is supplied to normalize scope or effort | Resolved: do not invent a cross-track effort multiplier or expect automatic compensation for breadth; retain the written rubric |
| QA-02 | 1 / panel and ties | All five judges judge both tracks; the track lead resolves within-track ties; all five convene for final cross-track decisions | Resolved: prepare one defensible evidence story; no numerical tie-break formula has been supplied |
| QA-03 | 1 / methodology versus compute | Teams should provide a Pareto frontier analysis for each model | Resolved: add quality/cost frontier evidence for every model, not only the lead; use measured points and retain controlled comparisons |
| QA-04 | 1 / total versus active parameters and model combinations | The entire answer to the compound question is “It doesn't matter.” | Ambiguous scope: it neither defines counting nor explicitly rescinds the 24B P3 wording. Keep an open-model, <=24B-total-per-generator conservative implementation; report total/active counts and combined models. Seek a specific ruling only if the intended design needs a different interpretation |
| QA-05 | 1 / new architecture | Architecture novelty is not required; correctness matters rather than architectural complexity | Resolved: improving a baseline is valid. Keep the rubric's contribution/depth evidence and ablations; do not build a new backbone solely for appearance |
| QA-06 | 1 / total GPU-hours | Failed runs, baseline runs and control runs all count | Resolved: cumulative ledger includes these categories and all actual GPU work; separate consumed compute from planned reserve |
| QA-07 | 1 / IP ownership | Not settled | Open: do not assert who owns newly developed code/models/datasets or promise a transfer/license; retain authorship/source records and obtain the policy before making ownership commitments |
| QA-08 | 1 / external speakers | Appendix D permits speakers outside the eight-member roster | Resolved: external recording contributors are allowed; consent and speaker qualifications still apply. This does not change team membership or authorize unrestricted external research assistance |
| QA-09 | 1 / accented references | Accented reference recordings are acceptable | Resolved: do not reject a valid reference solely for accent. Retain reference ceilings as measured and discuss language/accent effects; model target-pronunciation requirements remain |
| QA-10 | 2 / nonstandard P1 spellings | Teams may define their own transcription/orthography or cite published practice | Resolved: write and version an orthography guide, with examples and accepted variants; use it consistently. Do not rewrite the prescribed baseline manifest to match it |
| QA-11 | 2 / P1 script | Native-language words use native scripts; English switches use Latin script | Resolved: use the selected language's native script (Devanagari for the offered P1 languages), preserve English in Latin, and check script handling through the pipeline |
| QA-12 | 2 / P1 noise tags | Only spoken words count in the text metric, not noise tags | Resolved: distinguish transcript words from annotation tags. This does not remove P1's separate clean-audio condition or alter the exact baseline cleanup recipe |
| QA-13 | 2 / small pool and unlucky speaker draw | No minimum pool size or fallback; language distance will be considered and can be discussed in reports | Resolved: remove the earlier internal two-team feasibility gate; record draw/language-distance uncertainty and report it. No quantitative distance correction or fallback score is specified |
| QA-14 | 2 / enrollment adaptation | Adaptation is allowed, with a frozen method demonstrating cloning of new speakers, illustrated by LoRA | Qualified: implement a fixed, reproducible enrollment-adaptation procedure; validate on unseen speakers. Freeze starts, algorithm, steps, optimizer, seeds and data access before inputs; no manual per-speaker tuning or answer access |
| QA-15 | 2 / repeated digits in phone IDs | Forms such as double-nine and triple-five are accepted | Resolved: allow these phone-number readings when expansion preserves every digit and order. Do not automatically generalize to other ambiguous identifiers |
| QA-16 | 2 / P2 reference sentence reuse | Speakers 2 and 3 may use the same ten reference sentences as Speaker 1 | Resolved: text reuse across speakers is allowed where applicable to the required language sets. All required separate speaker/language recordings remain necessary; no audio reuse |
| QA-17 | 2 / P4 commercial sources | A commercial API may count as one of the three TTS systems, with report attribution | Resolved: save source/model/settings/date and rendered audio; attribute in the anonymized report. Permission is for P4 contributed-set sources, not a general API exception for submitted models or T2 labels |
| QA-18 | 2 / P4 minimal-pair counts | Individual occurrences, including repeated sentences across systems, can count; the document explicitly says to double-check the loosely worded answer | Provisional: track occurrence count and unique sentence/contrast count separately. Prefer a diverse surplus; confirm before relying on repetition to reach the minimum |
| QA-19 | 3 / bad contributions from other teams | Teams are told to determine their own approach | No formal dispute/repair policy supplied: maintain an objective issue record and use an authorized channel if needed. Do not alter others' items, references, ceilings or frozen outputs unilaterally |
| QA-20 | 3 / discretion and judging | Judging includes delivery, process and broadly applicable learning; some scoring details may evolve | Qualified: justify ordinary implementation choices and track later official rulings; do not wait for approval for every routine choice, or invent a replacement scoring formula |

## 3. Required quality versus compute evidence

QA-03 is an evidence obligation for both tracks, not merely a suggestion to mention parameter counts. For every model, record the model/role, checkpoint, total/active/trainable parameters, precision, data exposure, training GPU-hours, inference GPU-hours or latency, peak VRAM, quality measures, and uncertainty. For fixed baselines, use the prescribed settings and a measured reference point; do not tune the official baseline to manufacture a frontier.

For trainable models, plan a small, meaningful set of operating points, such as data budgets, update budgets, adapter capacities or eligible model sizes. These are proposed choices, not an organizer-specified minimum number of runs. Compare on the same legal development population, measurement stack and hardware or explicitly separate incomparable hardware. A point is dominated when another measured point is no worse in the chosen quality and cost dimensions and strictly better in at least one. Show the measured points, identify nondominated ones and state what remains untested; one point cannot establish the shape of a frontier.

Separate two questions: **which operating point is efficient**, and **whether the proposed method causes a gain**. A frontier does not replace P1's data-only control, the P3 learned-contribution ablation, per-part comparisons or Track 2's matched C0/G0 supervision control. Report multiple quality dimensions when a tradeoff matters; do not hide pronunciation loss inside a scalar quality average.

For Track 2, select operating points only through permitted automatic validation and preregistered policies. The frozen human-labelled dev remains report-only. Its outcomes may be shown in the final analysis but must not choose the model, prompt, data, round or checkpoint.

Maintain two compute views: cumulative project consumption, including failed/baseline/control runs, and the attributable cost of each operating point. Shared runs/caches are counted once in total actual usage with explicit reuse. Planned reserve and CPU-only download/packaging time belong in schedule/resource tables, not consumed GPU-hours. Update the frontier at mid-term, complete the decisive analysis by F-7d, and include it in final reporting within existing page/file limits.

## 4. Enrollment adaptation implementation contract

QA-14 clearly allows adaptation; the exact mechanics of “frozen” are not fully specified. The following is the team's conservative implementation interpretation, not a verbatim organizer procedure:

1. Freeze the initial model, trainable parameter mask/adapter design, objective, optimizer, update count, preprocessing, stopping rule and seed policy before I.
2. Adapt only using the provided <=30-second enrollment and any explicitly permitted derived inputs. Never use hidden reference recordings, answers or human feedback about final outputs.
3. Start each unseen speaker from the declared initial state; avoid accidental learning across evaluation speakers or item order. If reusing a per-speaker adapter, use a frozen cache key/policy based on the enrollment and configuration.
4. Generate the required output with the declared adapted model. Do not generate multiple alternatives and select one.
5. Log the enrollment hash, start/adapter hashes, settings, actual updates and adaptation time; include this cost in inference and total compute reports.
6. Validate on development speakers excluded from ordinary training, including short/accented references. Compare no adaptation versus adaptation with the same backbone and data. Keep the P1 matched-data branches' adaptation recipe identical.

This distinguishes permitted runtime adaptation from post-freeze experimentation. If a proposed design uses cross-speaker online learning, output-selected stopping or other behavior beyond this interpretation, obtain a targeted ruling before relying on it.

## 5. Resolved questions and remaining actions

Do not repeatedly ask whether outside speakers, accented references, baseline improvements, team orthography, phone repeated-digit readings, P2 text reuse, or commercial P4 contribution sources are allowed: those questions are answered.

Keep open: QA-07 IP policy; QA-18 occurrence-count confirmation if relying on repeated sentences; QA-04 only where a design depends on a broader parameter/combination interpretation; and the formal process for disputed contributions if needed. The source does not resolve actual calendar dates, development-listening scope, P1 segmentation, exact fixed-metric settings, Track 2-specific supervision ambiguities or deterministic restart semantics. Retain those existing queues.

The response to poor contributed sets is a process design task, not a new license to filter official evaluation. Before freeze, define issue categories, evidence fields and an escalation owner. After inputs release, keep any issue handling within frozen-input/output rules. No messages or requests were sent while updating these documents.

## 6. Source identity and change record

```text
Rime Lab Doubt Session_ Track 1 Q&A.pdf
SHA-256: d6226830aff397632c061dababe8eb9855276fe3e306dc9901dba455793e8ba3
Pages: 3
Integrated: 2026-10-21
```

All five specifications were revised to version 1.1. Key corrections were removal of the two-team P1 gate; explicit runtime speaker-adaptation support; P1 orthography/script/tag guidance; recording and contribution permissions; per-model Pareto evidence; full compute accounting; cross-track judging details; and a clear record of unresolved IP/ambiguous rulings. Original PDFs were preserved unchanged.
