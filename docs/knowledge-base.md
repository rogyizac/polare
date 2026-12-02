# Knowledge base

Supporting literature for Polare, generated from `knowledge/evidence.json` (`python -m polare.agent.knowledge`). Do not edit by hand.

Every entry was retrieved from PubMed or the publisher page and summarized in our own words. Entries marked *prior* also feed a model's starting profile before local data exists.

## Dataset

**jeong2023-embed-dataset**

[Jeong JJ, Vey BL, Bhimireddy A, et al. The EMory BrEast imaging Dataset (EMBED): A Racially Diverse, Granular Dataset of 3.4 Million Screening and Diagnostic Mammographic Images. Radiol Artif Intell 2023.](https://pubmed.ncbi.nlm.nih.gov/36721407/) PMID 36721407, doi:10.1148/ryai.220047

- Study: Dataset description; 3,383,659 2D and DBT screening and diagnostic mammograms from about 116,000 women at four hospitals of one US institution, January 2013 to December 2020
- Finding: EMBED pairs the images with about 40,000 annotated lesions (regions of interest) linked to structured imaging descriptors and to 56 pathologic outcomes grouped into seven severity classes. Self-reported race was 42% African American and 39% White, and 20% of the dataset is openly released through the AWS Open Data Program.
- Why it matters here: This is the image source planned for Polare, and its lesion-level regions with linked descriptors and pathology are what make ground truth per finding type and per subgroup possible.

## AI performance in screening

**eisemann2025-praim-implementation**

[Eisemann N, Bunk S, Mukama T, et al. Nationwide real-world implementation of AI for cancer detection in population-based mammography screening. Nat Med 2025.](https://pubmed.ncbi.nlm.nih.gov/39775040/) PMID 39775040, doi:10.1038/s41591-024-03408-6

- Study: Observational multicentre implementation study (PRAIM); 463,094 women aged 50-69 screened at 12 German sites by 119 radiologists, 260,739 of them with AI support
- Finding: AI-supported double reading found 6.7 cancers per 1000 women versus 5.7 per 1000 without AI (17.6% higher), with a non-inferior recall rate (37.4 versus 38.3 per 1000) and a higher positive predictive value of recall (17.9% versus 14.9%).
- Why it matters here: A nationwide real-world deployment that reports programme-level gains only; it does not say in which exams the AI is more or less reliable, which is the gap Polare fills.

**dembrower2023-screentrustcad**

[Dembrower K, Crippa A, Colón E, et al. Artificial intelligence for breast cancer detection in screening mammography in Sweden: a prospective, population-based, paired-reader, non-inferiority study. Lancet Digit Health 2023.](https://pubmed.ncbi.nlm.nih.gov/37690911/) PMID 37690911, doi:10.1016/S2589-7500(23)00153-X

- Study: Prospective, population-based, paired-reader non-inferiority study (ScreenTrustCAD); 55,581 women aged 40-74 without breast implants, one Stockholm hospital
- Finding: Reading by one radiologist plus AI detected 261 cancers versus 250 for standard double reading (relative proportion 1.04, 95% CI 1.00-1.09), and AI as a single reader detected 246 versus 250; both were non-inferior. Women with breast implants were not included.
- Why it matters here: Prospective evidence for AI as an independent reader, and a reminder that implants sit outside the trial evidence base, so Polare must build that subgroup's reliability from local data.

**lang2023-masai-safety-analysis**

[Lång K, Josefsson V, Larsson AM, et al. Artificial intelligence-supported screen reading versus standard double reading in the Mammography Screening with Artificial Intelligence trial (MASAI): a clinical safety analysis of a randomised, controlled, non-inferiority, single-blinded, screening accuracy study. Lancet Oncol 2023.](https://pubmed.ncbi.nlm.nih.gov/37541274/) PMID 37541274, doi:10.1016/S1470-2045(23)00298-X

- Study: Randomised controlled trial, prespecified clinical safety analysis; 80,033 women at four Swedish screening sites; AI (Transpara 1.7.0) for triage and detection support versus standard double reading
- Finding: AI-supported screening detected 6.1 cancers per 1000 women versus 5.1 per 1000 with standard double reading (ratio 1.2, 95% CI 1.0-1.5), with a false-positive rate of 1.5% in both arms and 44.3% less screen-reading workload. Radiologists saw AI risk scores for all exams but CAD marks only for exams scored 8 to 10.
- Why it matters here: Benchmark randomised evidence for a commercial detection AI used as reader support, and a precedent for limiting displayed marks to higher-risk exams, the alert-burden problem Polare addresses.

**lauritzen2022-ai-screening-protocol**

[Lauritzen AD, Rodríguez-Ruiz A, von Euler-Chelpin MC, et al. An Artificial Intelligence-based Mammography Screening Protocol for Breast Cancer: Outcome and Radiologist Workload. Radiology 2022.](https://pubmed.ncbi.nlm.nih.gov/35438561/) PMID 35438561, doi:10.1148/radiol.210948

- Study: Retrospective simulation; 114,421 screening examinations, Danish Capital Region, 2014-2015
- Finding: A protocol in which AI ruled out low-score exams, recalled the most suspicious ones and left the rest to two radiologists reached 69.7% sensitivity versus 70.8% for radiologists (non-inferior) and 98.6% versus 98.1% specificity, cutting reading workload by 62.6% and avoiding 25.1% of false-positive screenings. The authors report consistent results across BI-RADS density categories, although this was not statistically shown for sensitivity.
- Why it matters here: Shows score-based triage can remove workload and false positives, and is one of the evaluations that stratified results by breast density.

## Performance by patient and exam characteristics

**ambinder2026-prior-surgery-biopsy-clips** · *prior*

[Ambinder EB, Paulbeck C, Zinzuwadia S, et al. Real-world performance of a Food and Drug Administration-approved artificial intelligence tool for mammography in patients with prior breast surgery or indwelling biopsy clips. Radiol Adv 2026.](https://pubmed.ncbi.nlm.nih.gov/43042179/) PMID 43042179, doi:10.1093/radadv/umag042

- Study: Retrospective single-institution review; 24,427 screening mammograms after clinical deployment of Transpara 1.7.4-A (August 2024 to February 2025): 2,647 with prior breast surgery, 2,493 with biopsy clips, 19,287 with neither
- Finding: Exam-level sensitivity was preserved (about 90% to 92% in all three groups), but an elevated AI score was much less likely to mean cancer after surgery or with a clip: PPV 5.5% and 4.9% versus 13.6% in the reference group. The false-positive rate at the elevated threshold more than doubled (5.9% and 6.2% versus 2.7%).
- Why it matters here: Direct, recent evidence for one of Polare's key strata: after breast surgery or biopsy a commercial AI mark deserves less weight, even though the AI still finds the cancers.
- Prior (commercial detection): In women with prior breast surgery, a commercial AI tool's false-positive rate at its elevated-risk threshold was 5.9% versus 2.7% in women with no surgery or biopsy clip.
- Prior (commercial detection): In women with prior breast surgery, an elevated score from a commercial AI tool was cancer in 5.5% of exams versus 13.6% in women with no surgery or biopsy clip.
- Prior (commercial detection): With an indwelling biopsy clip, a commercial AI tool's false-positive rate at its elevated-risk threshold was 6.2% versus 2.7% in women with no surgery or clip.
- Prior (commercial detection): With an indwelling biopsy clip, an elevated score from a commercial AI tool was cancer in 4.9% of exams versus 13.6% in women with no surgery or clip.

**brownmulry2026-commercial-dbt-subgroups** · *prior*

[Brown-Mulry B, Isaac RS, Lee SH, et al. Subgroup performance of a commercial digital breast tomosynthesis model for breast cancer detection. Nat Commun 2026.](https://pubmed.ncbi.nlm.nih.gov/41857004/) PMID 41857004, doi:10.1038/s41467-026-70637-3

- Study: Retrospective cohort; 167,860 screening DBT exams from EMBED (1,368 screen-detected cancers, 166,387 negatives) scored by a commercial DBT detection model (Lunit INSIGHT DBT, named in the full text)
- Finding: Overall AUROC was 0.91 and sensitivity 0.73, with no significant differences by race, ethnicity or age group. Sensitivity was lower for in-situ cancers (0.55), calcifications (0.66) and extremely dense breasts (0.63), and higher for masses (0.85) and architectural distortions (0.83). In the full-text results table, false-positive rates were highest for exams with architectural distortion (0.19) or calcification (0.18) and for women aged 75 or older (0.12 versus 0.07 overall).
- Why it matters here: The closest published template for Polare: a commercial model profiled on EMBED along the same axes (density, age, race, finding type), showing that a good overall AUC hides weak spots.
- Prior (commercial detection): On 167,860 EMBED screening DBT exams, a commercial model's sensitivity was lower for cancers with calcifications (0.66 versus 0.73 overall).
- Prior (commercial detection): On EMBED screening DBT exams, a commercial model's sensitivity was higher for cancers presenting as a mass (0.85 versus 0.73 overall).
- Prior (commercial detection): On EMBED screening DBT exams, a commercial model's sensitivity was higher for cancers with architectural distortion (0.83 versus 0.73 overall).
- Prior (commercial detection): On EMBED screening DBT exams, a commercial model's sensitivity was 0.63 in extremely dense breasts versus 0.74-0.77 in non-dense breasts (0.71 in heterogeneously dense); the authors describe a trend rather than a significant difference.
- Prior (commercial detection): Among non-cancer screening DBT exams in which architectural distortion was reported, a commercial model's false-positive rate was 0.19, the highest of the four finding types (0.07 overall).
- Prior (commercial detection): Among non-cancer screening DBT exams with reported calcifications, a commercial model's false-positive rate was 0.18 (0.07 overall).
- Prior (commercial detection): On EMBED screening DBT exams, a commercial model's false-positive rate was 0.12 in women aged 75 or older versus 0.07 at ages 50-75 and 0.05 under 50.
- Prior (commercial detection): On EMBED screening DBT exams, a commercial model's sensitivity was 0.55 for ductal carcinoma in situ versus 0.83 for invasive cancer.

**chang2026-ai-stream-detected-missed** · *prior*

[Chang YW, Ryu JK, An JK, et al. Breast Cancers Detected and Missed by AI-CAD: Results from the AI-STREAM Trial. Radiol Artif Intell 2026.](https://pubmed.ncbi.nlm.nih.gov/41147858/) PMID 41147858, doi:10.1148/ryai.250281

- Study: Secondary analysis of a prospective multicentre screening cohort (AI-STREAM, 2021-2022); 24,543 women, 148 cancers confirmed after 1 year of follow-up
- Finding: AI-CAD was positive in 6.2% of cases, with 89.9% sensitivity, 94.3% specificity and an overall PPV of recall of 8.7% that rose with the abnormality score but stayed below 3% in score groups 1 and 3 for dense breasts. Of the 148 cancers, 3.4% were detected by AI-CAD but missed by radiologists and 8.1% were recalled by radiologists but missed by AI-CAD; scores were lower for cancers presenting as asymmetry and for the luminal A subtype.
- Why it matters here: Prospective-cohort evidence that the meaning of a positive AI mark depends on its score and on breast density, and that asymmetries are a weak spot.
- Prior (any ai): In the prospective AI-STREAM screening cohort, AI-CAD abnormality scores were lower for cancers presenting as mammographic asymmetry.

**moshina2026-dbt-ai-prior-examinations**

[Moshina N, Larsen M, Holen ÅS, et al. Artificial Intelligence for Digital Breast Tomosynthesis Screening with and without Prior Examinations in BreastScreen Norway. Radiol Artif Intell 2026.](https://pubmed.ncbi.nlm.nih.gov/42126307/) PMID 42126307, doi:10.1148/ryai.250988

- Study: Retrospective; 30,724 screening DBT examinations in BreastScreen Norway (2018-2019); AI scores computed with and without prior examinations for 24,315 women who had priors
- Finding: Giving the AI model access to prior examinations did not change discrimination (AUC 0.93 with and without priors). With priors, 81.0% of cancers scored 10 and the PPV of a score of 10 was 10.2%; without priors the figures were 82.2% and 8.9%, which the authors summarise as limited benefit with slightly better specificity.
- Why it matters here: The one study found that isolates prior availability for a mammography AI; it suggests a small effect on precision, so Polare's prior-availability stratum is worth tracking but should not be assumed to matter.

**koch2025-high-ai-score-true-negative** · *prior*

[Koch HW, Bergan MB, Gjesvik J, et al. Mammographic features in screening mammograms with high AI scores but a true-negative screening result. Acta Radiol 2025.](https://pubmed.ncbi.nlm.nih.gov/40956926/) PMID 40956926, doi:10.1177/02841851251363697

- Study: Retrospective blinded consensus review by three breast radiologists; 382 of 2,124 exams with AI score 10 (Transpara 2.0.0) and a true-negative result followed by two more true-negative rounds, BreastScreen Norway 2010-2022
- Finding: Reviewers classified 91.1% of these AI false positives as plainly negative. The features present were asymmetry (30.6%), calcifications (30.1%), asymmetry with calcifications (29.3%), mass (8.9%) and distortion (0.8%); 79.1% of the calcification cases had benign morphology.
- Why it matters here: Describes what a commercial AI's false positives look like: mostly asymmetries and benign-looking calcifications that a radiologist dismisses, the pattern Polare should surface to cut alert fatigue.
- Prior (commercial detection): Among top-score false positives of a commercial AI in BreastScreen Norway, about 90% showed asymmetry, calcifications or both, while masses (9%) and distortion (1%) were uncommon.

**woo2025-subgroup-roi-classification** · *prior*

[Woo M, Zhang L, Brown-Mulry B, et al. Subgroup evaluation to understand performance gaps in deep learning-based classification of regions of interest on mammography. PLOS Digit Health 2025.](https://pubmed.ncbi.nlm.nih.gov/40198652/) PMID 40198652, doi:10.1371/journal.pdig.0000811

- Study: Retrospective; ResNet152V2 classifier of normal versus potentially abnormal mammographic patches from EMBED (29,144 training, 9,910 validation and 13,390 test patches)
- Finding: Despite an overall AUC of 0.975, false positives rose with breast density (relative risk 1.891 for BI-RADS C and 2.486 for D), and false negatives were associated with architectural distortion (RR 1.037), White race (RR 1.208) and never having been biopsied (RR 1.079). Race and age did not predict false positives in multivariable analysis.
- Why it matters here: An EMBED-based subgroup analysis that controls for confounding, supporting Polare's choice of density and finding type as stratification variables.
- Prior (any ai): A deep learning classifier of mammographic regions trained on EMBED made more false-positive calls in dense breasts (relative risk 1.891 for density C and 2.486 for density D).
- Prior (any ai): A deep learning classifier of mammographic regions trained on EMBED missed abnormal regions slightly more often when they were architectural distortions (relative risk of a false negative 1.037).

**bergan2024-ai-by-mammographic-density** · *prior*

[Bergan MB, Larsen M, Moshina N, et al. AI performance by mammographic density in a retrospective cohort study of 99,489 participants in BreastScreen Norway. Eur Radiol 2024.](https://pubmed.ncbi.nlm.nih.gov/38528136/) PMID 38528136, doi:10.1007/s00330-024-10681-z

- Study: Retrospective cohort; 99,489 examinations from 74,941 women in BreastScreen Norway (2013-2019), AI score 1-10 stratified by Volpara density grade (VDG) 1-4
- Finding: With the top AI score (10, about 10% of exams) as threshold, 89.7% of screen-detected and 44.6% of interval cancers were flagged. The flagged share of screen-detected cancers rose with density, from 84.0% in VDG1 (fatty) to 88.9%, 92.5% and 94.7% in VDG2 to VDG4, with overlapping confidence intervals.
- Why it matters here: A counterweight to the assumption that AI is always weaker in dense breasts; Polare should let local data decide the direction for each model.
- Prior (any ai): In BreastScreen Norway, the share of screen-detected cancers given the highest AI score rose with automated density grade, from 84% in the fattiest to 95% in the densest category (confidence intervals overlap).

**nguyen2024-patient-characteristics-dbt** · *prior*

[Nguyen DL, Ren Y, Jones TM, et al. Patient Characteristics Impact Performance of AI Algorithm in Interpreting Negative Screening Digital Breast Tomosynthesis Studies. Radiology 2024.](https://pubmed.ncbi.nlm.nih.gov/38771177/) PMID 38771177, doi:10.1148/radiol.232286

- Study: Retrospective cohort; 4,855 patients with negative screening DBT exams and 2 years of cancer-free follow-up at one US academic centre, scored by an FDA-approved AI algorithm
- Finding: On truly negative exams, false-positive case scores were more likely in Black than in White patients (OR 1.5) and in women aged 71-80 (OR 1.9 versus 51-60), and less likely in Asian patients (OR 0.7) and women aged 41-50 (OR 0.6). False-positive risk scores were more likely in Black patients, in women aged 61-70 (OR 3.5) and with extremely dense breasts (OR 2.8 versus fatty).
- Why it matters here: Direct evidence that the false-alarm rate of a commercial algorithm depends on race, age and density, which is why Polare reports reliability per subgroup instead of one overall figure.
- Prior (commercial detection): On negative screening DBT exams, an FDA-approved algorithm gave false-positive case scores more often in Black than in White patients (odds ratio 1.5).
- Prior (commercial detection): On negative screening DBT exams, an FDA-approved algorithm gave false-positive case scores less often in Asian than in White patients (odds ratio 0.7).
- Prior (commercial detection): On negative screening DBT exams, an FDA-approved algorithm gave false-positive case scores more often in women aged 71-80 than in women aged 51-60 (odds ratio 1.9).
- Prior (commercial detection): On negative screening DBT exams, an FDA-approved algorithm gave false-positive case scores less often in women aged 41-50 than in women aged 51-60 (odds ratio 0.6).
- Prior (commercial detection): On negative screening DBT exams, an FDA-approved algorithm's 1-year risk score (not its case score) was falsely positive more often in extremely dense than in fatty breasts (odds ratio 2.8).

**yoen2024-factors-ai-cancer-detection** · *prior*

[Yoen H, Jang MJ, Yi A, et al. Artificial Intelligence for Breast Cancer Detection on Mammography: Factors Related to Cancer Detection. Acad Radiol 2024.](https://pubmed.ncbi.nlm.nih.gov/38216413/) PMID 38216413, doi:10.1016/j.acra.2023.12.006

- Study: Retrospective; 1,001 cancers in asymptomatic women who underwent breast cancer surgery (2016-2019), preoperative mammograms scored by commercial AI software (Lunit INSIGHT MMG 1.1.4.0)
- Finding: The AI detected 72% of the cancers (717 of 1,001). Abnormality scores were highest for masses and calcification-only lesions and lower for architectural distortion and asymmetry (coefficients 77.0, 73.1, 49.4 and 47.6 versus mammographically negative cancers). Missed cancers included small asymmetries in extremely dense breasts, subcentimetre or isodense lesions and faint amorphous calcifications.
- Why it matters here: Gives lesion-type priors for a commercial 2D detection AI: asymmetries and distortions earn lower scores than masses and calcifications.
- Prior (commercial detection): A commercial 2D mammography AI gave cancers presenting as asymmetry lower abnormality scores than masses or calcifications, and missed small asymmetries in extremely dense breasts.
- Prior (commercial detection): A commercial 2D mammography AI gave cancers presenting as architectural distortion lower abnormality scores than masses or calcifications.

## Automation bias

**taib2026-automation-bias-eye-tracking**

[Taib AG, Partridge GJW, Phillips P, et al. Automation Bias in Action: Eye Tracking of Humans Reading Screening Mammograms with and without AI Prompts. Radiology 2026.](https://pubmed.ncbi.nlm.nih.gov/42446361/) PMID 42446361, doi:10.1148/radiol.252590

- Study: Multireader paired study with eye tracking; 10 UK breast screening programme readers, 60 screening cases read unaided and then with prompts from a commercial AI tool
- Finding: For cancers the AI missed, median reader sensitivity dropped from 71% unaided to 39% with AI, and readers made fewer fixations on those cases. For AI false positives, reader specificity rose from 21% to 39%. Reading time grew with the number of visible prompts, from 25 seconds with none to 34 seconds with four or more.
- Why it matters here: Shows both costs Polare targets, using a real commercial tool: an absent mark lowers vigilance, and every extra prompt adds reading time.

**dembrower2025-human-ai-interaction-screentrustcad**

[Dembrower KE, Crippa A, Eklund M, et al. Human-AI Interaction in the ScreenTrustCAD Trial: Recall Proportion and Positive Predictive Value Related to Screening Mammograms Flagged by AI CAD versus a Human Reader. Radiology 2025.](https://pubmed.ncbi.nlm.nih.gov/40100021/) PMID 40100021, doi:10.1148/radiol.242566

- Study: Analysis of the prospective ScreenTrustCAD trial; 54,991 women, 5,489 exams flagged for consensus discussion, 1,348 recalled
- Finding: Exams flagged only by AI CAD were recalled after consensus far less often than exams flagged only by one radiologist (4.6% versus 14.2%), yet the recalled AI-only flags were much more often cancer (PPV 22% versus 3.4%). The same pattern held for exams flagged by AI CAD plus one radiologist compared with two radiologists (recall 38.6% versus 57.2%, PPV 25.0% versus 2.5%).
- Why it matters here: Real-world evidence of the opposite error to automation bias: readers discount AI flags that carry more cancer than their own, so calibrated trust, not simply less trust, is the goal.

**dratsch2023-automation-bias-mammography**

[Dratsch T, Chen X, Rezazade Mehrizi M, et al. Automation Bias in Mammography: The Impact of Artificial Intelligence BI-RADS Suggestions on Reader Performance. Radiology 2023.](https://pubmed.ncbi.nlm.nih.gov/37129490/) PMID 37129490, doi:10.1148/radiol.222176

- Study: Prospective reader experiment; 27 radiologists, 50 mammograms with a BI-RADS suggestion from a purported AI system (incorrect for 12 of the 40 test cases)
- Finding: When the suggested category was wrong, the share of correctly rated mammograms fell from about 80% to 19.8% for inexperienced, 24.8% for moderately experienced and 45.5% for very experienced radiologists. Inexperienced readers were the most likely to follow an incorrect suggestion of a higher BI-RADS category.
- Why it matters here: The reference demonstration that wrong AI output drags down even expert mammography readers, the harm Polare's reliability cue is meant to reduce.

**rezazademehrizi2023-ai-suggestions-explainability**

[Rezazade Mehrizi MH, Mol F, Peter M, et al. The impact of AI suggestions on radiologists' decisions: a pilot study of explainability and attitudinal priming interventions in mammography examination. Sci Rep 2023.](https://pubmed.ncbi.nlm.nih.gov/37286665/) PMID 37286665, doi:10.1038/s41598-023-36435-3

- Study: Two experiments; 92 radiologists, 15 mammography examinations, 2,760 decisions, with varied explanation inputs and attitude priming
- Finding: Radiologists' diagnoses followed AI suggestions whether these were correct or incorrect. Neither giving more explanatory information about the suggestion nor priming readers' attitude toward AI did much to weaken the pull of incorrect suggestions.
- Why it matters here: Warns that explanation alone may not prevent over-reliance, so Polare's track-record display should itself be tested with readers.

**gaube2021-do-as-ai-say**

[Gaube S, Suresh H, Raue M, et al. Do as AI say: susceptibility in deployment of clinical decision-aids. NPJ Digit Med 2021.](https://pubmed.ncbi.nlm.nih.gov/33608629/) PMID 33608629, doi:10.1038/s41746-021-00385-9

- Study: Experiment; physicians with different levels of task expertise reviewed chest X-rays with diagnostic advice, some of it inaccurate, labelled as coming from an AI system or a human expert
- Finding: Inaccurate advice significantly reduced diagnostic accuracy whether it was presented as coming from AI or from a human. Radiologists gave advice lower quality ratings when it carried the AI label, whereas physicians with less task expertise did not.
- Why it matters here: Chest radiography rather than mammography, but it shows that wrong advice harms accuracy even among readers who rate AI advice as lower in quality.

## False marks and reading burden

**shahrvini2026-ai-versus-radiologist-false-positives** · *prior*

[Shahrvini T, Wood EJ, Joines MM, et al. Artificial Intelligence Versus Radiologist False-Positives on Digital Breast Tomosynthesis Examinations in a Population-Based Screening Program. AJR Am J Roentgenol 2026.](https://pubmed.ncbi.nlm.nih.gov/41031942/) PMID 41031942, doi:10.2214/AJR.25.33412

- Study: Retrospective observational; 3,183 screening DBT examinations in 2,977 women (2013-2017), commercial AI tool versus interpreting radiologists, with radiologist re-review of AI-flagged findings
- Finding: AI and radiologists had the same 10% false-positive rate, but only 13% of false-positive exams were shared. AI-only false positives occurred in older women (mean 60 versus 52 years), less often in dense breasts (24% versus 57%) and more often after prior breast surgery (37% versus 11%) or with a personal history of breast cancer (13% versus 2%). The findings flagged by AI alone were mostly benign calcifications (40%), asymmetries (13%) and benign postsurgical change (12%).
- Why it matters here: Shows that AI false alarms cluster in recognisable contexts (benign calcifications, postsurgical change, older women) that Polare can label for the reader.
- Prior (commercial detection): On screening DBT, false positives made only by a commercial AI were more often in women with prior breast surgery than false positives made only by radiologists (37% versus 11%), and 12% of AI-only flagged findings were benign postsurgical change.
- Prior (commercial detection): On screening DBT, benign calcifications were the most common finding flagged falsely by a commercial AI alone (40% of AI-only flagged findings).

**schwartz2020-cad-marks-interpretation-time**

[Schwartz TM, Hillis SL, Sridharan R, et al. Interpretation time for screening mammography as a function of the number of computer-aided detection marks. J Med Imaging (Bellingham) 2020.](https://pubmed.ncbi.nlm.nih.gov/32042859/) PMID 32042859, doi:10.1117/1.JMI.7.2.022408

- Study: Retrospective timing analysis; 10 radiologists, 1,832 bilateral digital screening mammograms
- Finding: Reading took 4.35% longer (median, typical reader) for every extra CAD mark, after adjustment for number of images, BI-RADS category and breast density. The authors found no sign that radiologists start ignoring marks when there are many.
- Why it matters here: Puts a number on the time cost of every extra mark, supporting Polare's aim of down-weighting low-reliability marks.

**lehman2015-cad-digital-screening**

[Lehman CD, Wellman RD, Buist DS, et al. Diagnostic Accuracy of Digital Screening Mammography With and Without Computer-Aided Detection. JAMA Intern Med 2015.](https://pubmed.ncbi.nlm.nih.gov/26414882/) PMID 26414882, doi:10.1001/jamainternmed.2015.5231

- Study: Observational, Breast Cancer Surveillance Consortium; 495,818 digital screening mammograms read with CAD and 129,807 without, 271 radiologists, 2003-2009
- Finding: CAD improved no performance measure: sensitivity was 85.3% with and 87.3% without CAD, specificity 91.6% versus 91.4%, and cancer detection 4.1 per 1000 either way. Among radiologists who read both with and without CAD, sensitivity was lower with it (odds ratio 0.53).
- Why it matters here: The cautionary history for any mark-based aid: marks shown without reliability information did not help readers, which is the gap Polare is designed to close.

**fenton2007-cad-screening-performance**

[Fenton JJ, Taplin SH, Carney PA, et al. Influence of computer-aided detection on performance of screening mammography. N Engl J Med 2007.](https://pubmed.ncbi.nlm.nih.gov/17409321/) PMID 17409321, doi:10.1056/NEJMoa066099

- Study: Observational; 429,345 screening mammograms in 222,135 women at 43 facilities in three US states (1998-2002), seven of which adopted CAD
- Finding: After CAD was introduced, specificity fell from 90.2% to 87.2%, positive predictive value from 4.1% to 3.2% and the biopsy rate rose by 19.7%, with no significant change in cancer detection. Across all facilities, CAD use was associated with lower overall accuracy (AUC 0.871 versus 0.919).
- Why it matters here: Quantifies the false-positive cost of first-generation CAD marks, the baseline against which Polare's alert-reduction claim should be judged.

## Open-source models

**velarde2024-robustness-public-models** · *prior*

[Velarde OM, Lin C, Eskreis-Winkler S, et al. Robustness of Deep Networks for Mammography: Replication Across Public Datasets. J Imaging Inform Med 2024.](https://pubmed.ncbi.nlm.nih.gov/38343223/) PMID 38343223, doi:10.1007/s10278-023-00943-5

- Study: Independent external evaluation; four publicly released models tested on four public datasets (CBIS-DDSM, INbreast, CMMD, OMI-DB)
- Finding: Only the best model generalised: AUC 0.88 on its internal NYU data, 0.90 on CMMD and 0.84 on OMI-DB, where at 0.92 specificity its sensitivity was 0.53 against 0.97 for the radiologist. The other three models performed poorly on external data. Among invasive cancers the best model was relatively weak on asymmetries and strong on masses, and it did better on in situ than on invasive cancers.
- Why it matters here: Direct evidence of where open models fail outside their home data and by lesion type, which is what Polare's literature priors for a new open-source model should encode.
- Prior (open source classifier): In an independent test on the OMI-DB dataset, a publicly released NYU classifier was relatively weak at identifying cancers presenting as asymmetries (11% of the missed cancers reviewed versus 0.6% of detected cancers).
- Prior (open source classifier): In an independent test on the OMI-DB dataset, a publicly released NYU classifier was relatively strong at identifying cancers presenting as masses (24% of the missed cancers reviewed versus 54% of detected cancers).

**yala2022-mirai-multi-institutional-validation**

[Yala A, Mikhael PG, Strand F, et al. Multi-Institutional Validation of a Mammography-Based Breast Cancer Risk Model. J Clin Oncol 2022.](https://pubmed.ncbi.nlm.nih.gov/34767469/) PMID 34767469, doi:10.1200/JCO.21.01337

- Study: Retrospective validation; 128,793 screening mammograms from 62,185 patients at seven hospitals in five countries, including Emory
- Finding: Mirai's concordance index ranged from 0.75 to 0.84 across the seven sites (0.77 at Emory); 3,815 of the mammograms were followed by a cancer diagnosis within 5 years.
- Why it matters here: Shows an open model holding up across sites on a global metric; Polare adds the subgroup and finding-level view that site-level validation does not give.

**shen2021-gmic-interpretable-classifier**

[Shen Y, Wu N, Phang J, et al. An interpretable classifier for high-resolution breast cancer screening images utilizing weakly supervised localization. Med Image Anal 2021.](https://pubmed.ncbi.nlm.nih.gov/33383334/) PMID 33383334, doi:10.1016/j.media.2020.101908

- Study: Model development; classifier trained with image-level labels only, evaluated on the NYU Breast Cancer Screening Dataset and CBIS-DDSM, with a reader study
- Finding: The model reached an AUC of 0.93 for breasts with malignant findings on NYU data and 0.858 on CBIS-DDSM. It produces pixel-level saliency maps of possible malignant findings although it saw no lesion annotations during training.
- Why it matters here: The archetype of Polare's second model class: a publicly released exam-level classifier whose only localisation is a saliency map learned without lesion labels.

**yala2021-mirai-risk-model**

[Yala A, Mikhael PG, Strand F, et al. Toward robust mammography-based models for breast cancer risk. Sci Transl Med 2021.](https://pubmed.ncbi.nlm.nih.gov/33504648/) PMID 33504648, doi:10.1126/scitranslmed.aba4373

- Study: Model development and validation; Mirai trained on data from Massachusetts General Hospital and tested on held-out sets from MGH (USA), Karolinska (Sweden) and Chang Gung Memorial Hospital (Taiwan)
- Finding: Mirai, an exam-level deep learning model that predicts breast cancer risk at several time points, reached C-indices of 0.76, 0.81 and 0.79 on the three test sets and had significantly higher 5-year AUCs than the Tyrer-Cuzick model. At MGH it classed 41.5% of women who developed cancer within 5 years as high risk, versus 22.9% for Tyrer-Cuzick.
- Why it matters here: Mirai's code and trained model are publicly released, making it a likely candidate for Polare's open-source exam-level model class.

**wu2020-nyu-breast-cancer-classifier**

[Wu N, Phang J, Park J, et al. Deep Neural Networks Improve Radiologists' Performance in Breast Cancer Screening. IEEE Trans Med Imaging 2020.](https://pubmed.ncbi.nlm.nih.gov/31603772/) PMID 31603772, doi:10.1109/TMI.2019.2945514

- Study: Model development on over 200,000 screening exams (over 1,000,000 images), with a reader study of 14 readers each reading 720 exams
- Finding: The network reached an AUC of 0.895 for predicting cancer in a breast on the screening population and was as accurate as experienced radiologists in the reader study; averaging its prediction with a radiologist's was more accurate than either alone. The trained models were released publicly.
- Why it matters here: A canonical openly available exam-level classifier of the kind Polare profiles alongside commercial detection AI.

## Saliency maps and Grad-CAM

**cerekci2024-saliency-xai-mammography**

[Cerekci E, Alis D, Denizoglu N, et al. Quantitative evaluation of Saliency-Based Explainable artificial intelligence (XAI) methods in Deep Learning-Based mammogram analysis. Eur J Radiol 2024.](https://pubmed.ncbi.nlm.nih.gov/38364587/) PMID 38364587, doi:10.1016/j.ejrad.2024.111356

- Study: Quantitative evaluation; mammograms from three centres with radiologist-drawn lesion boxes, deep learning cancer classifier tested on 748 women; Grad-CAM, Grad-CAM++ and Eigen-CAM scored with the Pointing Game
- Finding: The peak of the saliency map fell inside the radiologists' lesion box in only 41% of women with cancer for Grad-CAM, 30% for Grad-CAM++ and 35% for Eigen-CAM, and hardly more (41%, 31% and 36%) when only correctly classified cancers were counted.
- Why it matters here: A mammography-specific measurement: a Grad-CAM hotspot from a cancer classifier pointed at the actual lesion less than half the time, a figure Polare can use as the starting localisation prior for saliency-only models.

**saporta2022-benchmarking-saliency-chest-xray**

[Saporta A, Gui X, Agrawal A, et al. Benchmarking saliency methods for chest X-ray interpretation. Nat Mach Intell 2022.](https://www.nature.com/articles/s42256-022-00536-x) doi:10.1038/s42256-022-00536-x

- Study: Benchmark; seven saliency methods for localising pathologies on chest X-rays compared with a human radiologist benchmark
- Finding: Grad-CAM was usually the best of the seven methods at localising pathologies, yet every method fell significantly short of the human benchmark. The shortfall was greatest for small pathologies and those with complex shapes, and Grad-CAM localised better when the model was more confident.
- Why it matters here: Suggests when a Grad-CAM region is least trustworthy (small or irregular findings, low model confidence), which Polare can use to qualify saliency-based localisation.

**arun2021-saliency-map-trustworthiness**

[Arun N, Gaw N, Singh P, et al. Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging. Radiol Artif Intell 2021.](https://pubmed.ncbi.nlm.nih.gov/34870212/) PMID 34870212, doi:10.1148/ryai.2021200267

- Study: Benchmark; eight saliency map techniques evaluated on two public chest radiograph datasets (pneumothorax segmentation and pneumonia detection)
- Finding: None of the eight techniques met all four criteria (localisation utility, sensitivity to model weight randomisation, repeatability, reproducibility), and all localised worse than dedicated networks: AUPRC 0.024-0.224 versus 0.404 for a U-Net on pneumothorax, and 0.160-0.519 versus 0.596 for a RetinaNet on pneumonia. The authors advise using detection or segmentation models when localisation is what is needed.
- Why it matters here: The main justification for Polare treating a saliency region from an exam-level classifier as weaker evidence than a mark from a detection model.

**selvaraju2020-grad-cam**

[Selvaraju RR, Cogswell M, Das A, et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. Int J Comput Vis 2020.](https://link.springer.com/article/10.1007/s11263-019-01228-7) doi:10.1007/s11263-019-01228-7

- Study: Methods paper (journal version of an ICCV 2017 paper); image classification, captioning and visual question answering models on natural images, with human studies
- Finding: Grad-CAM uses the gradients flowing into the last convolutional layer to produce a coarse heatmap of the image regions that drove a prediction, and works across many CNN architectures without retraining. The authors show it helps reveal failure modes and dataset bias and lets untrained users tell a stronger model from a weaker one.
- Why it matters here: Defines the saliency method behind the open-source classifier's only localisation in Polare: a coarse map explaining the model's output, not the output of a trained lesion detector.

## Structuring free-text reports

**schmidt2026-acr-assess-ai-llm-monitoring**

[Schmidt K, Brink L, Bhatia N, et al. AI Monitoring AI With LLMs: The American College of Radiology's Imaging AI Registry. J Am Coll Radiol 2026.](https://pubmed.ncbi.nlm.nih.gov/42692226/) PMID 42692226, doi:10.1016/j.jacr.2026.08.022

- Study: Technical description of the LLM workflow behind the ACR Assess-AI registry; prompts developed for nine imaging AI use cases
- Finding: LLM prompts extract clinically relevant findings from radiology reports, and the registry pairs these with the outputs of deployed AI to monitor it at scale. In development cohorts, agreement with report-derived reference labels was 0.985 for intracranial hemorrhage and 0.997 for pulmonary embolism, but these cohorts also informed prompt refinement, so independent accuracy is not yet established.
- Why it matters here: A national registry built on the same design as Polare, LLM-derived labels from reports used to monitor deployed AI; its label accuracy still lacks independent validation.

**sheng2026-birads-structured-reporting-local-llm**

[Sheng W, Wang Y, Xiao L, et al. BI-RADS-compliant structured mammography reporting using locally deployed large language models under privacy constraints. Eur Radiol 2026.](https://pubmed.ncbi.nlm.nih.gov/41258455/) PMID 41258455, doi:10.1007/s00330-025-12147-2

- Study: Multicentre; 7,161 free-text mammography reports from three institutions; open-source Llama-3 fine-tuned on labels generated by a commercial LLM, output as a BI-RADS-oriented JSON schema with 23 features
- Finding: The locally run model reached precision 0.942, recall 0.929 and F1 0.932, with well-formed JSON in 96.4% of outputs; it was slightly below the commercial model and weakest for the 'special signs' category (F1 0.737 versus 0.947). The reference labels were produced by the commercial LLM, not by human annotators.
- Why it matters here: Shows mammography reports can be structured into BI-RADS fields by a local open-source LLM, the privacy-preserving route Polare needs for ground-truth linkage, but with accuracy measured only against another LLM.

**dennstadt2025-regex-versus-llm-birads**

[Dennstädt F, Lerch L, Schmerder M, et al. A comparative performance analysis of regular expressions and a large language model-based approach to extract the BI-RADS score from radiological reports. JAMIA Open 2025.](https://pubmed.ncbi.nlm.nih.gov/41245151/) PMID 41245151, doi:10.1093/jamiaopen/ooaf128

- Study: Method comparison; BI-RADS score extraction from 7,764 breast radiology reports (mammography, ultrasound, MRI, biopsy), evaluated against 199 manually classified reports
- Finding: Regular expressions and a locally run LLM were similarly accurate (89.20% versus 87.69%, P = .56), but the rule-based method was about 28,000 times faster. The LLM tended toward common categories, especially BI-RADS 2, while regular expressions more often returned 'unclear'.
- Why it matters here: For standardised fields such as the BI-RADS category, Polare can rely on simple rules and keep LLM extraction for free-text findings.

**fink2023-gpt4-ct-report-data-mining**

[Fink MA, Bischoff A, Fink CA, et al. Potential of ChatGPT and GPT-4 for Data Mining of Free-Text CT Reports on Lung Cancer. Radiology 2023.](https://pubmed.ncbi.nlm.nih.gov/37724963/) PMID 37724963, doi:10.1148/radiol.231362

- Study: Retrospective; 424 free-text lung cancer follow-up CT reports, ChatGPT versus GPT-4 with user-defined prompts, ground truth from four radiologists
- Finding: GPT-4 extracted lesion parameters correctly in 98.6% of cases (ChatGPT 84.0%), identified metastatic disease with 98.1% accuracy and labelled oncologic progression with an F1 score of 0.96. Confabulation occurred in 1.7% of GPT-4 outputs versus 13.7% for ChatGPT.
- Why it matters here: Supports using an LLM to turn free-text reports into ground-truth labels, and its measured confabulation rate argues for auditing a sample of Polare's extracted labels.

## Monitoring after deployment

**prathapan2026-cusum-drift-detection**

[Prathapan S, Samala R, Hadjiyski N, et al. Detecting Performance Drift in AI Models for Medical Image Analysis Using CUSUM Chart. J Imaging Inform Med 2026.](https://pubmed.ncbi.nlm.nih.gov/42449079/) PMID 42449079, doi:10.1007/s10278-026-02113-9

- Study: Methods study; cumulative sum (CUSUM) control chart applied to abrupt data drift for computer-aided breast cancer detection, using EMBED data
- Finding: A CUSUM chart detected a drift of 1.5 standard deviations in the model's test negativity rate within about 5 days on average, with roughly 293 days between false alarms. At about 40 cases per day almost no false alarms were expected over 60 days, and the method can also be applied when ground-truth labels are not available.
- Why it matters here: Offers a simple, well-understood drift detector, demonstrated on EMBED, that Polare could run on score distributions while waiting for 12-month ground truth.

**devries2023-mammography-systems-ai-performance** · *prior*

[de Vries CF, Colosimo SJ, Staff RT, et al. Impact of Different Mammography Systems on Artificial Intelligence Performance in Breast Cancer Screening. Radiol Artif Intell 2023.](https://pubmed.ncbi.nlm.nih.gov/37293340/) PMID 37293340, doi:10.1148/ryai.220146

- Study: Retrospective; 55,916 screening attendees in a UK regional programme (2016-2019), commercial AI algorithm assessed with a prespecified and a site-specific decision threshold
- Finding: At the prespecified threshold the AI would have recalled 48.3% of women, falling to 13.0% after local calibration (the service itself recalled 5.0%). Recall rates rose about threefold after a software upgrade of the mammography equipment, so separate thresholds per software version were needed; with these the AI would have recalled 91.4% of screen-detected and 34.1% of interval cancers.
- Why it matters here: The clearest published case of a scanner software change shifting a mammography AI's positive rate, the kind of drift Polare's per-scanner tracking is meant to catch.
- Prior (commercial detection): In a UK screening programme, a commercial AI's recall rate rose about threefold after a software upgrade of the mammography equipment, until thresholds were set per software version.

**daye2022-clinical-ai-implementation-governance**

[Daye D, Wiggins WF, Lungren MP, et al. Implementation of Clinical Artificial Intelligence in Radiology: Who Decides and How?. Radiology 2022.](https://pubmed.ncbi.nlm.nih.gov/35916673/) PMID 35916673, doi:10.1148/radiol.212151

- Study: Review; governance framework
- Finding: Proposes a governance road map for clinical AI in radiology built on four questions: who chooses the tools, what to evaluate before adoption, how to deploy them, and how to monitor and maintain them once in use.
- Why it matters here: Places post-deployment monitoring, Polare's function, among the core responsibilities of a radiology AI governance programme.

**feng2022-ai-quality-improvement**

[Feng J, Phillips RV, Malenica I, et al. Clinical artificial intelligence quality improvement: towards continual monitoring and updating of AI algorithms in healthcare. NPJ Digit Med 2022.](https://pubmed.ncbi.nlm.nih.gov/35641814/) PMID 35641814, doi:10.1038/s41746-022-00611-y

- Study: Review and perspective
- Finding: Because clinical machine learning systems can lose performance when their environment changes, the authors call for continuous monitoring after deployment by dedicated hospital AI quality-improvement units. Existing hospital quality-assurance tools can be adapted to monitor fixed algorithms, while methods for updating models continually remain immature.
- Why it matters here: Frames Polare as the kind of local, continuous quality-assurance layer the authors argue every deployed clinical AI needs.

## Interval cancers

**gommers2026-masai-interval-cancer**

[Gommers J, Hernström V, Josefsson V, et al. Interval cancer, sensitivity, and specificity comparing AI-supported mammography screening with standard double reading without AI in the MASAI study: a randomised, controlled, non-inferiority, single-blinded, population-based, screening-accuracy trial. Lancet 2026.](https://pubmed.ncbi.nlm.nih.gov/41620232/) PMID 41620232, doi:10.1016/S0140-6736(25)02464-X

- Study: Randomised controlled trial, primary outcome analysis; 105,934 women in Sweden randomised to AI-supported screening or standard double reading
- Finding: The interval cancer rate was 1.55 per 1000 with AI-supported screening and 1.76 per 1000 with standard double reading (proportion ratio 0.88, 95% CI 0.65-1.18), meeting non-inferiority. Sensitivity was higher with AI (80.5% versus 73.8%) at identical specificity (98.5%), an effect consistent across age and breast density and seen for invasive but not in-situ cancer.
- Why it matters here: The strongest evidence that AI support does not trade interval cancers for workload savings, with sensitivity reported by age, density and cancer type.

**koch2024-ai-markings-cancer-location**

[Koch HW, Larsen M, Bartsch H, et al. How do AI markings on screening mammograms correspond to cancer location? An informed review of 270 breast cancer cases in BreastScreen Norway. Eur Radiol 2024.](https://pubmed.ncbi.nlm.nih.gov/38396248/) PMID 38396248, doi:10.1007/s00330-024-10662-2

- Study: Retrospective informed review by four breast radiologists; 126 randomly selected screen-detected cancers and all 120 interval cancers with an AI score of 10, BreastScreen Norway
- Finding: AI marks were at the cancer site for all reviewed screen-detected cancers and for 78% (93 of 120) of interval cancers with the top AI score. Marks matched in both views for 79% of screen-detected but only 22% of interval cancers, and 31% of these interval cancers were still judged true negative on review.
- Why it matters here: Evidence on mark-level localisation accuracy of a detection AI, including the weaker single-view marks typical of cancers that readers did not recall.

**lang2021-ai-interval-cancer-reduction**

[Lång K, Hofvind S, Rodríguez-Ruiz A, et al. Can artificial intelligence reduce the interval cancer rate in mammography screening?. Eur Radiol 2021.](https://pubmed.ncbi.nlm.nih.gov/33486604/) PMID 33486604, doi:10.1007/s00330-021-07686-3

- Study: Retrospective; screening mammograms preceding 429 consecutive interval cancers in southern Sweden (2013-2017), scored 1-10 by an AI system and reviewed by two breast radiologists
- Finding: The AI gave the highest risk score to one in three interval cancers (143 of 429) on the preceding screen. In 83 of these the exam showed at least minimal signs of malignancy and the AI located the cancer correctly, corresponding to a potential 19.3% reduction in interval cancers.
- Why it matters here: Shows that a high score with a correctly placed mark on a screen read as negative can be an early true positive, so Polare's ground-truth linkage must handle later cancers at the marked site carefully.

## Using more than one AI model

**chen2025-rsna-challenge-algorithms** · *prior*

[Chen Y, Partridge GJW, Vazirabad M, et al. Performance of Algorithms Submitted in the 2023 RSNA Screening Mammography Breast Cancer Detection AI Challenge. Radiology 2025.](https://pubmed.ncbi.nlm.nih.gov/40793948/) PMID 40793948, doi:10.1148/radiol.241447

- Study: Challenge evaluation; 1,537 submitted algorithms tested on 5,415 women from one US and one Australian site
- Finding: The median algorithm had 27.6% sensitivity at 98.7% specificity and the top-ranked one 48.6% sensitivity. Recalling a case when any of the top 3 or top 10 algorithms flagged it raised sensitivity to 60.7% and 67.8% at recall rates of 2.4% and 3.5%, showing that different algorithms find different cancers. Sensitivity was lower on the US than the Australian data and for non-invasive than invasive cancers (43.8% versus 68.0% for the top-3 ensemble).
- Why it matters here: Supports Polare's multi-model view: algorithms disagree in useful ways, and the same algorithms perform differently across sites and cancer types.
- Prior (any ai): For an ensemble of the top three algorithms in the 2023 RSNA mammography challenge, sensitivity was lower for non-invasive than for invasive cancers (43.8% versus 68.0%).

**hsu2022-ensemble-external-validation** · *prior*

[Hsu W, Hippe DS, Nakhaei N, et al. External Validation of an Ensemble Model for Automated Mammography Interpretation by Artificial Intelligence. JAMA Netw Open 2022.](https://pubmed.ncbi.nlm.nih.gov/36409497/) PMID 36409497, doi:10.1001/jamanetworkopen.2022.42343

- Study: External validation; 37,317 screening examinations from 26,817 women at UCLA (2010-2020), ensemble of the 11 best models from the DREAM Mammography Challenge
- Finding: The ensemble's AUROC was 0.85 at UCLA, lower than the 0.90 and 0.92 in its original cohorts. Combined with the radiologist it matched radiologist performance overall, but in women with a prior history of breast cancer it had significantly lower sensitivity (0.596 versus 0.850) and specificity (0.803 versus 0.945) than the radiologist, and its specificity was lower in Hispanic women (0.894 versus 0.926). In the full text, sensitivity was lower in dense than in non-dense breasts for the ensemble with the radiologist (0.680 versus 0.853) and for the radiologist alone (0.685 versus 0.857).
- Why it matters here: A worked example of an ensemble that looked strong overall but failed in specific subgroups after moving sites, the failure mode Polare is built to detect locally.
- Prior (any ai): At an external US site, an AI ensemble combined with the radiologist was less sensitive in dense than in non-dense breasts (0.680 versus 0.853), as was the radiologist alone (0.685 versus 0.857).
- Prior (any ai): In women with a prior history of breast cancer, an AI ensemble combined with the radiologist had lower sensitivity than the radiologist alone (0.596 versus 0.850).
- Prior (any ai): In women with a prior history of breast cancer, an AI ensemble combined with the radiologist had lower specificity than the radiologist alone (0.803 versus 0.945).
- Prior (any ai): In Hispanic women, an AI ensemble combined with the radiologist had lower specificity than the radiologist alone (0.894 versus 0.926).

**salim2020-external-evaluation-three-algorithms**

[Salim M, Wåhlin E, Dembrower K, et al. External Evaluation of 3 Commercial Artificial Intelligence Algorithms for Independent Assessment of Screening Mammograms. JAMA Oncol 2020.](https://pubmed.ncbi.nlm.nih.gov/32852536/) PMID 32852536, doi:10.1001/jamaoncol.2020.3321

- Study: Retrospective case-control; 8,805 women (739 with cancer) from a Stockholm double-reading screening cohort, 2008-2015; women with implants or prior breast cancer excluded
- Finding: Three commercial algorithms differed widely on the same exams: AUC 0.956, 0.922 and 0.920, and sensitivity of 81.9%, 67.0% and 67.4% at the radiologists' specificity (first-reader radiologists 77.4%). Combining the best algorithm with the first reader gave 88.6% sensitivity at 93.0% specificity, more than any other combination tested.
- Why it matters here: Shows that commercial algorithms are not interchangeable, so reliability has to be profiled per model as Polare does; implants and prior breast cancer were again outside the evaluation.

**schaffter2020-dream-mammography-challenge**

[Schaffter T, Buist DSM, Lee CI, et al. Evaluation of Combined Artificial Intelligence and Radiologist Assessment to Interpret Screening Mammograms. JAMA Netw Open 2020.](https://pubmed.ncbi.nlm.nih.gov/32119094/) PMID 32119094, doi:10.1001/jamanetworkopen.2020.0265

- Study: Crowdsourced challenge with 126 teams; 144,231 US screening mammograms for training and validation and 166,578 Swedish examinations for independent validation
- Finding: No single algorithm outperformed radiologists: the best reached AUC 0.858 (US) and 0.903 (Sweden) and, at the radiologists' sensitivity, specificity of 66.2% and 81.2% against 90.5% and 98.5% for radiologists. An ensemble of the top algorithms combined with the US radiologists' assessments reached AUC 0.942 and 92.0% specificity at the same sensitivity.
- Why it matters here: Early evidence that combining several algorithms with the radiologist beats any single one, the premise behind Polare handling more than one model per exam.

## Clinical history from diagnosis and procedure codes

**kuchenbaecker2017-brca-cancer-risks**

[Kuchenbaecker KB, Hopper JL, Barnes DR, et al. Risks of Breast, Ovarian, and Contralateral Breast Cancer for BRCA1 and BRCA2 Mutation Carriers. JAMA 2017.](https://pubmed.ncbi.nlm.nih.gov/28632866/) PMID 28632866, doi:10.1001/jama.2017.7112

- Study: Prospective cohort; 6,036 BRCA1 and 3,820 BRCA2 female mutation carriers, median follow-up 5 years
- Finding: By age 80 an estimated 72% of BRCA1 and 69% of BRCA2 carriers develop breast cancer, and 44% and 17% ovarian cancer. Twenty years after a first breast cancer, the risk of cancer in the other breast was 40% for BRCA1 and 26% for BRCA2 carriers, and breast cancer risk rose with the number of affected relatives.
- Why it matters here: Quantifies how much a coded BRCA1/2 mutation raises the pre-test probability of cancer, context Polare can pull from diagnosis codes and show next to an AI mark.

**kim2015-mammography-after-reduction-mammoplasty**

[Kim H, Kang BJ, Kim SH, et al. What we should know in mammography after reduction mammoplasty and mastopexy?. Breast Cancer 2015.](https://pubmed.ncbi.nlm.nih.gov/24000038/) PMID 24000038, doi:10.1007/s12282-013-0494-y

- Study: Retrospective review; 70 mammography examinations in 39 patients after reduction mammoplasty and 22 examinations in 19 patients after mastopexy
- Finding: After reduction mammoplasty the usual mammographic changes were nipple elevation (84.3%), retraction of the lower breast (80%), skin thickening (78.6%), downward shift of glandular tissue (47.1%), a retroareolar fibrotic band (42.9%) and areolar skin calcification or lipid cyst (35.7%). Of two cancers in this group, one was missed and one was hard to diagnose on mammography.
- Why it matters here: Lists the benign postoperative changes that a procedure code for breast reduction should lead Polare to expect, since they can mimic or hide findings; no AI-specific data were found for this group.

**newman2013-hidradenitis-suppurativa-breast-imaging**

[Newman TM, Sheth MM, Levy A, et al. Hidradenitis suppurativa: Mammographic and sonographic manifestations in two cases. Radiol Case Rep 2013.](https://pubmed.ncbi.nlm.nih.gov/27330633/) PMID 27330633, doi:10.2484/rcr.v8i3.737

- Study: Case report; two women with hidradenitis suppurativa referred for breast imaging
- Finding: In one woman mammography showed a 1.1-cm skin-based lesion in the axilla, which ultrasound showed to be an intradermal complex cystic lesion with a sinus tract to the skin; in the other, mammography was negative and ultrasound showed a complex cystic mass just beneath the axillary dermis. The authors note that such patients can present for breast imaging with an axillary lump.
- Why it matters here: Only case-report evidence exists for how hidradenitis suppurativa appears on breast imaging and none on AI performance, so Polare can use the diagnosis only as a context flag for axillary or skin-based marks, not as a quantified prior.

**henderson2010-chest-radiation-surveillance**

[Henderson TO, Amsterdam A, Bhatia S, et al. Systematic review: surveillance for breast cancer in women treated with chest radiation for childhood, adolescent, or young adult cancer. Ann Intern Med 2010.](https://pubmed.ncbi.nlm.nih.gov/20368650/) PMID 20368650, doi:10.7326/0003-4819-152-7-201004060-00009

- Study: Systematic review of studies published from 1966 to December 2008
- Finding: Women given chest radiation for a childhood or young-adult cancer had standardised incidence ratios for breast cancer of 13.3 to 55.5 and a cumulative incidence of 13% to 20% by age 40 to 45, with risk rising linearly with radiation dose. The limited evidence suggests mammography can detect these cancers but with limited sensitivity.
- Why it matters here: Prior chest radiation, identifiable from history codes, marks a small group with very high pre-test probability at young ages, in whom a negative AI result deserves less reassurance.

**miglioretti2004-breast-augmentation-mammography-accuracy**

[Miglioretti DL, Rutter CM, Geller BM, et al. Effect of breast augmentation on the accuracy of mammography and cancer characteristics. JAMA 2004.](https://pubmed.ncbi.nlm.nih.gov/14747501/) PMID 14747501, doi:10.1001/jama.291.4.442

- Study: Prospective cohort from seven US mammography registries; 137 women with and 685 matched women without augmentation who had breast cancer, plus 10,533 and 974,915 women without cancer
- Finding: Among asymptomatic women, the sensitivity of screening mammography as read by radiologists was 45.0% with breast augmentation versus 66.8% without (P = .008), while specificity was slightly higher (97.7% versus 96.7%).
- Why it matters here: No study of AI performance in women with implants was found, and key AI evaluations (ScreenTrustCAD, Salim 2020) excluded them, so this radiologist-era result is the only prior Polare has: expect lower sensitivity and treat implant exams as outside the AI evidence base.

## What the literature does not settle

Found while searching PubMed in December 2026. These are the places where a site's own ledger is the only evidence.

- **Hidradenitis suppurativa.** No study of AI mammography performance in patients with hidradenitis suppurativa was found. The imaging literature is case reports. Polare can still record it as a parameter and measure the effect locally.
- **Implants.** No AI performance study in women with implants was found; two large AI trials excluded them. The only evidence is from radiologist reading without AI.
- **Breast density.** Published results disagree: some studies report lower sensitivity or more false positives in dense breasts, others report no difference or a higher share of top scores. Do not assume a direction; measure it.
- **Architectural distortion.** Published results disagree by modality and model: higher sensitivity but the highest false-positive rate for one tomosynthesis model, lower scores on 2D mammography for others.
- **Scanner and software.** One study shows AI recall rate changing after a mammography system software upgrade. No head-to-head comparison of detection across manufacturers was found.
- **Open-source models by lesion type.** A single study reports where a public model fails by finding type. Nothing by finding type was found for the other open models.
- **Prior availability.** One study, with a near-null result.
- **Alert fatigue from radiology AI.** No study measures alert fatigue from mammography AI directly. The closest evidence is reading time per computer-aided detection mark and per AI prompt.
