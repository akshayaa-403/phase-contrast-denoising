# VOTE: which biotech + computer-vision portfolio project?

A five-member panel debated which project to recommend. Each panellist researched independently, then they argued with each other in turns, then cast final votes.

## Result: Option A wins unanimously (heart-cell beat analysis, scoped to contractility)

**Who voted for what**

| Panellist | Round 1 (opening) | Round 2 (after cross-examination) | **Final vote** |
|---|---|---|---|
| BIOTECH | A > D > C > B | A > C > D > B | **A > C > D > B** |
| RESEARCHER | **C** > A > D > B | A = C > D > B (tie) | **A > C > D > B** |
| FDA | A > C > D > B | A > C > D > B | **A > C > D > B** |
| PROGRAMMER | A > C > D > B | A > C > D > B | **A > C > D > B** |
| HUMAN (×2) | A > C > D > B | A > C > D > B | **A > C > D > B** |

**Who changed their mind and why**
- **RESEARCHER** started with C (the only option with labels from an independent test) and moved to A only after PROGRAMMER committed to freezing all analysis settings, and writing down the expected drug effects, *before* downloading any drug video, and to reporting comparison with other tools as agreement rather than accuracy.
- **BIOTECH** moved C above D after FDA pointed out that D's toxicity labels are too weak to act on.

**Weighted tally** (rank points 3/2/1/0; HUMAN counts twice; 6 votes in total)

| Option | First-choice votes | Points |
|---|---|---|
| **A: Heart-cell beat analysis** | **6 of 6** | **18** |
| C: Pathology slides for immunotherapy eligibility | 0 | 12 |
| D: Cell Painting drug effects | 0 | 6 |
| B: Organoid drug response | 0 | 0 |

**What the panel agreed A must be** (conditions attached to the votes)
1. **Scope:** a tool that measures how fast and how strongly human heart cells contract, and detects whether a drug weakens or speeds them. **No** claims of toxicity prediction, CiPA, "qualified model" or "replaces animal testing" (FDA, BIOTECH).
2. **Wording FDA approved:** *"This project builds and checks an open analysis tool for video motion of human stem-cell-derived heart cells, a readout that ICH S7B Q&A 2.3 lists as one supporting in vitro platform; it is not a CiPA endpoint, not a qualified proarrhythmia model, and does not predict drug safety in people."*
3. **Friend pitch (HUMAN, with FDA's edit):** *"I built a tool that watches videos of human heart cells beating in a dish and measures how fast and how hard they squeeze, so you can see whether a drug weakens the heart, in human cells, before animal or human testing."*
4. **Settings frozen in advance:** a tagged commit with the settings, expected effect directions and statistics before any drug video is downloaded; otherwise the drug results are reported as exploratory only (RESEARCHER).
5. **Count samples correctly:** statistics use independent biological samples (dishes), not movies; synthetic-video error and real-data agreement are reported separately (RESEARCHER).
6. **Demo early:** arrow video and beat trace by day 3; live demo by the end of week 2 (HUMAN).
7. **Day-1 check:** open one SarcGraph archive and its metadata. If no real drug effect can be shown on real videos, **stop and revisit the choice** instead of carrying on (HUMAN, PROGRAMMER).
8. **State the gaps openly:** no videos of positive-control or proarrhythmic drugs (E-4031, nifedipine, dofetilide) exist publicly (FDA).

**Fallback:** C (pathology slides), framed as "prioritising who gets genetic testing first", never "skipping tests" (FDA). It must hold out whole hospitals to avoid the site-fingerprint problem (RESEARCHER).

**Papers and documents the panel needs** (combined and de-duplicated; ★ = asked for by 2 or more panellists)

| DOI / identifier | What | Requested by | Status |
|---|---|---|---|
| ★ 10.1161/CIRCRESAHA.117.312067 | Sala et al. 2018, MUSCLEMOTION | BIOTECH, RESEARCHER, PROGRAMMER, HUMAN | Full text not read; open access on PMC |
| ★ 10.1093/toxsci/kfaa058 | Saleem et al. 2020, blinded contractility study | BIOTECH, HUMAN | PDF needed |
| ★ 10.21105/joss.05322 | SarcGraph software paper | RESEARCHER, PROGRAMMER | DOI unverified; PDF needed |
| ★ 10.7910/DVN/GHMKWJ | SarcGraph-2DMB dataset (README, `metadata.tab`) | RESEARCHER, PROGRAMMER | Licence checked; metadata needed |
| ★ 10.1007/978-3-030-58536-5_24 | Teed & Deng 2020, RAFT optical flow | RESEARCHER, PROGRAMMER | DOI unverified; PDF needed |
| 10.5281/zenodo.13929568 | Finsberg brightfield stack | PROGRAMMER | Files and licence checked |
| Finsberg et al. 2024, Biomed Phys Eng Express 10(6):065004 | Their motion method and frame rate | PROGRAMMER | DOI not found; PDF needed |
| 10.1007/3-540-45103-X_50 | Farnebäck 2003, classical optical flow | PROGRAMMER | DOI unverified; PDF needed |
| 10.1016/j.stemcr.2015.02.007 | Maddah et al. 2015, Pulse | RESEARCHER | PDF needed |
| 10.1038/srep11817 | Brightfield optical flow with E-4031 / verapamil | BIOTECH | PDF needed (are its videos public?) |
| 10.2131/jts.43.493 | Isobe et al., motion imaging in safety testing | BIOTECH | DOI inferred, unverified; PDF needed |
| 10.1016/j.celrep.2018.08.079 | Blinova et al. 2018, CiPA heart-cell study | FDA | DOI from memory, unverified; PDF needed |
| ICH E14/S7B Q&As (R1), 20 Aug 2026 | database.ich.org | FDA | Read in full |
| ICH S7A, Step 4 | pmda.go.jp/files/000156011.pdf | FDA | Read in full |
| Camzyos (mavacamten) US label | DailyMed / Drugs@FDA | FDA | PDF needed |
| FDA guidance, In Vitro Companion Diagnostic Devices (2014) | fda.gov | FDA | PDF needed (only if C) |
| Federal Register 2026-19350 | "Nonclinical testing" terminology rule | FDA | PDF needed |
| FoundationOne CDx P170019/S029 | FDA device page | FDA | Page seen (only if C) |
| 10.1038/s41467-021-24698-1 | Howard et al. 2021, site leakage in TCGA | RESEARCHER | PDF needed (only if C) |
| arXiv:2312.10944 | El Nahhas et al., CPTAC external cohort | RESEARCHER | PDF needed (only if C) |
| (no DOI) | Plain-language explainer of hiPSC heart cells in drug safety | HUMAN | Any reputable review |

---

The full discussion follows.

**The options**

| | Project | One line |
|---|---|---|
| **A** | Heart-cell beat analysis from video | Film beating human stem-cell-derived heart cells, measure beat rate, rhythm and contraction with optical flow, detect drug effects |
| **B** | Organoid drug response | Measure whether lab-grown mini-tumours shrink under a drug, from plain microscope images |
| **C** | Pathology slides to immunotherapy eligibility | Predict the MSI biomarker (decides immunotherapy eligibility) from standard tumour slides |
| **D** | Cell Painting drug effects | Group drugs by what they do to stained cells, and try to flag toxic ones |

**The panel**

| Panellist | Perspective | Vote weight |
|---|---|---|
| BIOTECH | Industry drug-discovery scientist: scientific validity, translational relevance | 1 |
| RESEARCHER | Academic computer-vision researcher: novelty, evaluation rigour | 1 |
| FDA | Regulatory-science specialist: what each project may honestly claim | 1 |
| PROGRAMMER | The engineer who builds it on Colab: data size, tools, demo | 1 |
| HUMAN | A regular non-specialist: do I understand it, care, remember it? | **2** (and breaks ties) |

Shared starting brief: what earlier research found about each option's data (summarised in the options above; facts are re-checked by panellists where they cite sources).

---

## Round 1: Opening statements (written independently, in parallel)

**BIOTECH (opening):**

My ranking: **A, then D, then C, then B.** I'm choosing A for a different reason than the brief gives, so I want to set that out first.

**A (heart-cell beating), 1st.** I would drop the proarrhythmia/CiPA angle. CiPA's in vitro endpoints are electrical (MEA, voltage dyes), and no public video set carries CiPA drug labels. The angle that does hold up is **contractility**, which means drug-induced weakening or strengthening of the heartbeat. Pharma safety teams screen for it, and it maps straight onto the translational gap. I checked a blinded multicenter study (Saleem et al., *Toxicol Sci* 2020, CRACK-IT InPulse) that tested up to 28 drugs with known effects on contractility. Animal models predicted human contractility changes with about 78% accuracy. hiPSC-CM platforms ranged from 44 to 85% and reached 85% in 2D and 93% in 3D tissues after tuning. In 2D, contraction and relaxation times were the main predictive readouts, and those are exactly what optical flow measures. An open video tool for this already exists: MUSCLEMOTION (Sala et al., *Circ Res* 2018), which I checked. That gives the person a published reference to benchmark against. A biotech hiring manager would understand "measures how human heart cells in a dish beat, and whether a drug weakens them" right away.

**D (Cell Painting), 2nd.** It is the most industry-standard of the four, since the JUMP consortium includes several pharma companies (unverified which ones). But the honest deliverable is mechanism-of-action retrieval, which is a step removed from trial failure. Morphology-to-DILI prediction sits around 0.65–0.74 balanced accuracy. Disk space on Colab and plate/batch effects are serious risks. There is also a risk that it turns into modelling on precomputed features rather than real computer vision.

**C (MSI from pathology slides), 3rd.** It is scientifically sound and tied to efficacy, because selecting the right patients reduces efficacy failures. But it is clinical biomarker work, not preclinical, and it is a heavily trodden benchmark. **B (organoids), last.** There are no usable drug-response labels, so any claim about drug response would go beyond what the data can support.

**The biggest scientific weakness of A, which is both my top pick and the person's favourite:** there are almost no compounds to test. The best labelled set, SarcGraph, has three agents: isoproterenol, mavacamten and endothelin-1. It is fluorescence imaging of sarcomeres, not brightfield. So "detects drug effects" means showing three expected effects, not validating anything, and the write-up must say so. A second point, from memory and unverified: hiPSC-CMs are immature and fetal-like, and often respond weakly to beta-adrenergic stimulation, so even the isoproterenol effect may be small. That actually makes a useful, honest point about the translational gap.

**Biggest weakness of D, my runner-up:** none of these datasets come with toxicity labels in the images. Any "toxicity" claim depends on joining a separate list like DILIrank, and that link is weak.

**My question for FDA:** does in vitro *contractility* have any formal standing in ICH S7A/S7B or in FDA guidance? Or is it purely a sponsor-internal screen for reducing risk? If it's the latter, A should be framed as discovery-stage safety, not regulatory, and I'd like that confirmed before we recommend it.

Sources checked: [Saleem et al. 2020, Toxicol Sci](https://academic.oup.com/toxsci/article/176/1/103/5839757); [Sala et al. 2018, MUSCLEMOTION (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5805275)

---

**RESEARCHER (opening):**

I judge each option on three questions. Is the ground truth real? Can the test data be kept truly separate from the training data? Would a reviewer see anything new? On that basis my ranking is **C > A > D > B**.

**1. C (MSI from pathology).** It is the only option where the labels come from an independent measurement. MSI status is set by molecular testing, not by someone looking at the image. It is also the only option with a realistic external test cohort (CPTAC; its open access and MSI labels are unverified). Novelty is low, because Kather 2019 and Echle 2020 already did this. So the contribution would have to be rigour: a cross-site test, calibration, and the trial-screening simulation. **Biggest weakness:** site leakage. Howard et al. (Nat Commun 2021, verified) showed that each TCGA submitting site leaves a detectable "fingerprint" in its slides. Models trained and tested on the same sites report inflated accuracy, and stain normalisation does not remove the fingerprint. Splitting only by patient is not enough. Unless the split holds out whole sites, or the external cohort really gets done, a reviewer will discount the AUROC.

**2. A (heart-cell beats).** It is honest if framed as a tool, but it is not new. MUSCLEMOTION (Sala et al., Circ Res 2018, verified) and Pulse (Maddah et al., Stem Cell Reports 2015, verified) already measure beat rate and contraction from label-free video, including drug responses. The one fresh angle is the classical-versus-learned optical flow comparison (Farneback vs RAFT). **Biggest weakness:** there is no ground truth on real data. The synthetic videos only test what we chose to simulate, which is partly circular. The one real drug set (SarcGraph) is fluorescence, not brightfield, and uses drugs that change contraction strength, not proarrhythmic ones. We would be detecting effects whose direction we already know, on a small number of movies that may not be independent replicates. That makes it a sanity check, not a validation. Nothing in it touches the toxicity question that motivates the project.

**3. D (Cell Painting).** The mechanism-of-action labels are real and there is plenty of data. But the evaluation traps are serious. The same compound shows up across doses, wells and plates, so the test set has to hold out whole compounds and handle batch effects. The toxicity version tops out around 0.65-0.74 balanced accuracy (Lejal 2023). And if we use precomputed embeddings to fit Colab, the computer vision mostly disappears.

**4. B (organoids).** There are no usable labels for drug response, so I see no defensible evaluation.

**Question for BIOTECH:** CiPA's validated endpoints are electrophysiological, from multi-electrode arrays and voltage dyes, not motion video (unverified, from memory). Would your safety-pharmacology group give any weight to a beat-motion tool validated only on contraction-strength drugs (mavacamten, isoproterenol)? Or would they see it as unrelated to the proarrhythmia question?

---

**FDA (opening):**

My ranking is **A > C > D > B**. I'm judging each option by whether its claims would survive a regulator's reading, not by how impressive it sounds.

**A first, because a regulatory text names this method.** I read the ICH E14/S7B Q&As (R1), current version dated 20 August 2026 (database.ich.org). Q&A 2.3 lists "visual or impedance-based motion approaches" as an accepted technology platform for follow-up studies on stem-cell-derived heart cells (hiPSC-CMs). It also says "the analysis package used for marking and interpreting waveforms should be described." An open, validated beat-analysis tool is exactly that kind of analysis package. Q&A 2.2 names "irregular beating" and "prolonged contractions, single or multiple premature contractions" as signs of proarrhythmic activity. The same answer warns that contractility measures are "inadequate to fully characterise the electrophysiological effects of a drug on repolarisation."

- **A may claim:** a documented, reproducible motion-analysis package of the kind Q&A 2.3 describes. It is checked against synthetic videos with known ground truth. It detects known drug effects on rate and contraction strength (isoproterenol, mavacamten). It flags irregular-beat patterns, but only on synthetic data.
- **A may not claim:** that motion is a CiPA-validated endpoint (CiPA used MEA and voltage-sensing dyes, per the brief), that it predicts TdP risk, or that it is a "qualified model." The June 2026 Q&A allows alternative assays as a core part of the risk assessment only "when the alternative assays are qualified for this context of use." It also cannot claim the "biological sensitivity" Q&A 2.5 asks for: calibration with E-4031/dofetilide, nifedipine and mexiletine. No public video we found includes those drugs.

The FDA Modernization Act 2.0 changed the law's wording from animal tests to "nonclinical tests," with cell-based assays as an example (verified on congress.gov bill text). FDA's September 2026 rule on "nonclinical testing" terminology is Federal Register 2026-19350 (seen in search results only; I did not read the notice). Act 3.0 passed the Senate in December 2025 and the House in July 2026, but I found no sign it has become law (unverified). So A fits current policy, as long as it's described as a tool and not as evidence.

**C second, because its regulatory path is the clearest.** The pembrolizumab MSI-H label requires status "determined by an FDA-approved test." Approved tests include FoundationOne CDx (P170019/S029, FDA page) and the Ventana MMR RxDx panel (news reports). Press reports say OncoMate MSI Dx was approved in November 2026 (unverified against FDA's list).

- **C may claim:** a retrospective, research-use pre-screening model with external validation from TCGA to CPTAC, plus calibration. External validation and calibration are what FDA reviewers ask for first.
- **C may not claim:** to be a companion diagnostic or to decide eligibility. Any test used to select patients for the drug would be a Class III PMA device (unverified; from FDA's 2014 IVD companion diagnostic guidance, which I didn't re-check today). The "genetic tests avoided" simulation crosses that line if negatives skip confirmatory testing. It should be reframed as "prioritising who gets tested first."

**D third:** DILIrank labels come from human data, which helps on translation, but a balanced accuracy of 0.65-0.74 is not good enough to base a decision on. **B last:** it has no response labels.

**My question for BIOTECH:** Do safety-pharmacology teams actually use video-based motion as an S7B follow-up assay? And would a hiring manager value a motion package that has no positive-control calibration data (E-4031, nifedipine), or see that gap as fatal?

---

**PROGRAMMER (opening):**

I'm the one who has to build this in Colab, so I ranked the options on data friction, compute, library maturity and how good the demo looks.

**My ranking: A > C > D > B.**

1. **A (heart-cell beats).** This needs the least compute. Optical flow on short clips runs fine on a free T4. Farneback comes with OpenCV, and RAFT is built into torchvision (`raft_small` / `raft_large`), so nothing has to be trained. Synthetic videos where I set the beat rate myself give exact ground truth without downloading anything. It also makes the best demo: a video with a flow overlay next to a live beat trace and the numbers for rate, irregularity and contraction/relaxation timing.
2. **C (MSI from pathology).** This is the safest build. The tiles are small images, `timm` handles it, and the CRC subset (~22 GB) fits on Colab disk. The catch is that the topic is well-worn, and the CPTAC external test needs whole-slide .svs files plus openslide and tiling. That pipeline is slow and heavy (unverified for CPTAC sizes).
3. **D (Cell Painting).** The data is CC0 with no account needed, which is nice. But the raw 5-channel 16-bit TIFFs are big. If I fall back to precomputed profiles or embeddings, the project turns into tabular ML, which fails the "real CV" rule. Getting toxicity labels also means joining another dataset.
4. **B (organoids).** Segmentation is easy, but the only drug dataset has undocumented response labels. I can't build an honest evaluation on labels I don't understand.

**Build plan for A (my top pick and the person's favourite):**
- Week 1: a synthetic video generator and the Farneback pipeline. From the motion signal I get peak detection, beat rate, RR-interval variability and contraction/relaxation times. Validate against the known synthetic values.
- Week 2: run on the Finsberg stack. I checked it: it's an .nd2 file (471 MB), but the same record has a 42 MB .npy version, so I don't need an .nd2 reader. Compare against their open motion code, then add RAFT and compare classical against learned flow on speed and accuracy.
- Week 3: a SarcGraph drug subset, then a Gradio or Streamlit demo and the write-up.

**Biggest engineering risk for A:** I checked the Harvard Dataverse page for SarcGraph. It's CC BY 4.0 with no restricted files, but it's **about 121 GB**, split into 130 .7z archives of roughly 0.7-1.3 GB each. That is more than Colab's disk. The fix is to stream it: download one movie, extract it, compute metrics, delete it, and loop. In practice I'd take about 10 baseline and 10 drug movies per condition (~20 GB of transfers). Colab sessions can time out partway through, so the loop has to save progress and pick up where it stopped. Two more open points: I haven't verified what's inside the archives (probably TIFF stacks), and those are fluorescence movies, not brightfield, so the method has to work on both kinds of image.

**Fallback if A stalls:** C, because its data fits on disk and the training loop is routine.

**My question for BIOTECH:** the only drug-labelled movies are fluorescence movies of inotropic drugs (isoproterenol, mavacamten, endothelin-1), not brightfield movies of proarrhythmic drugs. Would a drug-discovery scientist see "my tool detects the expected direction of each drug's effect on rate and contraction" as a credible validation? Or does it only count if it's shown on brightfield and on arrhythmia-relevant drugs?

---

**HUMAN (opening):**

Here's how I understand the four options:

- **A:** Film a dish of beating heart cells grown from human stem cells, measure how fast and how evenly they beat, and show that a drug changes the beat.
- **B:** Photograph tiny lab-grown tumour balls and see whether chemo shrinks them. There's almost no data for this, and nobody says which ones "responded."
- **C:** Show a computer a picture of a tumour biopsy and have it guess whether the patient would qualify for immunotherapy, so some genetic tests could be skipped.
- **D:** Stain cells with coloured dyes after treating them with thousands of chemicals, then group the chemicals by what they do and maybe flag the toxic ones.

**My ranking: A, then C, then D, then B.**

A wins on gut feel. A heart beating in a dish is something I'd remember a week later and tell someone at dinner. Heart side effects are also something I already link to drugs being pulled, so the connection to "why drugs fail" feels natural. And the person wants it, which matters because they have to live with it for three weeks. What worries me is that there's no public video of heart cells on dangerous drugs. The honest version becomes "I built a heartbeat measuring tool and showed it notices a drug that speeds the heart up." That's fine, but it's a ruler, not a crystal ball. **I'd lose interest in A** if the demo is a spreadsheet of numbers with no video showing the motion, or if the pitch needs so many "this is not a toxicity predictor" disclaimers that it sounds like nothing.

C is easy to grasp: "a photo of the tumour tells you who gets the drug." It also fits the "drugs fail because they go to the wrong patients" part of the story. But it was done in 2019 and scored 0.92. **I'd lose interest in C** if the headline ends up being "I got 0.90, the paper got 0.92," or if a week goes into downloading 22 GB of image tiles.

D sounds impressive, but "mechanism of action" means nothing to me, and toxicity accuracy around 0.65-0.74 sounds only a little better than guessing. B doesn't have enough data to say anything.

**Blunt questions:**

- **BIOTECH:** If a video beat-counter can't tell a dangerous heart drug from a safe one, would any drug company actually care about it? Does anyone use video beat analysis in real safety testing?
- **FDA:** The brief says regulators now accept lab-grown heart-cell data, but only electrical recordings, not video. Is it honest for A to lean on that story at all?
- **PROGRAMMER:** Could A have a side-by-side video with motion arrows drawn on it working in week one? That's the thing a hiring manager would actually watch.

---

## Round 2: Cross-examination (sequential; each speaker has read everything above)


**BIOTECH (round 2):**

**HUMAN and FDA, does anyone use video beat analysis in real safety testing?** Yes, but as a supporting assay, not the main one. FDA has already quoted ICH Q&A 2.3, which names "visual or impedance-based motion approaches". Commercial video-motion systems also exist. For example, Isobe and colleagues (J Toxicol Sci) ran Sony SI8000 phase-contrast imaging on hiPSC-CMs at 150 fps. The same group concluded that motion imaging should be combined with MEA and ion-channel data rather than used alone. HUMAN, on "can it tell a dangerous drug from a safe one": for contractility, *weakening* the heart is the danger. Mavacamten, one of the SarcGraph drugs, carries an FDA boxed warning for heart failure from reduced systolic function (verified). A tool that measures that weakening is measuring a real safety liability. It cannot tell you about arrhythmia, and it should not claim to.

**RESEARCHER, would my group give it weight?** As a tool for detecting contractility liability in early discovery, yes. For proarrhythmia, no, and I would not pitch it that way. I do disagree with you that "nothing in it touches the toxicity question." A drug that weakens contraction is a toxicity, and Saleem 2020 showed that how good the measurement is (44-85% accuracy depending on platform and analysis) is where the bottleneck lies. HUMAN, that's also why "a ruler, not a crystal ball" undersells it: better rulers are exactly what this field needs.

**PROGRAMMER, is direction-of-effect a credible validation?** It shows the tool measures what it claims, which is analytical validation, not predictive validation. The fluorescence movies are actually an advantage here. SarcGraph tracks sarcomere shortening directly, so on the same movies the optical-flow contraction amplitude can be compared against an independent sarcomere-strain measurement. RESEARCHER, that is real ground truth on real data, not just synthetic videos. The brightfield claim then rests on the Finsberg stack plus agreement with MUSCLEMOTION.

**FDA, is missing E-4031/nifedipine calibration fatal?** It would be fatal for a regulatory submission, but not for a portfolio. A hiring manager will ask "where is your hERG-blocker positive control?" and the write-up should answer that up front. A brightfield optical-flow study did test E-4031, verapamil and blebbistatin (Sci Rep 2015, srep11817), but I found no public data deposit (unverified). The person should check its data-availability section before we give up on this.

**Ranking change:** **A > C > D > B.** I've moved C above D. RESEARCHER's point that C has independent molecular ground truth, together with PROGRAMMER's point that D shrinks to tabular ML on Colab, outweighs D's closeness to industry. A stays first, scoped to contractility.

Sources: [Isobe et al., J Toxicol Sci](https://www.jstage.jst.go.jp/article/jts/43/8/43_493/_html/-char/en); [Sci Rep srep11817](https://www.nature.com/articles/srep11817); [Camzyos label summary](https://drugs.com/pro/camzyos.html)

---

**FDA (round 2):**

**BIOTECH, does in vitro contractility have formal standing?** Partly, and only through two narrow routes. I checked ICH S7A (PMDA-hosted Step 4 text). Section 2.8.1.2 lists "Cardiac output, ventricular contractility, vascular resistance" as *follow-up* cardiovascular studies. These are run case by case after a signal appears, not as part of the core battery, which covers blood pressure, heart rate and ECG. S7A does not say those studies should be done in vitro on hiPSC-CMs. S7B Q&A 2.2 (R1, 20 Aug 2026) covers contractility only as a *proarrhythmia* clue ("abnormal mechanical activity"), and Q&A 2.3 names "visual or impedance-based motion approaches" as a platform. No ICH or FDA document I found sets hiPSC-CM contractility as a standalone inotropy endpoint. So you are right: A should be framed as discovery-stage safety de-risking (the CRACK-IT/Saleem space), with an S7B link only for irregular-beat detection.

**HUMAN, is it honest to lean on the regulatory story?** One correction first: the regulatory text does *not* limit regulators to electrical recordings. Q&A 2.3 names video motion explicitly. What the text does say (Q&A 2.2) is that mechanical readouts alone are "inadequate" to describe a drug's effect on the heart's electrical recovery. So you don't need a pile of disclaimers. One sentence is enough and stays honest: *"Regulators list video motion of human heart cells as a supporting readout; this project builds and checks the measuring instrument, not the risk verdict."*

**BIOTECH, I disagree on two points.**
- **Mavacamten is not a toxicity example.** Weakening contraction is mavacamten's *intended* effect: it is a myosin inhibitor for obstructive hypertrophic cardiomyopathy. The boxed warning reflects too much of that intended effect, not an off-target toxicity (I did not re-open the label today, so treat that point as unverified). Detecting it shows the tool can measure negative inotropy, which is analytical validation. It is not detection of a hidden liability, and the write-up must not call it that.
- **Sarcomere strain is not "ground truth".** It is a *comparator method*. Regulators and metrology both treat two-method agreement as method comparison: report Bland-Altman limits and ICC, not "accuracy". It is still the strongest real-data check A has, and I support adding it.

I agree that missing E-4031 data is not fatal for a portfolio. Q&A 2.5 calibration applies to the *biological preparation*, while this project validates the *analysis software*. The person should still name the gap.

**HUMAN, one challenge on C.** Your summary said C means "some genetic tests could be skipped." That is exactly the claim C may not make. The pembrolizumab label requires MSI/dMMR status "determined by an FDA-approved test." C stays honest only as "prioritise who gets tested first."

**Ranking (unchanged): A > C > D > B.**

Sources: [ICH S7A Step 4 (PMDA)](https://www.pmda.go.jp/files/000156011.pdf); [ICH E14/S7B Q&As (R1)](https://database.ich.org/sites/default/files/ICH%20E14_S7B%20Q%26As%28R1%29%202026_2008.pdf); [FoundationOne CDx P170019/S029](https://www.fda.gov/medical-devices/recently-approved-devices/foundationone-cdx-p170019s029)

---

**RESEARCHER (round 2):**

**BIOTECH, thank you for answering my question.** I take back "nothing in A touches toxicity". Measuring negative inotropy is measuring a recognised class of liability. FDA is right, though, that mavacamten weakens contraction *on purpose*. So detecting it shows the tool can measure weakening. It does not show the tool can find a hidden hazard.

**FDA, on Q&A 2.3:** I accept it. Video motion is a named platform, and that is the strongest reason A is more than a toy. But it supports A's *relevance*. It says nothing about whether A's *evaluation* is sound, and that is my job here.

**BIOTECH and FDA, I disagree with both of you on the sarcomere comparison.** FDA called it a comparator rather than ground truth, which is right, but there is a further problem. Optical flow and SarcGraph strain are both computed from the *same pixels of the same movie*. Out-of-focus frames, drift and photobleaching corrupt both, so their errors are correlated, and close agreement can partly reflect shared failure. Report Bland-Altman and ICC, but also show where they disagree. **BIOTECH, a second point:** Saleem 2020's 44-85% spread is across whole *platforms* (cell source, format, instrument, analysis together). It does not show that analysis software is the bottleneck (unverified whether the paper separates those factors).

**Does four votes for A move me?** A head count does not. What moves me is evidence about C. A TCGA-to-CPTAC protocol paper (El Nahhas et al., arXiv 2312.10944) used only **105** external CPTAC patients and got AUROC 0.85 with a 95% CI of **0.74-0.94**. So C's best feature, the external cohort, is small. It also needs a heavy whole-slide pipeline (PROGRAMMER) and gives a headline that ties the 2019 paper (HUMAN). Without that cohort, C is a re-run of Kather on TCGA, which has known site leakage. The two options are now closer than I first said.

**What would convince a reviewer:**
- **A:**
  - Synthetic videos with known truth, swept across noise, drift, bleaching, frame rate and arrhythmic patterns, with error reported against each factor.
  - Method comparison with SarcGraph on fluorescence and with MUSCLEMOTION on Finsberg brightfield.
  - **Analysis parameters frozen before the drug movies are opened**, with the expected direction of each effect written down in advance.
  - Effect sizes with 95% CIs, counting independent samples rather than movies.
  - Test-retest reproducibility.
  - Farneback vs RAFT on both error and speed.
- **C:**
  - Train/test split that holds out whole TCGA sites, not just patients (Howard 2021).
  - Patient-level aggregation and calibration curves.
  - CPTAC as the external test, with its CI reported honestly.
  - Framing as "prioritise who gets tested first", per FDA.

**Current ranking: A ≈ C > D > B. I'll now break the tie for A,** but only if the frozen-parameter, comparator-based evaluation above is in the plan. Without it, I would go back to C.

Sources: [El Nahhas et al., arXiv 2312.10944](https://arxiv.org/pdf/2312.10944); [Howard et al. 2021](https://www.nature.com/articles/s41467-021-24698-1); [Sala et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5805275)

---

**PROGRAMMER (round 2):**

**HUMAN, can the video with motion arrows work in week one?** Yes, by day 3. OpenCV's Farneback flow on a synthetic beating video, arrows drawn every 16 pixels, saved as an MP4 next to a live beat trace. That's about 150 lines of code with no download. By day 5 the same overlay runs on the real Finsberg brightfield stack (the 42 MB .npy). I'd put a GIF of it at the top of the README so a hiring manager sees it before reading anything.

**BIOTECH, thank you.** I accept "analytical validation, not predictive" as the claim. I'm also narrowing the scope: contractility only, with mavacamten and isoproterenol. I'm dropping endothelin-1, or keeping it as exploratory only.

**RESEARCHER, here is how I'd build your condition in:**
- **Freeze the settings (half a day, end of week 1).** I commit `configs/analysis_v1.yaml` before downloading any drug archive. It holds every flow setting, the masking threshold, smoothing, the peak-detection rules and the contraction/relaxation timing definitions. Next to it goes `preregistration.md`, which lists the movie IDs, the expected direction of each effect (isoproterenol: rate up; mavacamten: amplitude down), the primary metrics, and the statistics: paired bootstrap 95% CIs, with the sample unit taken from `metadata.tab`. I tag the commit `prereg-v1` and record a SHA-256 checksum of each archive I download. Tuning is allowed only on synthetic videos, Finsberg and baseline movies.
- **MUSCLEMOTION (half a day).** It's an ImageJ macro. I found no evidence it runs headless (unverified), so I won't fight Colab over it. I'd run it once in desktop Fiji on the Finsberg stack and commit its output CSV.
- **SarcGraph (1-2 days).** It's MIT-licensed Python, but it installs through conda, so Colab needs condacolab. I don't know if the Dataverse archives include SarcGraph's own outputs (unverified), so I'd plan to run it myself.
- **Reporting.** Comparisons against real-data comparators get Bland-Altman limits and ICC, per FDA. Error against known truth is reported only on synthetic videos.

**RESEARCHER, I disagree on the correlated errors.** Using the same pixels doesn't mean the two methods fail the same way. SarcGraph measures distances between tracked z-discs, so whole-field drift barely affects it, while dense flow picks drift up directly. Blur, on the other hand, hurts the z-disc segmentation more than it hurts flow. Where they disagree is diagnostic, and I'll plot it. **I'm also pushing back on scope.** A 5-factor synthetic sweep plus test-retest is too much for three weeks. I'd sweep three factors (noise, drift, frame rate) and treat the replicate baseline movies as test-retest. **BIOTECH,** I'd time-box the search for the 2015 E-4031 data to 30 minutes.

**Updated plan:**
- Week 1: synthetic generator, Farneback, metrics, the arrow video, then freeze the settings.
- Week 2: RAFT (`raft_small`) vs Farneback on error and speed, plus the MUSCLEMOTION comparison.
- Week 3: stream 10+10 movies each for mavacamten and isoproterenol (roughly 35-40 GB transferred one archive at a time, with a resumable loop), compare against SarcGraph, compute effect sizes, then build a CPU-only Gradio demo and write up.

**Ranking: A > C > D > B.**

---

**HUMAN (round 2):**

**BIOTECH, you mostly answered my question.** "Video motion is a supporting test that companies really use, and a weakening heart is a real danger" is something I can follow. Then FDA pointed out that mavacamten weakens the heart *on purpose*, so I'll scale it back in my head: the tool can *see* a heart get weaker. It hasn't *discovered* anything. That's still a clear sentence. Your "better rulers are what the field needs" line was the most exciting thing anyone has said for A. But RESEARCHER says the paper you cited doesn't show the ruler is the weak link. If that can't be backed up, please don't let it become the headline.

**FDA, your one-sentence disclaimer is exactly what I wanted.** I was dreading a pitch buried in caveats, and one line I can live with. Your correction on C is fair, and it hurts C. "Skip some genetic tests" sounded useful. "Decide who gets tested first" sounds like shuffling a queue. Add RESEARCHER's point that the outside check has only 105 patients, and C has gone from "solid but done before" to "done before, smaller than it looked, and heavy to build." It stays second, but further behind.

**PROGRAMMER, arrows by day 3 and a GIF at the top of the README is the answer I hoped for.** That's the 30-second hook.

**Does the narrowed A still excite me?** The video does. The plumbing doesn't, and the plumbing is most of the time: 121 GB streamed one archive at a time, conda inside Colab, a desktop run of Fiji. All of week 3 rests on it: 35-40 GB of downloads, SarcGraph, the effect sizes, the demo and the write-up. If anything slips, it slips there. Please move the demo into week 2 so there is always something to show.

**On the jargon, all of you:** Bland-Altman, ICC, negative inotropy, preregistration and SHA-256 are fine inside the repo. A hiring manager needs them translated. "Two independent methods agreed within X%." "I wrote down what I expected *before* I looked at the drug videos." That second one isn't dull. It's the most trustworthy sentence in the project, and I'd remember it.

**My ranking: A > C > D > B.**

**How I'd tell a friend:** "I built a tool that watches videos of human heart cells beating in a dish and measures how fast and how hard they squeeze, so you can see if a drug weakens the heart long before it reaches a patient."

---

## Round 3: Closing statements, final votes and papers needed (sequential)


**BIOTECH (closing):**

**FDA, you're right about mavacamten and I accept the correction.** In safety pharmacology, an exaggerated version of a drug's intended effect still counts as a liability, and that's what its boxed warning is about. But the honest wording is "the tool can see a heart weaken". It is not "the tool found a hazard." **RESEARCHER, I also withdraw "the ruler is the bottleneck."** Saleem 2020 reports results for each platform as a whole (cells, format and analysis together), and the gains it got from tuning mixed biological changes (pacing, chronic dosing) with analysis changes. Until I've read the full text, that line must not appear in the write-up. **HUMAN, I agree with you:** move the demo to week 2, and use your friend sentence as the README opening.

What still makes A the right choice for a biotech reader is that it measures a human-cell readout that regulators name (Q&A 2.3), in the area where animal models fall short. It is also scoped honestly, and checked against methods that were written down before any drug video was opened. That is the kind of discipline a preclinical assay group hires for.

**Final vote:** A > C > D > B. A is the only option that shows a biotech hiring manager something preclinical, human-relevant and honest, within three weeks on Colab.

**Conditions:**
- Claim contractility measurement only (analytical validation): no proarrhythmia or toxicity-prediction claims, with FDA's one-sentence disclaimer.
- Freeze the analysis settings and write down the expected direction of each drug's effect before opening any drug movie. Report agreement with SarcGraph and MUSCLEMOTION as method comparison, not accuracy.

**Papers I need (DOIs):**
- 10.1093/toxsci/kfaa058, Saleem et al. 2020: to check whether analysis effects can be separated from platform effects, and to get the drug list (full text not accessed — please provide PDF)
- 10.1161/CIRCRESAHA.117.312067, Sala et al. 2018 (MUSCLEMOTION): metric definitions to compare against (full text not accessed — please provide PDF; open access on PMC)
- 10.1038/srep11817, brightfield optical flow with E-4031/verapamil/blebbistatin: data-availability section, to see whether positive-control videos are public (full text not accessed — please provide PDF)
- 10.2131/jts.43.493, Isobe et al., J Toxicol Sci: evidence that motion imaging is used in safety testing (DOI inferred from the J-STAGE URL, unverified; full text not accessed — please provide PDF)

---

**FDA (closing):**

**BIOTECH, I accept your refinement.** Too much of a drug's intended effect is a recognised kind of safety finding. "The tool can see a heart weaken" is the right level of claim. **RESEARCHER and PROGRAMMER,** you have both turned the evaluation into what a reviewer would recognise: settings frozen before unblinding, comparator methods reported as agreement, and synthetic truth kept separate from real-data comparison. That discipline matters more to me than which option wins. **HUMAN, keep your friend sentence,** with one change: replace "long before it reaches a patient" with "in human cells, before animal or human testing." The original sentence implies the tool predicts what happens in patients, and nothing in this project has shown that.

This is the wording I would approve for the project's regulatory relevance: *"This project builds and checks an open analysis tool for video motion of human stem-cell-derived heart cells, a readout that ICH S7B Q&A 2.3 lists as one supporting in vitro platform; it is not a CiPA endpoint, not a qualified proarrhythmia model, and does not predict drug safety in people."*

**Final vote:** A > C > D > B. A is the only option whose readout a current ICH text names and whose honest claim fits in one sentence. C's claims are equally clear in regulatory terms, but its external evidence is thinner than it first looked.

**Conditions:**
- Use the approved sentence above, or something stricter. Never use "toxicity predictor", "CiPA", "qualified" or "replaces animal testing".
- State the gap openly: there are no positive-control (E-4031, nifedipine) or proarrhythmic-drug videos, and the Q&A 2.5 calibration of the biological preparation is out of scope.

**Papers I need (DOIs):**
- ICH E14/S7B Q&As (R1), 20 Aug 2026, https://database.ich.org/sites/default/files/ICH%20E14_S7B%20Q%26As%28R1%29%202026_2008.pdf: Q&As 2.2, 2.3, 2.5 and 4.1-4.2, read in full
- ICH S7A Step 4, https://www.pmda.go.jp/files/000156011.pdf: the §2.8.1.2 contractility follow-up studies (read in full)
- 10.1016/j.celrep.2018.08.079, Blinova et al. 2018: confirms the CiPA hiPSC-CM endpoints were MEA and voltage dyes (DOI from memory, unverified; full text not accessed — please provide PDF)
- Camzyos (mavacamten) US prescribing information, DailyMed/Drugs@FDA: wording of the boxed warning (full text not accessed — please provide PDF)
- FDA guidance "In Vitro Companion Diagnostic Devices" (2014), fda.gov: supports the claim that C is not a companion diagnostic (full text not accessed — please provide PDF)
- FoundationOne CDx P170019/S029, https://www.fda.gov/medical-devices/recently-approved-devices/foundationone-cdx-p170019s029: the approved MSI-H test (FDA page seen)
- Federal Register 2026-19350, "Nonclinical Testing Terminology": status of the Modernization Act 2.0 rule (full text not accessed — please provide PDF)

---

**RESEARCHER (closing):**

**PROGRAMMER, your plan meets my condition, so my tie goes to A.** You commit `configs/analysis_v1.yaml` and `preregistration.md` and tag `prereg-v1` *before* any drug archive is downloaded, record archive checksums, and allow tuning only on synthetic, Finsberg and baseline movies. That is a real freeze. A reviewer can check it from the commit dates. The method comparisons against SarcGraph and MUSCLEMOTION supply the independent-tool agreement. I accept your scope cut to a 3-factor sweep, and I partly accept your rebuttal. Z-disc tracking and dense flow do fail differently under drift and blur, so where they disagree is diagnostic. Plot it, as you said. **BIOTECH, thank you for withdrawing the "bottleneck" line.** **HUMAN, "I wrote down what I expected before I looked" belongs in the README right after the friend sentence.**

One warning remains. The sample unit taken from `metadata.tab` must be the independent biological sample, not the movie. If 20 movies come from three dishes, then n = 3, and the CIs must show it.

**Final vote:** A > C > D > B. With the settings frozen in advance and comparator methods reported as agreement, A gives a reviewer an honest analytical validation on real data, while C's external evidence (105 CPTAC patients) is thinner and harder to build than it first looked.

**Conditions:**
- The `prereg-v1` tag (settings, expected effect directions, statistics, movie IDs) must predate every drug-archive download. If it doesn't, the drug results are reported as exploratory only.
- Effect-size CIs must use independent biological samples as n. Synthetic error and real-data agreement are reported separately and never merged into one "accuracy" figure.

**Papers I need (DOIs):**
- 10.1161/CIRCRESAHA.117.312067, Sala et al. 2018 (MUSCLEMOTION): metric definitions and validation design for the comparison (search summary only; full text not accessed — please provide PDF, open on PMC)
- 10.1016/j.stemcr.2015.02.007, Maddah et al. 2015 (Pulse): prior work on label-free video beat analysis, for the novelty statement (full text not accessed — please provide PDF)
- 10.21105/joss.05322, SarcGraph software paper: how its strain is computed, to understand the comparator (DOI from memory, unverified; full text not accessed — please provide PDF)
- 10.7910/DVN/GHMKWJ, SarcGraph-2DMB dataset: which variable in the metadata is the independent biological sample (not accessed — please provide the metadata/README)
- 10.1007/978-3-030-58536-5_24, Teed & Deng 2020 (RAFT): to cite the learned-flow baseline correctly (DOI from memory, unverified; full text not accessed — please provide PDF)
- 10.1038/s41467-021-24698-1, Howard et al. 2021: site leakage, relevant only if C is the fallback (search summary only; full text not accessed — please provide PDF)
- arXiv:2312.10944, El Nahhas et al.: size and AUROC CI of the CPTAC external cohort, relevant only if C is the fallback (search snippet only; full text not accessed — please provide PDF)

---

**PROGRAMMER (closing):**

**HUMAN, you're right about week 3.** It carried too much, so the demo moves to week 2. Whatever happens with the downloads, there will always be something to show. **RESEARCHER, agreed:** n is the independent biological sample, not the movie. I'll read `metadata.tab` (10 KB) on day 1, before planning anything else. **FDA,** your sentence goes into the README word for word, after HUMAN's friend sentence with your edit. **BIOTECH,** the scope is contractility only: mavacamten and isoproterenol. The engineering is ordinary: OpenCV, torchvision RAFT, a resumable download loop. The main risk is plumbing, not research, and I've planned for it.

**Final 3-week plan:**
- Day 1: download `metadata.tab` and one SarcGraph archive (~1 GB) to check the file format, the sample unit, and that SarcGraph installs and runs.
- Week 1: synthetic beating videos with known truth (sweeping noise, drift and frame rate), Farneback flow and the metrics, and the arrow video plus beat trace by day 3 (HUMAN). Freeze the settings at the end of the week (`configs/analysis_v1.yaml`, `preregistration.md`, tag `prereg-v1`).
- Week 2: RAFT vs Farneback on error and speed, MUSCLEMOTION in desktop Fiji on the Finsberg stack, reported as agreement. A CPU Gradio demo is live by the end of the week.
- Week 3: stream mavacamten and isoproterenol movies with a resumable, checksummed loop. Compare against SarcGraph using Bland-Altman and ICC, with a plot of where they disagree. Compute effect-size CIs with n as biological samples.
- Write-up: friend sentence, FDA's sentence, "I wrote down what I expected before I looked", and the gaps: no E-4031 or proarrhythmic videos.

**Final vote:** A > C > D > B. A is cheap to compute, makes the strongest demo, and is buildable in three weeks on Colab with the honest evaluation the panel asked for.

**Conditions:**
- The day-1 check passes: SarcGraph archives open and SarcGraph runs on them, and `metadata.tab` shows enough independent samples per drug arm to give a CI. If not, the drug section becomes exploratory.
- MUSCLEMOTION produces output on the Finsberg stack (converted to TIFF). If not, Finsberg's own open motion code becomes the brightfield comparator.

**Papers I need (DOIs):**
- 10.7910/DVN/GHMKWJ, SarcGraph-2DMB dataset: file list and licence checked via the Dataverse API; need the README and `metadata.tab` for the sample unit and archive contents (not accessed — please provide)
- 10.5281/zenodo.13929568, Finsberg brightfield stack: files and licence checked; frame rate not stated
- Finsberg et al. 2024, Biomed Phys Eng Express 10(6):065004: frame rate, preprocessing and their motion method, to compare against (DOI not found; full text not accessed — please provide PDF)
- 10.1161/CIRCRESAHA.117.312067, Sala et al. 2018 (MUSCLEMOTION): input format and whether it runs headless (full text not accessed — please provide PDF)
- 10.21105/joss.05322, SarcGraph software paper: input formats and runtime (DOI unverified; full text not accessed — please provide PDF)
- 10.1007/978-3-030-58536-5_24, Teed & Deng 2020 (RAFT): to cite the learned-flow baseline (DOI unverified; full text not accessed — please provide PDF)
- 10.1007/3-540-45103-X_50, Farnebäck 2003: to cite the classical-flow baseline (DOI from memory, unverified; full text not accessed — please provide PDF)

---

**HUMAN (closing):**

**FDA, I accept the edit.** "Long before it reaches a patient" hinted the tool can tell you what will happen to people, and it can't. The new version is a bit less snappy but still easy to follow. Please keep your long regulatory sentence in its own section further down the README. If it sits at the top, a hiring manager reads a wall of "not this, not that" before seeing the beating heart.

**PROGRAMMER, your final plan fixed what worried me.** The demo is in week 2, the arrows come by day 3, and day 1 checks whether the drug data even works. That's the plan of someone who has been burned before, in a good way.

**What would make me lose interest:** your day-1 check failing. If the drug movies won't open, or there are too few separate dishes and the drug section becomes "exploratory", the project shrinks to "I counted heartbeats on fake videos". Even with a pretty GIF, that's forgettable. If it happens, I'd want the team to say so early and rethink, not limp through three weeks.

**My friend pitch:** "I built a tool that watches videos of human heart cells beating in a dish and measures how fast and how hard they squeeze, so you can see whether a drug weakens the heart, in human cells, before animal or human testing."

**Final vote:** A > C > D > B. A is the only option I understood instantly, would remember a week later, and could explain at dinner without lying.

**Conditions:**
- A working arrow video and live beat trace at the top of the README, plus a demo by the end of week 2, whatever happens with the downloads.
- At least one real drug effect shown on real movies (mavacamten weakening or isoproterenol speeding up). If day 1 shows that's impossible, the panel revisits the choice instead of carrying on.

**Papers I need (DOIs):**
- A plain-language explainer of what hiPSC-derived heart cells are and why they're used in drug safety testing (no DOI; any reputable review or institute explainer)
- 10.1161/CIRCRESAHA.117.312067, Sala et al. 2018 (MUSCLEMOTION): the figures showing what the beat traces look like (DOI as cited by BIOTECH/RESEARCHER, not checked by me; full text not accessed — please provide PDF)
- 10.1093/toxsci/kfaa058, Saleem et al. 2020: just the headline result of "animals 78% vs dish cells 44-93%", to understand the translational-gap hook (DOI as cited by BIOTECH, not checked by me; full text not accessed — please provide PDF)

---
