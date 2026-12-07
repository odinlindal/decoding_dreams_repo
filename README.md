# Decoding Dreams
EE400 · Odin Lindal · University of Washington

How do themes in Izzy’s recorded dreams vary from adolescence to young adulthood? The unit of analysis is one report. Age tables use within-group denominators. Topic-model assignments and multi-label classifier flags measure different things.

## Getting started
Use Python 3.10 or later. Install the packages in requirements.txt, then run `python -m nltk.downloader stopwords`. Launch Jupyter in this directory. Place the project workbooks `preprocessed_data_with_age.xlsx`, `PreprocessedIzzysDreams.xlsx`, and `PreprocessedIzzysDreams_Clean.xlsx` beside the notebooks. These are project-specific snapshots derived from DreamBank’s Izzy series (https://dreambank.net/grid.cgi). A raw DreamBank export has different columns. The workbooks and raw journal text are excluded from this upload. MiniLM and ModernBERT require downloaded weights or a populated local model cache.

## Notebook order and inputs
1. **01_prepare** reads the intermediate NumbersRemoved column from preprocessed_data_with_age.xlsx and recreates the historical LDA tokenization using the project stopwords. It writes results/historical_lda_input.xlsx. The preserved NMF and transformer experiments instead read their respective archived workbook columns directly.
2. **02_kmeans** fits 13 clusters at seed 42 and reports per-cluster words, silhouettes and age percentages. The historical notebook referenced a TF-IDF matrix built outside the saved cells. This reconstruction uses explicit TF-IDF settings. Use reported_kmeans.txt for the original results, including the 0.0091 overall silhouette.
3. **03_lda** starts with the historical seven-topic fit. The separate paired experiment uses a fresh baseline and the same role mapping used for NMF. Compare topic IDs after inspecting words and examples. Its 4,292-report cohort has different eligibility rules from the historical fit.
4. **04_nmf** fits the eight-topic original and role-mapped models, then shows top words, age prevalence and assignment overlap. To recreate the original selection sweep run `python Milestone4_NMF_Analysis.py PreprocessedIzzysDreams.xlsx nmf_sweep.json`. The fixed-eight comparison avoids refitting 19 candidate models on every run.
5. **05_bertopic** embeds report_clean with all-MiniLM-L6-v2, computes topic terms from NoStopWords, sweeps minimum cluster size with min_samples=8 and selects size 60. The reported configuration gave 11 topics, 47.5% coverage and 0.414 silhouette on assigned documents. Package versions, hardware and embedding differences can affect reruns.
6. **06_zero_shot** scores five independent hypotheses on the manually labeled audit and all 4,263 eligible reports with ModernBERT. The 100 reports were sampled across four age brackets (25 each). The manual CSV holds the revised coding; initial_family.csv preserves the earlier definition. The notebook checks thresholds against revised human labels, reuses audit scores and checkpoints full-corpus inference. The report uses 0.50. audit_scores.csv and reported_zsc_prevalence.csv retain the historical scores and aggregated results for comparison.

## Interpreting the comparisons
The historical LDA analysis and the fresh role-mapping baseline are distinct fits. Compare original and mapped inputs within the paired experiment. BERTopic includes unassigned reports in the age denominator. ZSC permits multiple flags per report. Labels and row IDs refer to the local project workbook order.

## Source notebook consolidation
Milestone4 and Milestone4_LDA_perhaps supplied the project clustering and historical LDA code. LDA and NMF supplied the paired experiments. BERTopic_IzzysDreams supplied BERTopic and zero-shot classification. Generic LSA, BERTopic and kMeans course examples, unused dimensionality-reduction demos, redundant imports and installation logs were omitted.
