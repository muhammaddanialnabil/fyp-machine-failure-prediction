# Viva preparation: Machine Failure Prediction Using a Tuned Random Forest and Model Averaging for Automated Predictive Maintenance

Answer each one in your own words, using the proposal and the code. The short answers below are
there so you can check yourself. The full title defence (word-by-word, rejected titles, 16 panel
questions) is in the Title Defence doc.

All numbers: AI4I 2020, failure class, mean +- SD over 5 stratified test splits unless stated.

1. **Why this title?** Three parts = three objectives. *Machine Failure Prediction* = the task (O1),
   *Using a Tuned Random Forest* = the method and contribution (O2), *for Automated Predictive
   Maintenance* = the application (O3). No claim of real-time, IoT hardware or a new algorithm.
2. **Why "tuned" and not "modified"?** The RF algorithm itself (Gini splits, bootstrap sampling, averaging) is unchanged, so "modified" would overclaim. Three measured tuning steps on top of a standard RF: feature engineering
   (+0.180 F1), grid-search tuning with 5-fold CV (+0.007), decision threshold chosen on validation (+0.005).
   F1 0.688 +- 0.076 -> 0.885 +- 0.021.
3. **Why Random Forest and not the others?** Ten methods on identical data: RF F1 0.729 (best), gradient
   boosting 0.724 (tied; slightly higher PR-AUC), neural network 0.698 and 14x slower to train, SVM 0.616,
   KNN 0.551, logistic regression 0.506, k-means 0.226, Isolation Forest 0.144. RF chosen: best mean F1,
   no scaling, fewer interacting settings, matches [1] and [3].
4. **Why not a hybrid?** Tested: SMOTE + RF 0.793, k-means + RF 0.868, class weights 0.815. None beats 0.885.
5. **Why not accuracy?** 96.6 % of records are normal, so "never fail" is 96.6 % accurate and useless.
   Use precision, recall, F1 and PR-AUC [5]. ROC-AUC barely separates the models (0.975 vs 0.989);
   PR-AUC does (0.771 vs 0.923, seed 42).
6. **What are the engineered features?** Power = torque x 2*pi*speed/60, temperature difference =
   process - air, strain = tool wear x torque. Three of the four most important inputs.
7. **What is leakage and where is it blocked?** The five mode flags only exist after the failure.
   `features.assert_no_leakage` blocks them. With them as inputs F1 = 0.983, which is meaningless.
8. **Why three sets and five splits?** Train fits, validation picks the threshold, test is used once.
   One test set has only 68 failures, so one split is noisy (seed 42 F1 0.906, 95 % CI 0.847 to 0.956).
9. **Why can't it catch tool-wear failures?** The dataset fails or replaces the tool at a random time in
   200 to 240 min of wear, and random failures are 0.1 % chance whatever the inputs. Recall: power 98.9 %,
   overstrain 98.9 %, heat 92.4 %, tool wear 2.2 %. The app opens a planned tool-change order at 195 min
   instead, which avoids all 46 tool-wear failures in the data if the new tool does not fail.
10. **How does the automation work?** Validate -> compute features -> probability p -> NORMAL (p < 0.5t),
    WARNING (0.5t <= p < t), CRITICAL (p >= t: simulated stop + work order) -> log. t = 0.510 for the deployed average (0.543 for the forest alone).
11. **How do you know the app equals the offline model?** Replay of 2,000 records: 100 % same alert levels,
    max probability difference 0. All 57 CRITICAL alerts of the average were real (forest alone: 58 of 60).
12. **What did the replication of Su and Tseng [1] show?** Their protocol (SMOTE + weights) gives F1
    0.728 +- 0.026 (they report 0.722). Without SMOTE and weights the same features give 0.878.
13. **Limits?** Synthetic data, one dataset, simulated stop and work orders, replayed (not live) stream.
14. **Is the data good enough, and why not retrain on more of it?** No missing or duplicate rows, and the heat, power and
    overstrain labels match the documented rules in all 10,000 rows. Retraining on 8,000 records instead of 6,000 changes F1 by
    +0.005 over 20 splits (p = 0.62), so more data alone does not explain any gain.
15. **The documented rules reach F1 0.919, so why use machine learning?** The rules are known only because the dataset is
    synthetic. The Random Forest learned nearly the same boundaries from the records alone (0.891 on the same splits), which is
    what is needed on a real machine where nobody has the rules.
16. **Why average three models if Random Forest was already the choice?** The three tree models make slightly different mistakes, so
    averaging their probabilities cancels part of them. F1 on 20 new splits rose from 0.875 to 0.897 (better on 15, worse on 3) and
    false alarms halved (1.8 to 0.9 per 2,000 records). The tuned Random Forest stays the core: its inputs, data and settings are reused.
17. **Is that gain proven?** No. p = 0.24 after correcting for splits that share records and for two candidates. On the main split the
    average catches one failure fewer (57 against 58) but gives no false alarm (0 against 2). On MetroPT-3 it detects the same four leaks
    with more false alarms (1.11 against 0.52 per week). Say "small and consistent on AI4I 2020, not proven".

Be ready to run live: `python -m fyp_pdm.train_modified_rf`, `python -m fyp_pdm.replay --average` and
`streamlit run app/streamlit_app.py`.
