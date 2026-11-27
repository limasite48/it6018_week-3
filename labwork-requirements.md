# Labwork Week 03 - it6018 Global FinTech
* Topic: Applications of Machine Learning in Finance
* Objective: To develop a model that can be evaluated, explain the technical choices made, and identify the limitations involved in integrating the model into financial processes.
* Data protocols: do not infer labels from filenames; do not use data from subsequent time periods for training or hyperparameter selection; preserve original files; and document all preprocessing steps. This dataset is simulated and should not be used for actual financial decision-making.
* Request:
- - Train at least one supervised machine learning model. Establish a simple baseline for comparison; specify the features, target, encoding/normalization methods, and the rationale behind the choice of model.
- - Separate the training/validation/testing according to the instructions for each problem. All data learning operations (imputation, scaling, feature selection, threshold tuning) must fit the training set to avoid leakage.
- - Report the confusion matrix or appropriate regression index; do not just state accuracy. Explain the impact of false positives/false negatives in a business context.
- - Save the reproducible source code, the random seed, library versions, a table of results, and an appropriate plot. There is no requirement to use any specific library; Python/scikit-learn is recommended.
* Submission:
- - Report of 4-6 pages: Problem statement, Data description, Pipeline, Baseline and Model, Evaluation design, Results, Limitations, and Recommendations. Include source code and result tables as attachments.
- - The following components are required and will be used for grading: Data Reconstruction and Management; Model/Baseline Design; Evaluate the methodology correctly; Business/risk interpretation.

` There are three assignments A, B, and C. We are assigned to work on assignment B. `

## Task B - Detecting Fraudulent Transactions
* Content: Ranking transactions for investigation within an environment where fraud labels are rare. `fraud_label` serves as the target; source and destination accounts may be used for graph analysis, but they are not inherently labeled as fraudulent.
* Structure: The exercises are divided into 3 parts (pre-class/in-class/post-class).

### Pre-class: EDA and evaluation strategy
Based on `B_transactions_Pre_class.csv`, perform the following tasks:
1. Measure the fraud rate, the distribution of transaction amounts, risk scores, and other features; check for rare labels and potential data leakage. Explain why accuracy is an insufficient metric.
2. Establish a logistic regression baseline; propose an additional non-linear model. Describe how to address class imbalance (e.g., via class weighting or resampling within the training set), while ensuring the original prevalence ratio is maintained in the validation set.
3. Define the relative costs of missing fraud and generating false alarms; select a ranking metric (PR-AUC) as well as a metric for the chosen operating threshold.
4. Prepare a transaction workflow diagram → scoring → decision-making/investigation. Note the limitations of using account IDs as features.

### In-class: models, thresholds, and network signals
The instructor has provided `B_transactions_In_class.csv`. Combine the Pre-class and In-class files for development purposes; set aside one validation dataset, and do not access the Post-class file. Perform the following tasks:
1. Train at least two classifiers; compare PR-AUC, recall at a fixed investigation budget (e.g., the top 10% of alerts), and precision and recall at a suggested threshold.
2. Select a threshold based on a daily limit for the number of alerts. Report the confusion matrix, the review load resulting from false positives, and the estimated number of missed fraudulent cases.
3. Create at least two valid transaction features (e.g., log-transformed amount, velocity); perform an ablation study to determine which features impact performance. Do not include labels, future IDs, or any information that would constitute "look-ahead" bias in the input.
4. Construct a network summary from `src_account` to `dst_account`, including in-degree/out-degree, number of counterparties, and high-risk transaction flows. Evaluate the improvement in recall achieved by incorporating these network features, while noting that being a central node does not inherently imply illicit activity.
5. Propose SLAs for latency, handling of held transactions, responses from investigators, and audit logs.

### Post-class: testing for durability and antagonistic response
Once the model and threshold are locked, you will receive `B_transactions_Post_class.csv`. This serves as the final holdout set; do not re-select the threshold using this file. Perform the following tasks:
1. Evaluate PR-AUC, recall, precision, the number of alerts, and the deviation from validation results. Analyze performance across transaction segments (e.g., nighttime, new payees, transaction amounts), while avoiding causal conclusions.
2. Simulate drift by comparing feature distributions across different time periods; propose triggers for investigation/retraining and establish controls for updates.
3. Develop a procedure for handling complaints/corrections regarding customers who have been incorrectly blocked, including human review, escalation, and the logging of the specific policy or model version applied.