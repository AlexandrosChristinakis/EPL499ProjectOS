# Challenge A: implementation brief for the team

Source: the supplied group-project specification, §§1–8 (stored locally at
`local-materials/assignment.pdf`). “Part A” is treated here as **Challenge A**,
the human-written vs. human-written and AI-polished task. The full team
submission must cover all three challenges. Section 4 also expects each member
to contribute substantively across all three; a Challenge-A-only personal
division should be checked with the team or instructor.

## Challenge A checklist

- Use only the provided splits: train 5,250 + 5,250; validation 1,125 + 1,125.
- Reproduce the raw-text baseline: `CountVectorizer(max_features=10000, min_df=5)`
  and `MultinomialNB(alpha=1.0)`, with other defaults. The handout lists about
  0.75 macro F1 for A as a reference, not a score measured by this workspace.
- Compare count BoW + Logistic Regression and TF-IDF + Logistic Regression using
  the same vocabulary settings, against each other and the baseline.
- Train Word2Vec on training text, use its vectors for document representations,
  fit Logistic Regression, and compare with the previous approaches.
- Design and explain at least ten engineered features, fit Logistic Regression,
  and use controlled comparisons to measure their contribution.
- Report a classification report and macro F1 for every evaluated model. Fit
  all learned preprocessing, representations and classifiers on train only.
- Give the team A's comparison table and error-analysis evidence. The official
  handout lists four numbered critical-thinking prompts in §5 but refers to
  six in §7; check whether any prompts are missing before final submission.

## Interfaces for merging team work

Each trained model includes its text preprocessing and feature extraction
and exposes `predict(texts)`: raw text in, one 0/1 label per input in input
order out. Do not mix label schemes between challenges. For the selected A
model, `predictions_A.csv` has exactly the header `id,label` and one prediction
for each test ID. IDs should be preserved as strings, in the order supplied.
Keep custom classes in importable Python files and keep the run instructions
up to date as the team integrates its work. No implementation of B or C
belongs in this workspace.

The final team ZIP must omit the supplied datasets. Group member names and
student IDs belong in the team deliverable as required by the handout; this
setup does not invent them or publish them. The competition is optional and
does not replace the required experiments. The handout prohibits pretrained
transformers or LLMs as classifiers.

The handout's final page limits AI use to concept explanations and help
debugging team-written code. Technical setup was assisted by Codex; do not
present it as a member's graded implementation. Retain the relevant chat for
the team's disclosure. The graded experiment code and analysis are still open.
