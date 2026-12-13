# Models and evaluation: what was built and why

This part answers one question: **can a computer guess from the EEG what a person was listening to, even for a person it has never seen?**

These are notes for the team, in plain words. They are not report text.

## The three guesses

| Problem | Guess | Pure luck |
|---|---|---|
| (a) | in-ear or bone conduction | 50% |
| (b) | in-ear: own-language, foreign-language or neutral music | 33% |
| (c) | the same three, with bone conduction | 33% |

## The steps

1. **Compare with rest.** Each feature is measured against the same person's resting EEG. People's signals differ a lot, and this removes much of that. It uses no labels. (The function is from task D6; here it is switched on inside `run_experiment`.)
2. **Hide one person.** Train on the others, test on the hidden one, and repeat until everyone has been hidden once. EEG can identify a person, so without this the model could recognise *who* it is instead of *what* they heard.
3. **Choose settings without the hidden person.** A second, inner split of the training people picks the settings ("nested" cross-validation).
4. **Scale, select, classify.** Put all features on the same scale, keep the most useful ones, then classify. All three are learned from the training people only.
5. **Score.** Accuracy, sensitivity, specificity and F1 for each hidden person, then the mean and spread across people.
6. **Two levels.** *Window:* each 4-second guess counts. *Recording:* all windows of a recording vote, and the majority wins.
7. **Luck check (permutation test).** Shuffle the labels of whole recordings within each person, rerun everything many times, and count how often the shuffled labels do as well as the real ones. That share is the p-value.

## The classifiers, and why each is here

We do not know in advance what shape the pattern has, so we try simple and flexible models and report **all** of them.

| Name | In plain words | Why it is here | Weak point |
|---|---|---|---|
| `logreg` (logistic regression) | adds up the features with weights and draws a straight boundary | the simple baseline; easy to explain | misses curved patterns |
| `lda` (linear discriminant analysis) | compares each class's average, allowing for how features vary together | widely used in EEG work; "shrinkage" helps when there are many features and few people | also straight boundaries |
| `svm` (support vector machine, RBF kernel) | draws a curved boundary with the widest possible gap | can find curved patterns | slow; harder to explain |
| `rf` (random forest) | many decision trees vote | handles features that only matter in combination | slow; less clear why it decides |
| `knn` (k nearest neighbours) | looks at the most similar windows and copies their answer | the simplest idea of all, with a very different logic from the others | suffers with many features, and "similar" may mean the same kind of person |

Gradient boosting was optional in the plan and is not included.

The settings each model tries are in `configs/default.yaml`. They were written before any real result, and should stay that way: changing them after seeing scores makes the scores look better than they are.

## How to run one experiment

```powershell
.\.venv\Scripts\python -m src.evaluate.experiment <features.parquet> --problem b --model knn
```

`--problem` is `a`, `b`, `c`, `control` or `drift`. `--model` is `logreg`, `lda`, `svm`, `rf` or `knn`. Results go to `results/`.

The permutation test is `permutation_test` in `src/evaluate/cv.py`. `notebooks/walkthrough.ipynb` shows it on fake data.

## Where the code is

| File | What is in it |
|---|---|
| `src/models/pipeline.py` | the five classifiers |
| `src/evaluate/cv.py` | hiding one person, and the permutation test |
| `src/evaluate/metrics.py` | scores and majority vote |
| `src/evaluate/experiment.py` | runs one experiment and saves the files |
| `tests/test_evaluate.py`, `tests/test_permutation.py` | checks, including that no person is in both train and test |

