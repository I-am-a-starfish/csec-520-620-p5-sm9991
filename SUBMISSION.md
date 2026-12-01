# Submission Manifest — Project 5 (bonus): SVMs for intrusion detection

Fill this in before submitting. The grading agent reads it first.

## Student
- Name (RIT ID):

## Course level
- [*] 520 (undergraduate)
- [ ] 620 (graduate)

## Dataset
- UNSW-NB15, official partition from the course Drive ZIP
  (`UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`)
- Training subsample size and seed (from `config.yaml`):

## How to reproduce
```bash
make setup
# put the two CSVs in data/ (see data/README.md)
make reproduce
```
Runtime on your machine (the RBF grid search is the slow part):
Anything non-default the grader must know:

## Choices
- Chosen C for the linear SVM, and how you chose it (training-only evidence): C=10 is the best choice based on the f1 score of 0.9548169222957452. 
- Best (C, gamma) for the RBF SVM (cross-validation F1): C=100 and gamma = 0.01 is the best choice based on the cv_f1 score 0.9572671787917464
- Chosen nu for the one-class SVM, and why: best choice is nu=0.1 because for every attack category, it has the highest detection rate

## Claimed results (must match `results/metrics.json`)
| Model | Precision | Recall | F1 | FPR |
|---|---|---|---|---|
| Linear SVM | 0.7516481668348469 | 0.9859039971763875 | 0.8529849606840217 | 0.3991081081081081 |
| RBF SVM | 0.7596676686142727 | 0.9923674225712521 | 0.8605643232902918 | 0.38464864864864867 |
| One-class SVM | 0.7286364854004822 | 0.36001058854672197 | 0.4819134799940942 | 0.16427027027027027 |

## Deployment recommendation (one sentence)
RBF SVM is the best model to use based on the precision, recall, F!, and FPR scores
## AI-use acknowledgment
Per the syllabus policy, briefly note any substantive use of AI assistants.
Used CoPilot to diagnose and help fix any errors that showed up when running the code
