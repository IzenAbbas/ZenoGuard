# ZenoGuard: Credit Card Fraud Detection

Machine learning pipeline for detecting fraudulent credit card transactions under extreme class imbalance.
Data Science Course Project (Project 10).

| Member | Reg. No. |
|---|---|
| Muhammad Ahmed | 23L-0733 |
| Izen Abbas | 23L-0748 |
| Rana Muhammad Abdullah | 23L-0805 |

> **Current status: Initial repository setup and exploratory analysis.**

## Problem statement

Fraud is a tiny fraction of card transactions (< 0.2%), so a model that labels everything "legitimate" is
over 99.8% accurate and completely useless. Errors are also asymmetric: missing a fraud (false negative)
costs money, while flagging a genuine purchase (false positive) annoys customers. The goal is to build
classifiers that catch as much fraud as possible while keeping false alarms low, evaluated with
imbalance-aware metrics (PR-AUC, recall, precision, F1/F2) instead of accuracy.
