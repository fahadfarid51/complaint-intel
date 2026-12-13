# Error analysis (fine-tuned RoBERTa vs TF-IDF, full out-of-time test set)

## Do the two models fail on the same complaints?

| Metric | Value |
|---|---|
| test rows | 7312 |
| roberta accuracy | 0.820 |
| tfidf accuracy | 0.814 |
| roberta top2 accuracy | 0.925 |
| both wrong share of test | 0.126 |
| share of roberta errors tfidf also gets wrong | 0.698 |
| share of shared errors with same wrong label | 0.800 |
| only roberta wrong | 398 |
| only tfidf wrong | 444 |

## Most frequent confusions (RoBERTa)

| Official product | Predicted | Count | Share of errors |
|---|---|---|---|
| Checking or savings account | Money transfer, virtual currency, or money service | 139 | 10.6% |
| Credit card | Checking or savings account | 120 | 9.1% |
| Debt collection | Credit reporting or other personal consumer reports | 118 | 9.0% |
| Money transfer, virtual currency, or money service | Checking or savings account | 110 | 8.4% |
| Checking or savings account | Credit card | 87 | 6.6% |
| Credit card | Credit reporting or other personal consumer reports | 57 | 4.3% |
| Debt collection | Credit card | 51 | 3.9% |
| Credit card | Debt collection | 38 | 2.9% |
| Debt collection | Vehicle loan or lease | 37 | 2.8% |
| Checking or savings account | Prepaid card | 26 | 2.0% |

## Label consistency: nearest training complaint with cosine ≥ 0.9

| Group | n | Has near-duplicate in train | ...with the official label | ...with the model's label |
|---|---|---|---|---|
| Misclassified | 1317 | 1.2% | 31.2% | 68.8% |
| Correct (same-size sample) | 1317 | 2.4% | 100.0% | 100.0% |

## Per-product F1 (RoBERTa)

| Product | F1 | Precision | Recall | Test rows |
|---|---|---|---|---|
| Checking or savings account | 0.827 | 0.835 | 0.819 | 1742 |
| Credit card | 0.850 | 0.879 | 0.822 | 1645 |
| Credit reporting or other personal consumer reports | 0.628 | 0.492 | 0.868 | 258 |
| Debt collection | 0.881 | 0.927 | 0.839 | 1724 |
| Debt or credit management | 0.304 | 0.341 | 0.275 | 51 |
| Money transfer, virtual currency, or money service | 0.651 | 0.628 | 0.676 | 451 |
| Mortgage | 0.925 | 0.920 | 0.930 | 582 |
| Payday loan, title loan, personal loan, or advance loan | 0.637 | 0.583 | 0.701 | 201 |
| Prepaid card | 0.503 | 0.479 | 0.529 | 87 |
| Student loan | 0.820 | 0.763 | 0.885 | 131 |
| Vehicle loan or lease | 0.867 | 0.861 | 0.873 | 440 |

## Examples of the top confusions

Public CFPB narratives, de-identified by the CFPB (XXXX), first 300 characters. Copied from the 13 Dec 2026 run's
output; one of the six examples is omitted here for brevity.

- **Official:** Checking or savings account · **Predicted:** Money transfer, virtual currency, or money service · issue: Managing an account
  > XX/XX/year> - XX/XX/year> I fell victim to a sophisticated phishing and overpayment scam that started with a deceptive email. Someone impersonating a school official used a spoofed .edu address to lead me to a XXXX XXXX, where I entered my name, date of birth, and phone number. Shortly after, the sc…
- **Official:** Checking or savings account · **Predicted:** Money transfer, virtual currency, or money service · issue: Problem with a lender or other company charging your account
  > The CASH APP, company said it was safe to apply my bank account. Customer service in XXXX. I use the app to send funds to my family. My bank ( XXXX ) Texas transactions : XXXX ) XX/XX/XXXX Cash App * XXXX XXXX XXXX..... XXXX XXXX ) XX/XX/XXXX Cash App * XXXX XXXX XXXX....... XXXX XXXX ) XX/XX/XXXX C…
- **Official:** Credit card · **Predicted:** Checking or savings account · issue: Problem with a purchase shown on your statement
  > i have been trying to dispute a transaction from XX/XX/XXXX i have put {$5600.00} to someone for a purchase & i havent received anything. i was scammed my money was taken from me it is now XX/XX/XXXX and i still do not have my money back. i want my money back i have no idea what investigation yall d…
- **Official:** Debt collection · **Predicted:** Credit reporting or other personal consumer reports · issue: Attempts to collect debt not owed
  > This response is legally insufficient and appears to violate the Fair Credit Reporting Act ( FCRA ), including but not limited to 15 U.S.C. 1681e ( b ) and 1681i. Equifax provided nothing more than a conclusory statement claiming the account was verified without producing any competent evidence show…
- **Official:** Debt collection · **Predicted:** Credit reporting or other personal consumer reports · issue: Attempts to collect debt not owed
  > I was a victim of identity theft. They tried to file taxes in my name, file for unemployment, get credit cards and auto loans. XXXX XXXX XXXX # XXXX Can u plz remove this from my credit report I was part of the equifax data breach…
