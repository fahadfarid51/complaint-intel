"""Tiny SYNTHETIC fixture for demo mode and tests only.

These rows are hand-written placeholders in the style of CFPB complaints, attributed to fictional companies.
They are not real complaints and are never used for any reported result. Real results use the CFPB archive.
"""

from __future__ import annotations

import pandas as pd

_ROWS = [
    ("Credit reporting", "Incorrect information on your report", "Demo Bureau", "Closed with explanation",
     "My credit report shows a late payment from XXXX that I never made. I disputed it and the bureau still reports it."),
    ("Credit reporting", "Incorrect information on your report", "Demo Bureau", "Closed with non-monetary relief",
     "An account that is not mine appears on my credit report. I have never opened this account and want it removed under the Fair Credit Reporting Act."),
    ("Credit reporting", "Improper use of your report", "Demo Bureau", "Closed with explanation",
     "A company pulled my credit report without my permission. I never applied for anything with them."),
    ("Credit reporting", "Problem with a company's investigation", "Demo Bureau", "Closed with non-monetary relief",
     "I sent a dispute with documents 45 days ago and the credit bureau never investigated or replied to my dispute."),
    ("Credit card", "Problem with a purchase shown on your statement", "Demo Card Co", "Closed with monetary relief",
     "I was charged twice for the same purchase of $450 on my credit card. The merchant refunded once but the card company keeps the second charge."),
    ("Credit card", "Fees or interest", "Demo Card Co", "Closed with monetary relief",
     "My credit card charged a late fee of $40 even though my payment posted on the due date. I want the fee refunded."),
    ("Credit card", "Problem with a purchase shown on your statement", "Demo Card Co", "Closed with explanation",
     "I disputed a charge for an item never delivered. The card issuer denied my dispute without explanation under fair credit billing."),
    ("Credit card", "Getting a credit card", "Demo Card Co", "Closed with explanation",
     "My credit card application was denied and I did not receive an adverse action notice explaining why."),
    ("Debt collection", "Attempts to collect debt not owed", "Demo Collections", "Closed with explanation",
     "A debt collector keeps calling about a debt I do not owe. I asked for validation and they never sent it, violating the FDCPA."),
    ("Debt collection", "Communication tactics", "Demo Collections", "Closed with non-monetary relief",
     "The collection agency calls me at work several times a day after I told them to stop. They threatened to sue me."),
    ("Debt collection", "Written notification about debt", "Demo Collections", "Closed with explanation",
     "I never received any written notice about this collection debt before it appeared on my report."),
    ("Debt collection", "Attempts to collect debt not owed", "Demo Collections", "Closed with monetary relief",
     "The collector garnished my wages for a medical debt that was already paid by insurance. I need the money returned."),
    ("Checking or savings account", "Managing an account", "Demo Bank", "Closed with monetary relief",
     "My bank charged three overdraft fees of $35 in one day on transactions that were authorized when I had money."),
    ("Checking or savings account", "Closing an account", "Demo Bank", "Closed with explanation",
     "The bank closed my checking account without notice and is holding my $2,300 balance. I cannot pay rent."),
    ("Checking or savings account", "Problem with a lender or other company charging your account", "Demo Bank", "Closed with monetary relief",
     "Someone made unauthorized electronic transfers from my savings account. Under Regulation E the bank must investigate but they refused."),
    ("Checking or savings account", "Opening an account", "Demo Bank", "Closed with explanation",
     "I tried to open a checking account and was refused because of a report I have never seen."),
    ("Mortgage", "Trouble during payment process", "Demo Mortgage", "Closed with explanation",
     "My mortgage servicer did not apply my monthly payment and now reports me as late. They lost my payment."),
    ("Mortgage", "Struggling to pay mortgage", "Demo Mortgage", "Closed with non-monetary relief",
     "I applied for a loan modification months ago and the servicer keeps asking for the same documents while foreclosure continues."),
    ("Mortgage", "Trouble during payment process", "Demo Mortgage", "Closed with monetary relief",
     "The escrow account was miscalculated and my mortgage payment went up by $400. They overcharged escrow."),
    ("Mortgage", "Applying for a mortgage or refinancing an existing mortgage", "Demo Mortgage", "Closed with explanation",
     "The lender changed my closing costs at the last minute without explanation under RESPA."),
]


def demo_frame() -> pd.DataFrame:
    rows = []
    for i, (product, issue, company, resp, text) in enumerate(_ROWS):
        rows.append({
            "complaint_id": f"DEMO-{i:04d}",
            "date_received": pd.Timestamp("2025-01-01") + pd.Timedelta(days=17 * i),
            "product": product, "issue": issue, "company": company, "company_response": resp,
            "timely_response": "Yes", "submitted_via": "Web", "state": "NA",
            "narrative": text, "label": product,
        })
    return pd.DataFrame(rows)
