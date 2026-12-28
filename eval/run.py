import unicodedata
from app.answer import answer, NO_ANSWER
from app.ingest import db, ingest, COLLECTION

GOLD = [
    ("Who founded TechNova AI, and in which year?", ["Rahul Sharma", "Priya Verma", "2021"]),
    ("What is the monthly subscription price of NovaAnalytics?", ["4,999"]),
    ("How many employees are in Data Science?", ["20"]),
    ("What is the monthly stipend for technical interns?", ["15,000"]),
    ("What is the CEO's favourite food?", None),  # no-answer case
]

if db.collection_exists(COLLECTION):
    db.delete_collection(COLLECTION)
ingest(open("eval/technova.txt", encoding="utf-8").read(), title="technova")

rows, passed = [], 0
for question, expected in GOLD:
    out = answer(question)
    text = unicodedata.normalize("NFKC", out["answer"])
    if expected is None:
        ok = NO_ANSWER in text
    else:
        ok = all(e in text for e in expected) and "[1]" in text
    passed += ok
    rows.append(f"| {question} | {', '.join(expected or ['No answer'])} | {'Pass' if ok else 'Fail'} |")
    print("PASS" if ok else "FAIL", question, "->", text)

report = ("## Evaluation\n\n| Question | Expected | Result |\n|---|---|---|\n"
          + "\n".join(rows)
          + f"\n\nSuccess rate: {passed}/{len(GOLD)}. The set is small and uses one short "
            "document, so it checks the pipeline rather than measuring retrieval precision or recall.\n")
readme = open("README.md", encoding="utf-8").read().split("## Evaluation")[0]
open("README.md", "w", encoding="utf-8").write(readme + report)
print(f"{passed}/{len(GOLD)} passed")
