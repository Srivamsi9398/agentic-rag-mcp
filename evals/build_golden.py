"""Build the golden set. Gold answers come from reference SQL run on Chinook and from SQuAD labels."""
import json
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SQL = [
    ("How many artists are in the store's catalog?", "SELECT COUNT(*) FROM Artist"),
    ("Which artist has the most tracks?",
     "SELECT ar.Name FROM Track t JOIN Album al USING(AlbumId) JOIN Artist ar USING(ArtistId) GROUP BY ar.ArtistId ORDER BY COUNT(*) DESC LIMIT 1"),
    ("Which genre has the most tracks?",
     "SELECT g.Name FROM Track t JOIN Genre g USING(GenreId) GROUP BY g.GenreId ORDER BY COUNT(*) DESC LIMIT 1"),
    ("Which country's customers spent the most in total?",
     "SELECT BillingCountry FROM Invoice GROUP BY BillingCountry ORDER BY SUM(Total) DESC LIMIT 1"),
    ("What is the total revenue across all invoices, rounded to 2 decimals?", "SELECT ROUND(SUM(Total),2) FROM Invoice"),
    ("Which customer (first and last name) has the highest total spend?",
     "SELECT c.FirstName||' '||c.LastName FROM Invoice i JOIN Customer c USING(CustomerId) GROUP BY c.CustomerId ORDER BY SUM(i.Total) DESC LIMIT 1"),
    ("How many tracks are longer than 10 minutes?", "SELECT COUNT(*) FROM Track WHERE Milliseconds > 600000"),
    ("Which sales support agent (employee name) has the most customers?",
     "SELECT e.FirstName||' '||e.LastName FROM Customer c JOIN Employee e ON c.SupportRepId=e.EmployeeId GROUP BY e.EmployeeId ORDER BY COUNT(*) DESC LIMIT 1"),
    ("Which media type is used by the most tracks?",
     "SELECT m.Name FROM Track t JOIN MediaType m USING(MediaTypeId) GROUP BY m.MediaTypeId ORDER BY COUNT(*) DESC LIMIT 1"),
    ("In which year was invoice revenue highest?",
     "SELECT strftime('%Y',InvoiceDate) FROM Invoice GROUP BY 1 ORDER BY SUM(Total) DESC LIMIT 1"),
    ("Which album has the most tracks?",
     "SELECT al.Title FROM Track t JOIN Album al USING(AlbumId) GROUP BY al.AlbumId ORDER BY COUNT(*) DESC LIMIT 1"),
    ("How many customers are based in Brazil?", "SELECT COUNT(*) FROM Customer WHERE Country='Brazil'"),
]


def main():
    con = sqlite3.connect(ROOT / "data/chinook.sqlite")
    rows = [{"id": f"sql-{i:02d}", "type": "database", "question": q, "gold": [str(con.execute(s).fetchone()[0])],
             "reference_sql": s} for i, (q, s) in enumerate(SQL)]
    val = pd.read_parquet(ROOT / "data/squad_validation.parquet")
    # skip questions whose text or article title contains the answer, then one question per article, 12 articles
    val = val[[not any(a.lower() in (q + " " + t.replace("_", " ")).lower() for a in ans["text"])
               for q, ans, t in zip(val.question, val.answers, val.title)]]
    val = val.drop_duplicates("title").sample(12, random_state=3)
    # SQuAD questions assume you're reading the article, so name the article to make them self-contained
    rows += [{"id": f"doc-{i:02d}", "type": "documents",
              "question": f"About {r.title.replace('_', ' ')}: {r.question}",
              "gold": sorted(set(r.answers["text"].tolist()))} for i, r in enumerate(val.itertuples())]
    (ROOT / "evals/golden.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"{len(rows)} golden questions")


if __name__ == "__main__":
    main()
