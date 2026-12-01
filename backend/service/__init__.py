"""Database-free, S3-only litter analysis service (video + recording date -> four screenshots -> CSV -> S3).

    analysis.py   one video in a temporary directory -> entries of the 11-column store/day document
    documents.py  the daily document in S3: conditional read-merge-write, cumulative export
    app.py        FastAPI app: POST /api/v1/analyze, GET /api/v1/health, GET /api/v1/reports/complete.csv

Nothing here opens a database or keeps analysis files: the only permanent output is the CSV object in S3.
"""
