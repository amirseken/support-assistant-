import os

# Set these BEFORE app.main is imported, so no real key or real database is needed.
os.environ.setdefault("GROQ_API_KEY", "test-key-not-real")
os.environ["CHECKPOINT_DB"] = ":memory:"