# deps.py
# FastAPI dependencies shared by all routes (currently: the database connection).
# It exists so routes get a fresh connection per request and tests can swap the database.

import os
from pathlib import Path

from db.database import DEFAULT_DB_PATH, get_connection


def get_db():
    """Open a database connection for one request and close it afterwards.

    Input: none (the path comes from HIRING_DB_PATH in the environment, else the default file).
    Output: yields a sqlite3 connection.
    """
    conn = get_connection(Path(os.environ.get("HIRING_DB_PATH", DEFAULT_DB_PATH)))
    try:
        yield conn
    finally:
        conn.close()
