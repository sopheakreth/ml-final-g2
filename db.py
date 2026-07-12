"""SQLite database for the Cambodia crop yield dataset.

Builds a local database from the FAOSTAT CSV so the Streamlit demo can
pull its crop list (and other parameters) from a database instead of
the raw file.
"""

import sqlite3

import pandas as pd

from main import DATA_PATH, load_data

DB_PATH = "crop_yield.db"
TABLE_NAME = "crop_yield"


def build_database(csv_path: str = DATA_PATH, db_path: str = DB_PATH) -> None:
    df = load_data(csv_path)
    conn = sqlite3.connect(db_path)
    df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
    conn.close()


def get_crop_list(db_path: str = DB_PATH) -> list[str]:
    conn = sqlite3.connect(db_path)
    crops = pd.read_sql(f"SELECT DISTINCT Item FROM {TABLE_NAME} ORDER BY Item", conn)["Item"].tolist()
    conn.close()
    return crops


if __name__ == "__main__":
    build_database()
    print(f"Built database at {DB_PATH} with {len(get_crop_list())} crops")
