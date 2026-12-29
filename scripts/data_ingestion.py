
import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()


def ingest_data():
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    csv_path = project_root / "data" / "MIMIC_IV_Trasncript.csv"
    schema_path = project_root / "src" / "database" / "schema.sql"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found at {csv_path}")

    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found at {schema_path}")

    db_user = os.getenv("DB_USER")
    db_password = os.getenv("DB_PASSWORD")
    db_host = os.getenv("DB_HOST")
    db_port = os.getenv("DB_PORT")
    db_name = os.getenv("DB_NAME")

    if not all([db_user, db_password, db_host, db_port, db_name]):
        raise ValueError("One or more database environment variables are missing.")

    db_url = (
        f"postgresql://{db_user}:{db_password}@"
        f"{db_host}:{db_port}/{db_name}"
    )

    engine = create_engine(db_url)

    print(f"Executing schema setup from: {schema_path}")

    with engine.begin() as conn:
        with open(schema_path, "r") as file:
            conn.execute(text(file.read()))

    print(f"Loading clinical data from: {csv_path}")

    df = pd.read_csv(csv_path)
    df = df.astype(object).where(pd.notnull(df), None)

    print(f"Ingesting {len(df)} records...")

    df.to_sql(
        "patient_encounters",
        engine,
        if_exists="append",
        index=False
    )

    print("Baseline legacy data ingestion complete.")

    engine.dispose()


if __name__ == "__main__":
    ingest_data()
