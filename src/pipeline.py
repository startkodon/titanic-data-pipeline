from contextlib import closing
from pathlib import Path
import json
import sqlite3

import joblib
import matplotlib

matplotlib.use("Agg")  # Radi pouzdano i bez grafičkog okruženja
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
RAW_CSV_PATH = DATA_DIR / "titanic_raw.csv"
CLEAN_CSV_PATH = DATA_DIR / "titanic_clean.csv"
DB_PATH = DATA_DIR / "titanic.db"
SQL_PATH = BASE_DIR / "sql" / "analysis.sql"
MODEL_PATH = OUTPUT_DIR / "titanic_model.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"


def age_to_group(age: float) -> str:
    if pd.isna(age):
        return "nepoznato"
    if age < 18:
        return "dete_0_17"
    if age < 60:
        return "odrasli_18_59"
    return "stariji_60_plus"


def extract_data() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_CSV_PATH.exists():
        print(f"[1/6] Učitavam lokalnu kopiju sirovih podataka: {RAW_CSV_PATH}")
        return pd.read_csv(RAW_CSV_PATH)

    print(f"[1/6] Preuzimam javni dataset sa: {DATA_URL}")
    df = pd.read_csv(DATA_URL)
    df.to_csv(RAW_CSV_PATH, index=False)
    return df


def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    print("\n[2/6] Čišćenje i transformacija podataka...")
    df = df_raw.copy()
    df.columns = [col.strip().lower() for col in df.columns]

    print(f"  - Početni oblik: {df.shape[0]} redova x {df.shape[1]} kolona")
    missing_before = df.isna().sum()
    print("  - Nedostajuće vrednosti po koloni:")
    print(missing_before[missing_before > 0].to_string())

    duplicates = int(df.duplicated().sum())
    print(f"  - Pronađeno duplikata: {duplicates}")
    df = df.drop_duplicates()

    # Uklanjanje kolone deck (većina vrednosti nedostaje) i redundantnih kolona
    cols_to_drop = [
        "deck",
        "alive",
        "class",
        "who",
        "adult_male",
        "embark_town",
        "alone",
    ]
    df = df.drop(columns=cols_to_drop, errors="ignore")

    # Standardizacija tekstualnih vrednosti
    df["sex"] = df["sex"].str.strip().str.lower()
    df["embarked"] = df["embarked"].str.strip().str.lower()

    # Popunjavanje nedostajućih vrednosti za embarked (najčešća vrednost) i fare (medijana)
    embarked_mode = df["embarked"].mode().iloc[0]
    df["embarked"] = df["embarked"].fillna(embarked_mode)
    df["fare"] = df["fare"].fillna(df["fare"].median())

    # Validacija dozvoljenih opsega
    df = df[
        df["survived"].isin([0, 1])
        & df["pclass"].isin([1, 2, 3])
        & (df["fare"] >= 0)
        & (df["age"].isna() | (df["age"] >= 0))
    ].copy()

    int_cols = ["survived", "pclass", "sibsp", "parch"]
    for col in int_cols:
        df[col] = df[col].astype(int)

    # Kreiranje novih karakteristika (feature engineering)
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)
    df["age_group"] = df["age"].apply(age_to_group)

    final_cols = [
        "survived",
        "pclass",
        "sex",
        "age",
        "sibsp",
        "parch",
        "fare",
        "embarked",
        "family_size",
        "is_alone",
        "age_group",
    ]
    df = df[final_cols].reset_index(drop=True)
    df.to_csv(CLEAN_CSV_PATH, index=False)

    print(f"  - Očišćeni oblik: {df.shape[0]} redova x {df.shape[1]} kolona")
    print(f"  - Sačuvano u: {CLEAN_CSV_PATH}")
    return df


def load_to_sqlite(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    print(f"\n[3/6] Upisivanje tabela u SQLite bazu: {DB_PATH}")
    with closing(sqlite3.connect(DB_PATH)) as conn:
        df_raw.to_sql("raw_titanic", conn, if_exists="replace", index=False)
        df_clean.to_sql("clean_titanic", conn, if_exists="replace", index=False)
    print("  - Tabele 'raw_titanic' i 'clean_titanic' su uspešno sačuvane.")


def load_sql_queries(sql_path: Path) -> list[tuple[str, str]]:
    content = sql_path.read_text(encoding="utf-8")
    queries: list[tuple[str, str]] = []
    for block in content.split(";"):
        title: str | None = None
        sql_lines: list[str] = []
        for line in block.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("--"):
                if title is None:
                    title = stripped.lstrip("-").strip()
                continue
            sql_lines.append(line)
        query = "\n".join(sql_lines).strip()
        if query:
            queries.append((title or f"upit_{len(queries) + 1}", query))
    return queries


def run_sql_analysis() -> dict[str, pd.DataFrame]:
    print(f"\n[4/6] Izvršavanje SQL analize iz: {SQL_PATH}")
    queries = load_sql_queries(SQL_PATH)
    results: dict[str, pd.DataFrame] = {}

    with closing(sqlite3.connect(DB_PATH)) as conn:
        for title, query in queries:
            result_df = pd.read_sql_query(query, conn)
            results[title] = result_df

            out_csv = OUTPUT_DIR / f"sql_{title}.csv"
            result_df.to_csv(out_csv, index=False)

            print(f"\n--- {title} ---")
            print(result_df.to_string(index=False))

    return results


def create_charts(sql_results: dict[str, pd.DataFrame]) -> None:
    print("\n[5/6] Generisanje grafikona...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    df_class_sex = sql_results["02_po_klasi_i_polu"]
    pivot = df_class_sex.pivot(
        index="pclass",
        columns="sex",
        values="stopa_prezivljavanja_pct",
    )
    pivot.plot(kind="bar", ax=axes[0], color=["#e07a5f", "#3d405b"])
    axes[0].set_title("Stopa preživljavanja po klasi i polu")
    axes[0].set_xlabel("Klasa putnika")
    axes[0].set_ylabel("Stopa preživljavanja (%)")
    axes[0].set_ylim(0, 105)
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="Pol")

    df_age = sql_results["03_po_starosnoj_grupi"]
    axes[1].bar(
        df_age["age_group"],
        df_age["stopa_prezivljavanja_pct"],
        color="#457b9d",
    )
    axes[1].set_title("Stopa preživljavanja po starosnoj grupi")
    axes[1].set_xlabel("Starosna grupa")
    axes[1].set_ylabel("Stopa preživljavanja (%)")
    axes[1].set_ylim(0, 105)
    axes[1].tick_params(axis="x", rotation=15)

    fig.tight_layout()
    chart_path = OUTPUT_DIR / "prezivljavanje_analiza.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(f"  - Grafikon sačuvan u: {chart_path}")


def train_and_evaluate_model() -> None:
    print("\n[6/6] Treniranje ML modela (LogisticRegression)...")
    query = """
        SELECT
            survived, pclass, sex, age, sibsp, parch,
            fare, embarked, family_size, is_alone
        FROM clean_titanic
    """
    with closing(sqlite3.connect(DB_PATH)) as conn:
        df = pd.read_sql_query(query, conn)

    target = "survived"
    feature_cols = [
        "pclass",
        "sex",
        "age",
        "sibsp",
        "parch",
        "fare",
        "embarked",
        "family_size",
        "is_alone",
    ]
    num_features = ["age", "sibsp", "parch", "fare", "family_size", "is_alone"]
    cat_features = ["pclass", "sex", "embarked"]

    X = df[feature_cols]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
    }

    print(f"  - Accuracy: {metrics['accuracy']:.4f}")
    print(f"  - F1 score: {metrics['f1_score']:.4f}")
    print(f"  - ROC-AUC:  {metrics['roc_auc']:.4f}")
    print("\nIzveštaj klasifikacije:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Nije preživeo", "Preživeo"],
        )
    )

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Nije preživeo", "Preživeo"],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matrica konfuzije (test skup)")
    fig.tight_layout()
    cm_path = OUTPUT_DIR / "matrica_konfuzije.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    joblib.dump(model, MODEL_PATH)

    print(f"  - Matrica konfuzije sačuvana u: {cm_path}")
    print(f"  - Metrike sačuvane u: {METRICS_PATH}")
    print(f"  - Model sačuvan u: {MODEL_PATH}")


def main() -> None:
    df_raw = extract_data()
    df_clean = clean_data(df_raw)
    load_to_sqlite(df_raw, df_clean)
    sql_results = run_sql_analysis()
    create_charts(sql_results)
    train_and_evaluate_model()
    print("\nPipeline je uspešno završen.")


if __name__ == "__main__":
    main()