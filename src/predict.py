from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "outputs" / "titanic_model.joblib"


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model nije pronađen na putanji {MODEL_PATH}. Prvo pokreni src/pipeline.py."
        )

    model = joblib.load(MODEL_PATH)

    samples = pd.DataFrame(
        [
            {
                "pclass": 1,
                "sex": "female",
                "age": 28.0,
                "sibsp": 0,
                "parch": 0,
                "fare": 80.0,
                "embarked": "c",
                "family_size": 1,
                "is_alone": 1,
            },
            {
                "pclass": 3,
                "sex": "male",
                "age": 25.0,
                "sibsp": 0,
                "parch": 0,
                "fare": 7.9,
                "embarked": "s",
                "family_size": 1,
                "is_alone": 1,
            },
        ]
    )

    preds = model.predict(samples)
    probas = model.predict_proba(samples)[:, 1]

    for i, (pred, proba) in enumerate(zip(preds, probas), start=1):
        status = "Preživeo" if pred == 1 else "Nije preživeo"
        print(
            f"Putnik {i} ({samples.loc[i - 1, 'sex']}, {samples.loc[i - 1, 'pclass']}. klasa): "
            f"{status} (procenjena verovatnoća: {proba * 100:.1f}%)"
        )


if __name__ == "__main__":
    main()