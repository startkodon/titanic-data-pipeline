# Titanic Data Pipeline (Python + SQL + ML)

End-to-end data pipeline koji preuzima javni **Titanic** dataset, čisti i transformiše podatke u Pythonu (`pandas`), čuva ih u **SQLite** bazu, izvršava analitičke **SQL upite**, generiše grafikone i trenira model mašinskog učenja (**logistička regresija** u `scikit-learn`-u).

## Izvor podataka

Projekat koristi javni Titanic CSV dataset iz Seaborn repozitorijuma (`[https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv)`).

## Tehnologije

* **Python 3.11+** (`sqlite3` iz standardne biblioteke)
* **pandas** (`>=2.0`) — učitavanje, čišćenje i transformacija podataka
* **SQLite / SQL** — skladištenje tabela i analitički upiti
* **scikit-learn** (`>=1.4`) — preprocessing pipeline i `LogisticRegression` model
* **matplotlib** (`>=3.7`) — vizuelizacija rezultata i matrice konfuzije
* **joblib** (`>=1.3`) — čuvanje i učitavanje istreniranog modela

## Struktura projekta

```text
titanic_pipeline/
├── .gitignore
├── README.md
├── requirements.txt
├── sql/
│   └── analysis.sql
├── src/
│   ├── pipeline.py
│   └── predict.py
├── data/
└── outputs/
```

## Tok obrade podataka

1. **Extract** — preuzima sirovi dataset i čuva lokalnu kopiju u `data/titanic_raw.csv`. Pri sledećim pokretanjima učitava lokalni fajl; brisanjem tog fajla podaci se ponovo preuzimaju.
2. **Clean & Transform** — uklanja duplikate, izbacuje kolonu `deck` i redundantne kolone (`alive`, `class`, `who`, `adult_male`, `embark_town`, `alone`), standardizuje tekstualne kolone (`sex`, `embarked`), popunjava nedostajuće vrednosti za `embarked` (najčešća vrednost) i `fare` (medijana), validira dozvoljene opsege (`survived` u `{0, 1}`, `pclass` u `{1, 2, 3}`, `fare >= 0`, `age >= 0` ili `NULL`) i dodaje kolone `family_size`, `is_alone` i `age_group`. Nedostajuće vrednosti za `age` ostaju kao `NULL` u bazi da SQL prosek ne bi bio izmenjen.
3. **Load (SQLite)** — upisuje tabele `raw_titanic` i `clean_titanic` u `data/titanic.db`.
4. **SQL analiza** — izvršava upite iz `sql/analysis.sql` i snima rezultate u `outputs/sql_*.csv`.
5. **Vizuelizacija** — generiše grafikone stopa preživljavanja po klasi/polu i starosnoj grupi u `outputs/prezivljavanje_analiza.png`.
6. **ML model** — deli podatke na trening i test skup (`80/20`, `stratify=y`, `random_state=42`), primenjuje `ColumnTransformer` i `Pipeline` (`SimpleImputer(strategy="median")` i `StandardScaler` za numeričke kolone `age`, `sibsp`, `parch`, `fare`, `family_size`, `is_alone`; `SimpleImputer(strategy="most_frequent")` i `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` za kategorijske kolone `pclass`, `sex`, `embarked`), trenira `LogisticRegression(max_iter=1000)` i snima metrike, matricu konfuzije i model.

## SQL analiza

| Upit (`sql/analysis.sql`) | Izlazni fajl | Opis |
| :--- | :--- | :--- |
| `01_opsti_sazetak` | `outputs/sql_01_opsti_sazetak.csv` | Broj putnika, preživeli, stopa preživljavanja, prosečna cena karte i starost, broj zapisa bez podatka o godinama |
| `02_po_klasi_i_polu` | `outputs/sql_02_po_klasi_i_polu.csv` | Preživljavanje i prosečna cena karte po klasi i polu |
| `03_po_starosnoj_grupi` | `outputs/sql_03_po_starosnoj_grupi.csv` | Stopa preživljavanja i prosečna starost po starosnoj grupi |
| `04_po_luci_ukrcavanja` | `outputs/sql_04_po_luci_ukrcavanja.csv` | Broj putnika, stopa preživljavanja i prosečna cena karte po luci ukrcavanja |
| `05_uticaj_porodice` | `outputs/sql_05_uticaj_porodice.csv` | Stopa preživljavanja u odnosu na veličinu porodice (`sam_putnik`, `mala_porodica_2_4`, `velika_porodica_5_plus`) |

## Rezultati

![Analiza preživljavanja](outputs/prezivljavanje_analiza.png)

![Matrica konfuzije](outputs/matrica_konfuzije.png)

Evaluacione metrike modela (`train_rows`, `test_rows`, `accuracy`, `f1_score`, `roc_auc`) upisuju se u `outputs/metrics.json` prilikom pokretanja `src/pipeline.py`.

## Pokretanje projekta

### Windows (PowerShell)

```powershell
git clone https://github.com/startkodon/titanic-data-pipeline.git
cd titanic-data-pipeline
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\pipeline.py
.\.venv\Scripts\python.exe src\predict.py
```

### macOS / Linux

```bash
git clone https://github.com/startkodon/titanic-data-pipeline.git
cd titanic-data-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/pipeline.py
python src/predict.py
```

## Generisani izlazi

| Fajl | Sadržaj |
| :--- | :--- |
| `data/titanic_raw.csv` | Originalni javni Titanic dataset |
| `data/titanic_clean.csv` | Očišćeni dataset sa dodatim kolonama (`family_size`, `is_alone`, `age_group`) |
| `data/titanic.db` | SQLite baza sa tabelama `raw_titanic` i `clean_titanic` |
| `outputs/sql_*.csv` | Rezultati SQL upita iz `sql/analysis.sql` |
| `outputs/prezivljavanje_analiza.png` | Grafikoni stope preživljavanja po klasi/polu i starosnoj grupi |
| `outputs/matrica_konfuzije.png` | Matrica konfuzije ML modela na test skupu |
| `outputs/metrics.json` | Veličine skupova (`train_rows`, `test_rows`) i metrike (`accuracy`, `f1_score`, `roc_auc`) |
| `outputs/titanic_model.joblib` | Sačuvani model za predikciju pomoću `src/predict.py` |


## Rezultati modela

| Metrika | Vrednost (test skup) |
| :--- | :--- |
| Train redova | 627 |
| Test redova | 157 |
| Accuracy | 8344 |
| F1 score | 0.8 |
| ROC-AUC | 0.8885 |

## Moguća proširenja

* Poređenje `LogisticRegression` sa drugim modelima (npr. `RandomForestClassifier`) i automatski izbor boljeg modela.
* Automatski testovi kvaliteta podataka (*data quality checks*) i logovanje u fajl.
* Interaktivna Jupyter Notebook (`.ipynb`) verzija analize.