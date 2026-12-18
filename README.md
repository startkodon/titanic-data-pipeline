# Titanic Data Pipeline (Python + SQL + ML)

Jednostavan *end-to-end* data pipeline koji preuzima javni **Titanic** dataset, čisti i transformiše podatke u Pythonu (`pandas`), čuva ih u **SQLite** bazu, izvršava analitičke **SQL upite**, generiše grafikone i trenira osnovni model mašinskog učenja (**logistička regresija** u `scikit-learn`-u).

## Izvor podataka

Projekat koristi javni Titanic CSV dataset iz Seaborn repozitorijuma (`https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv`), koji sadrži **891 red** i **15 kolona** (sa nedostajućim vrednostima u kolonama `deck`: 688, `age`: 177, `embarked`: 2 i `embark_town`: 2).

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
│   └── analysis.sql        # Analitički SQL upiti nad tabelom clean_titanic
├── src/
│   ├── pipeline.py         # Glavni ETL + SQL + grafikoni + ML skript
│   └── predict.py          # Testiranje sačuvanog modela na novim primerima
├── data/                   # Generiše se automatski (CSV fajlovi i titanic.db)
└── outputs/                # Generiše se automatski (SQL CSV, grafikoni, metrike, model)
```

## Šta pipeline radi (6 koraka)

1. **Extract** — preuzima sirovi dataset i čuva lokalnu kopiju (`data/titanic_raw.csv`). Pri sledećim pokretanjima koristi lokalni fajl; brisanjem tog fajla podaci se ponovo preuzimaju.
2. **Clean & Transform** — uklanja duplikate, izbacuje kolonu `deck` i redundantne kolone (`alive`, `class`, `who`, `adult_male`, `embark_town`, `alone`), standardizuje tekstualne kolone (`sex`, `embarked`), popunjava nedostajuće vrednosti za `embarked` (najčešća vrednost) i `fare` (medijana), validira opsege i dodaje kolone `family_size`, `is_alone` i `age_group`. Nedostajuće vrednosti za `age` namerno ostaju kao `NULL` u bazi da SQL prosek ne bi bio iskrivljen.
3. **Load (SQLite)** — upisuje tabele `raw_titanic` i `clean_titanic` u `data/titanic.db`.
4. **SQL analiza** — izvršava 5 upita iz `sql/analysis.sql` (`01_opsti_sazetak`, `02_po_klasi_i_polu`, `03_po_starosnoj_grupi`, `04_po_luci_ukrcavanja`, `05_uticaj_porodice`) i snima rezultate kao `outputs/sql_*.csv`.
5. **Vizuelizacija** — pravi grafikone stopa preživljavanja po klasi/polu i starosnoj grupi (`outputs/prezivljavanje_analiza.png`).
6. **ML model** — deli podatke na trening i test skup (80/20, `stratify=y`, `random_state=42`), primenjuje `ColumnTransformer` + `Pipeline` (`SimpleImputer` i `StandardScaler` za numeričke, `SimpleImputer` i `OneHotEncoder` za kategorijske kolone) kako bi se sprečilo curenje podataka (*data leakage*), trenira `LogisticRegression`, i čuva metrike (`outputs/metrics.json`), matricu konfuzije (`outputs/matrica_konfuzije.png`) i model (`outputs/titanic_model.joblib`).

## Kako pokrenuti projekat

### Windows (PowerShell)

```powershell
git clone [https://github.com/TVOJ_USERNAME/titanic-data-pipeline.git](https://github.com/TVOJ_USERNAME/titanic-data-pipeline.git)
cd titanic-data-pipeline
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\pipeline.py
.\.venv\Scripts\python.exe src\predict.py
```

*(Pozivanje preko `.\.venv\Scripts\python.exe` radi pouzdano i kada PowerShell blokira `Activate.ps1`.)*

### macOS / Linux

```bash
git clone [https://github.com/TVOJ_USERNAME/titanic-data-pipeline.git](https://github.com/TVOJ_USERNAME/titanic-data-pipeline.git)
cd titanic-data-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/pipeline.py
python src/predict.py
```

## Generisani izlazi

* `data/titanic_raw.csv` i `data/titanic_clean.csv` — sirovi i očišćeni podaci
* `data/titanic.db` — SQLite baza sa tabelama `raw_titanic` i `clean_titanic`
* `outputs/sql_*.csv` — rezultati svakog upita iz `sql/analysis.sql`
* `outputs/prezivljavanje_analiza.png` — pregled stopa preživljavanja po klasi/polu i godinama
* `outputs/matrica_konfuzije.png` — matrica konfuzije na test skupu
* `outputs/metrics.json` — evaluacione metrike modela
* `outputs/titanic_model.joblib` — istrenirani ML model za `src/predict.py`

## Rezultati modela

Popuni vrednosti iz svog fajla `outputs/metrics.json` nakon pokretanja:

| Metrika | Vrednost (test skup) |
| :--- | :--- |
| Train redova | `<train_rows>` |
| Test redova | `<test_rows>` |
| Accuracy | `<accuracy>` |
| F1 score | `<f1_score>` |
| ROC-AUC | `<roc_auc>` |

## Moguća proširenja

* Poređenje `LogisticRegression` sa drugim modelima (npr. `RandomForestClassifier`) i automatski izbor boljeg modela.
* Automatski testovi kvaliteta podataka (*data quality checks*) i logovanje u fajl.
* Interaktivna Jupyter Notebook (`.ipynb`) verzija analize.