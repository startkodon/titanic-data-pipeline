-- 01_opsti_sazetak
SELECT
    COUNT(*) AS broj_putnika,
    SUM(survived) AS broj_prezivelih,
    ROUND(AVG(survived) * 100.0, 2) AS stopa_prezivljavanja_pct,
    ROUND(AVG(fare), 2) AS prosecna_cena_karte,
    ROUND(AVG(age), 2) AS prosecna_starost,
    SUM(CASE WHEN age IS NULL THEN 1 ELSE 0 END) AS bez_podatka_o_godinama
FROM clean_titanic;

-- 02_po_klasi_i_polu
SELECT
    pclass,
    sex,
    COUNT(*) AS broj_putnika,
    SUM(survived) AS preziveli,
    ROUND(AVG(survived) * 100.0, 2) AS stopa_prezivljavanja_pct,
    ROUND(AVG(fare), 2) AS prosecna_karta
FROM clean_titanic
GROUP BY pclass, sex
ORDER BY pclass, sex;

-- 03_po_starosnoj_grupi
SELECT
    age_group,
    COUNT(*) AS broj_putnika,
    ROUND(AVG(survived) * 100.0, 2) AS stopa_prezivljavanja_pct,
    ROUND(AVG(age), 1) AS prosecna_starost
FROM clean_titanic
GROUP BY age_group
ORDER BY
    CASE age_group
        WHEN 'dete_0_17' THEN 1
        WHEN 'odrasli_18_59' THEN 2
        WHEN 'stariji_60_plus' THEN 3
        ELSE 4
    END;

-- 04_po_luci_ukrcavanja
SELECT
    embarked,
    COUNT(*) AS broj_putnika,
    ROUND(AVG(survived) * 100.0, 2) AS stopa_prezivljavanja_pct,
    ROUND(AVG(fare), 2) AS prosecna_karta
FROM clean_titanic
GROUP BY embarked
ORDER BY broj_putnika DESC;

-- 05_uticaj_porodice
WITH family_buckets AS (
    SELECT
        survived,
        CASE
            WHEN family_size = 1 THEN 'sam_putnik'
            WHEN family_size BETWEEN 2 AND 4 THEN 'mala_porodica_2_4'
            ELSE 'velika_porodica_5_plus'
        END AS kategorija_porodice
    FROM clean_titanic
)
SELECT
    kategorija_porodice,
    COUNT(*) AS broj_putnika,
    ROUND(AVG(survived) * 100.0, 2) AS stopa_prezivljavanja_pct
FROM family_buckets
GROUP BY kategorija_porodice
ORDER BY stopa_prezivljavanja_pct DESC;