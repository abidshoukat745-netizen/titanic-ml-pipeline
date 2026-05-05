# preprocess.py
# All data cleaning and feature engineering in one clean function

import pandas as pd
pd.set_option('future.no_silent_downcasting', True)
import numpy as np

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch",
            "Fare", "Embarked", "FamilySize", "IsAlone",
            "Title", "AgeGroup", "FareBand"]

def preprocess(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # ── Handle missing values ──────────────────────────────
    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
    df["Fare"].fillna(df["Fare"].median(), inplace=True)

    if "Cabin" in df.columns:
        df.drop(columns=["Cabin"], inplace=True)

    # ── Feature engineering ────────────────────────────────
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"]    = (df["FamilySize"] == 1).astype(int)

    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")
    df["Title"] = df["Title"].replace(
        ["Dr","Rev","Col","Major","Mlle","Countess",
         "Ms","Lady","Jonkheer","Don","Dona","Capt","Sir"],
        "Rare"
    )

    # ── Encode categoricals ────────────────────────────────
    df["Sex"]      = df["Sex"].map({"male": 0, "female": 1})
    df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})
    df["Title"]    = df["Title"].map(
        {"Mr": 0, "Miss": 1, "Mrs": 2, "Master": 3, "Rare": 4}
    )

    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=[0, 1, 2, 3, 4]
    ).astype(int)

    df["FareBand"] = pd.cut(
        df["Fare"], bins=4, labels=[0, 1, 2, 3], duplicates="drop"
    ).astype(int)

    return df[FEATURES]