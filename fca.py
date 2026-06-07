import pandas as pd
import numpy as np

# Wczytanie danych oraz przedstawienie pierwszych 10 wyników
df = pd.read_csv("diabetes.csv")
print(df.head(10))

# Sprawdzenie liczby wierszy i kolumn
print("Liczba wierszy:", df.shape[0])
print("Liczba kolumn:", df.shape[1])

# Sprawdzenie nazw kolumn
print("Nazwy kolumn:", df.columns)

# Sprawdzenie czy każdy wiersz spełnia warunek, że pacjentki miały 21 lat lub więcej
print("Wszystkie pacjentki mają 21 lat lub więcej:", (df['Age'] >= 21).all())

# Sprawdzenie wartości 0 w atrybutach, dla których takie wartości są uznane za nierealistyczne
columns_with_unrealistic_zeros = [
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
]

print((df[columns_with_unrealistic_zeros] == 0).sum())

# Zamiana 0 na wartość NaN
df[columns_with_unrealistic_zeros] = df[columns_with_unrealistic_zeros].replace(0, np.nan)

# Sprawdzenie czy 0 zostało zastępione na NaN dla wybranych kolumn
print(df.isnull().sum())

# Uzupełnienie braków medianą
for column in columns_with_unrealistic_zeros:
    df[column] = df[column].fillna(df[column].median())

print(df.isnull().sum())

# Wygląd wiersza przed skalowaniem pojęciowym
pd.set_option('display.float_format', '{:.0f}'.format)
pd.set_option('display.max_columns', None)
print(df.iloc[[0]])

# Utworzenie kolumn binarnych dla nowych kategorii i ich zakresów (conceptual scaling)

# Pregnancies
df['Pregnancies_low'] = df['Pregnancies'] < 3
df['Pregnancies_high'] = df['Pregnancies'] > 3

# Glucose
df['Glucose_low'] = df['Glucose'] < 70
df['Glucose_normal'] = (df['Glucose'] >= 70) & (df['Glucose'] <= 140)
df['Glucose_high'] = df['Glucose'] > 140

# BloodPressure
df['BloodPressure_low'] = df['BloodPressure'] < 80
df['BloodPressure_normal'] = (df['BloodPressure'] >= 80) & (df['BloodPressure'] <= 120)
df['BloodPressure_high'] = df['BloodPressure'] > 120

# SkinThickness
df['SkinThickness_low'] = df['SkinThickness'] < 20
df['SkinThickness_high'] = df['SkinThickness'] >= 20

# Insulin
df['Insulin_low'] = df['Insulin'] < 100
df['Insulin_high'] = df['Insulin'] >= 100

# BMI
df['BMI_normal'] = df['BMI'] < 25
df['BMI_overweight'] = (df['BMI'] >= 25) & (df['BMI'] <= 30)
df['BMI_obese'] = df['BMI'] > 30

# Age
df['Age_young'] = df['Age'] < 30
df['Age_middle'] = (df['Age'] >= 30) & (df['Age'] <= 50)
df['Age_old'] = df['Age'] > 50

# Outcome
df['Outcome_positive'] = df['Outcome'] == 1
df['Outcome_negative'] = df['Outcome'] == 0

# Utworzenie osobnego dataframe z nowymi kolumnami binarnymi
binary_columns = [
    'Pregnancies_low', 'Pregnancies_high',
    'Glucose_low', 'Glucose_normal', 'Glucose_high',
    'BloodPressure_low', 'BloodPressure_normal', 'BloodPressure_high',
    'SkinThickness_low', 'SkinThickness_high',
    'Insulin_low', 'Insulin_high',
    'BMI_normal', 'BMI_overweight', 'BMI_obese',
    'Age_young', 'Age_middle', 'Age_old',
    'Outcome_positive', 'Outcome_negative'
]

scaled_df = df[binary_columns]

# Zamiana True/ False na X i pole puste (konieczny format dla programu Lattice Miner)
lattice_df = scaled_df.replace({True: "X", False: ""})
print(lattice_df.head(10))

# Dodanie nazw obiektów (pacjentek)
lattice_df.index = [f"P{i + 1}" for i in range(len(lattice_df))]

# Zapisanie do pliku CSV dla Lattice Miner
lattice_df.to_csv("scaled_diabetes_context.csv", sep=';')

# Przekształcenie pliku CSV do formatu SLF (konieczny format dla programu Lattice Miner)
def save_slf(df_binary, filename):
    objects = [f"P{i + 1}" for i in range(len(df_binary))]
    attributes = list(df_binary.columns)

    with open(filename, "w", encoding="utf-8") as f:
        f.write("[Lattice]\n")
        f.write(str(len(objects)) + "\n")
        f.write(str(len(attributes)) + "\n")

        f.write("[Objects]\n")
        for obj in objects:
            f.write(obj + "\n")

        f.write("[Attributes]\n")
        for attr in attributes:
            f.write(attr + "\n")

        f.write("[relation]\n")
        for _, row in df_binary.iterrows():
            line = " ".join("1" if bool(value) else "0" for value in row)
            f.write(line + "\n")


save_slf(scaled_df, "scaled_diabetes_context.slf")

# Lista 10 obiektów (pacjentek) do wygenerowania czytelnego grafu
small_df = scaled_df.head(10)
save_slf(small_df, "small_diabetes_context.slf")

small_df_2 = scaled_df.iloc[10:20]
save_slf(small_df_2, "small_2_diabetes_context.slf")

medium_df = scaled_df.head(100)
save_slf(medium_df, "medium_diabetes_context.slf")
