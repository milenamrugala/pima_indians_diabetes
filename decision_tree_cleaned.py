import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("diabetes.csv")

columns_with_unrealistic_zeros = [
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
]

df[columns_with_unrealistic_zeros] = df[columns_with_unrealistic_zeros].replace(0, np.nan)

for column in columns_with_unrealistic_zeros:
    df[column] = df[column].fillna(df[column].median())

# Dane wejściowe z wyjątkiem kolumny Outcome
X = df.drop('Outcome', axis=1)

# Zmienna decyzyjna, infromacja: 0 brak cukrzycy, 1 cukrzyca
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Utworzenie modelu drzewa decyzyjnego
model = DecisionTreeClassifier(random_state=42)

# Trenowanie modelu
model.fit(X_train, y_train)

# Predykcja dla danych testowych
y_pred = model.predict(X_test)

# Obliczenie dokładności modelu
accuracy = accuracy_score(y_test, y_pred)
print("Dokładność:", accuracy)

# Szczegółowy raport klasyfikacji
print(classification_report(y_test, y_pred))
