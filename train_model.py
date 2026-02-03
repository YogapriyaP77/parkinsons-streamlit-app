import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import csv

# ---------- STEP 1: Read CSV manually ----------
rows = []

with open("parkinsons.csv", "r", encoding="utf-8", errors="ignore") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) > 5:   # ignore broken / empty lines
            rows.append(row)

# Convert to DataFrame
df = pd.DataFrame(rows)

# First row as header
df.columns = df.iloc[0]
df = df[1:]

print("Columns found:")
print(df.columns)

# ---------- STEP 2: Find target column ----------
possible_targets = ["status", "Status", "class", "Class", "diagnosis", "Diagnosis"]

target = None
for col in possible_targets:
    if col in df.columns:
        target = col
        break

if target is None:
    raise Exception("❌ Target column not found. Dataset is not suitable.")

print("Using target column:", target)

# ---------- STEP 3: Convert all data to numeric ----------
X = df.drop(columns=[target])
X = X.apply(pd.to_numeric, errors="coerce")

y = pd.to_numeric(df[target], errors="coerce")

# Drop rows with NaN
valid_idx = X.dropna().index
X = X.loc[valid_idx]
y = y.loc[valid_idx]

print("Final dataset shape:", X.shape)

# ---------- STEP 4: Train-test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------- STEP 5: Train SVM ----------
model = SVC(kernel="linear", max_iter=5000)
model.fit(X_train, y_train)

# ---------- STEP 6: Accuracy ----------
print("Training Accuracy:", accuracy_score(y_train, model.predict(X_train)))
print("Testing Accuracy:", accuracy_score(y_test, model.predict(X_test)))

# ---------- STEP 7: Save model ----------
pickle.dump(model, open("parkinsons_model.sav", "wb"))
print("✅ Model saved as parkinsons_model.sav")

