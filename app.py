import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# 1. LOAD DATASET
# -----------------------------
df = pd.read_csv("data/customer_support_tickets.csv")   # <-- change your file name here

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nDATA INFO:")
print(df.info())

print("\nSTATISTICS:")
print(df.describe())


# -----------------------------
# 2. EXPLORATORY DATA ANALYSIS
# -----------------------------

# Top 10 ticket issues
print("\nTOP 10 COMMON ISSUES:")
print(df["Ticket Subject"].value_counts().head(10))

# Convert purchase date to datetime
df["Date of Purchase"] = pd.to_datetime(df["Date of Purchase"])

# Monthly ticket trend
df["YearMonth"] = df["Date of Purchase"].dt.to_period("M")
trend = df.groupby("YearMonth").size()

plt.figure(figsize=(10, 5))
trend.plot(kind="line", marker="o")
plt.title("Ticket Trends Over Time")
plt.xlabel("Year-Month")
plt.ylabel("Number of Tickets")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Customer satisfaction distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Customer Satisfaction Rating"], bins=5, kde=True)
plt.title("Customer Satisfaction Rating Distribution")
plt.show()


# -----------------------------
# 3. PREPROCESSING
# -----------------------------

df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Remove missing target rating
df = df.dropna(subset=["Customer Satisfaction Rating"])

# Encode categorical columns
label_encoders = {}
for col in df.select_dtypes(include="object").columns:
    label_encoders[col] = LabelEncoder()
    df[col] = label_encoders[col].fit_transform(df[col].astype(str))


# -----------------------------
# 4. TRAIN / TEST SPLIT
# -----------------------------
X = df.drop("Customer Satisfaction Rating", axis=1)
y = df["Customer Satisfaction Rating"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


# -----------------------------
# 5. SCALING
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# -----------------------------
# 6. MODEL TRAINING
# -----------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


# -----------------------------
# 7. PREDICTION + RESULTS
# -----------------------------
y_pred = model.predict(X_test)

print("\nMODEL ACCURACY:", accuracy_score(y_test, y_pred))
print("\nCLASSIFICATION REPORT:\n", classification_report(y_test, y_pred))
print("\nCONFUSION MATRIX:\n", confusion_matrix(y_test, y_pred))


# -----------------------------
# 8. FEATURE IMPORTANCE
# -----------------------------
plt.figure(figsize=(8, 5))
importances = pd.Series(model.feature_importances_, index=X.columns)
importances.nlargest(10).plot(kind="barh")
plt.title("Top 10 Important Features")
plt.show()