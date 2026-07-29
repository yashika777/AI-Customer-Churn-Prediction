import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


print("=" * 60)
print(" AI-POWERED CUSTOMER CHURN PREDICTION SYSTEM ")
print("=" * 60)

try:
    df = pd.read_csv("dataset.csv")
    print("\n✅ Dataset Loaded Successfully!\n")
except FileNotFoundError:
    print("❌ dataset.csv not found.")
    exit()



df.drop("customerID", axis=1, inplace=True)


df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")


df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())


df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})


encoders = {}

for column in df.columns:
    if df[column].dtype == "object":
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        encoders[column] = le

print("✅ Data Preprocessing Completed Successfully!")



X = df.drop("Churn", axis=1)

y = df["Churn"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data :", X_train.shape)
print("Testing Data  :", X_test.shape)



model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

print("\n✅ Model Trained Successfully!")



y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy")

print(f"{accuracy*100:.2f}%")

print("\nClassification Report")

print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")

print(confusion_matrix(y_test, y_pred))

print("\n" + "=" * 60)
print("TOP IMPORTANT FEATURES")
print("=" * 60)

feature_importance = model.feature_importances_

feature_names = X.columns

indices = np.argsort(feature_importance)[::-1]

for i in range(len(feature_names)):
    print(
        f"{i+1}. {feature_names[indices[i]]} : {feature_importance[indices[i]]:.4f}"
    )
plt.figure(figsize=(10,6))

plt.bar(feature_names[indices], feature_importance[indices])

plt.xticks(rotation=90)

plt.title("Feature Importance")

plt.xlabel("Features")

plt.ylabel("Importance Score")

plt.tight_layout()
# ================================
# BUSINESS DASHBOARD
# ================================

print("\n" + "=" * 60)
print("BUSINESS DASHBOARD")
print("=" * 60)

total_customers = len(df)

churn_customers = df["Churn"].sum()

retained_customers = total_customers - churn_customers

churn_rate = (churn_customers / total_customers) * 100

average_monthly = df["MonthlyCharges"].mean()

average_tenure = df["tenure"].mean()

print(f"Total Customers        : {total_customers}")
print(f"Customers Retained     : {retained_customers}")
print(f"Customers Churned      : {churn_customers}")
print(f"Churn Rate             : {churn_rate:.2f}%")
print(f"Average Monthly Charge : ₹{average_monthly:.2f}")
print(f"Average Tenure         : {average_tenure:.2f} months")

plt.show()
print("\n" + "=" * 60)
print("CUSTOMER CHURN SEGMENTATION")
print("=" * 60)

for i in range(10):

    probability = y_prob[i]

    if probability >= 0.75:
        risk = "HIGH RISK"

    elif probability >= 0.40:
        risk = "MEDIUM RISK"

    else:
        risk = "LOW RISK"

    print(
        f"Customer {i+1}: "
        f"{probability*100:.2f}% "
        f"-> {risk}"
    )

print("\n" + "="*60)
print("CUSTOMER CHURN PREDICTION")
print("="*60)
gender = input("Gender (Male/Female): ").strip().title()
senior = input("Senior Citizen (Yes/No): ").strip().title()
partner = input("Partner (Yes/No): ").strip().title()
dependents = input("Dependents (Yes/No): ").strip().title()
tenure = int(input("Tenure (Months): "))
phone = input("Phone Service (Yes/No): ").strip().title()
internet = input("Internet Service (DSL/Fiber optic/No): ")
multiple = input("Multiple Lines (Yes/No/No phone service): ").strip().title()
online_security = input("Online Security (Yes/No/No internet service): ").strip().title()
online_backup = input("Online Backup (Yes/No/No internet service): ").strip().title()
device = input("Device Protection (Yes/No/No internet service): ").strip().title()
tech = input("Tech Support (Yes/No/No internet service): ").strip().title()
tv = input("Streaming TV (Yes/No/No internet service): ").strip().title()
movies = input("Streaming Movies (Yes/No/No internet service): ").strip().title()
contract = input("Contract (Month-to-month/One year/Two year): ")
paperless = input("Paperless Billing (Yes/No): ").strip().title()
payment = input(
    "Payment Method (Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic)): "
)
monthly = float(input("Monthly Charges: ₹"))
total = float(input("Total Charges: ₹"))
gender = encoders["gender"].transform([gender])[0]
partner = encoders["Partner"].transform([partner])[0]
dependents = encoders["Dependents"].transform([dependents])[0]
phone = encoders["PhoneService"].transform([phone])[0]
internet = encoders["InternetService"].transform([internet])[0]
multiple = encoders["MultipleLines"].transform([multiple])[0]
online_security = encoders["OnlineSecurity"].transform([online_security])[0]
online_backup = encoders["OnlineBackup"].transform([online_backup])[0]
device = encoders["DeviceProtection"].transform([device])[0]
tech = encoders["TechSupport"].transform([tech])[0]
tv = encoders["StreamingTV"].transform([tv])[0]
movies = encoders["StreamingMovies"].transform([movies])[0]
contract = encoders["Contract"].transform([contract])[0]
paperless = encoders["PaperlessBilling"].transform([paperless])[0]
payment = encoders["PaymentMethod"].transform([payment])[0]
senior = 1 if senior.lower() == "yes" else 0

new_customer = [[
    gender,
    senior,
    partner,
    dependents,
    tenure,
    phone,
    multiple,
    internet,
    online_security,
    online_backup,
    device,
    tech,
    tv,
    movies,
    contract,
    paperless,
    payment,
    monthly,
    total
]]

prediction = model.predict(new_customer)[0]
probability = model.predict_proba(new_customer)[0][1]

print("\n" + "="*60)
print("RESULT")
print("="*60)

print(f"Churn Probability : {probability*100:.2f}%")

if probability >= 0.75:
    print("Risk Level : HIGH")
elif probability >= 0.40:
    print("Risk Level : MEDIUM")
else:
    print("Risk Level : LOW")


print("\nPrediction Result")

if prediction == 1:
    print("⚠️ Customer is likely to churn.")
else:
    print("✅ Customer is likely to stay.")

clv = monthly * tenure

print("\n" + "=" * 60)
print("CUSTOMER LIFETIME VALUE")
print("=" * 60)

print(f"Estimated CLV : ₹{clv:.2f}")

if clv < 10000:
    print("Customer Value : LOW")
elif clv < 30000:
    print("Customer Value : MEDIUM")
else:
    print("Customer Value : HIGH")

print("\n" + "=" * 60)
print("RETENTION RECOMMENDATIONS")
print("=" * 60)

if probability >= 0.75:

    print("Risk Level : HIGH")
    print("\nRecommended Actions:")

    if contract == encoders["Contract"].transform(["Month-to-month"])[0]:
        print("• Offer discount for yearly contract.")

    if monthly >= df["MonthlyCharges"].mean():
        print("• Offer a lower-cost subscription plan.")

    print("• Assign dedicated customer support.")
    print("• Send personalized promotional offers.")

elif probability >= 0.40:

    print("Risk Level : MEDIUM")
    print("\nRecommended Actions:")

    print("• Send loyalty rewards.")
    print("• Recommend suitable add-on services.")
    print("• Provide seasonal offers.")

else:

    print("Risk Level : LOW")
    print("\nRecommended Actions:")

    print("• Continue regular engagement.")
    print("• Recommend premium plans.")
    print("• Thank customer for loyalty.")
print(f"Churn Probability: {probability*100:.2f}%")
plt.figure(figsize=(6,5))



df["Churn"].value_counts().plot(kind="bar")

plt.title("Customer Churn Distribution")

plt.xlabel("Churn")

plt.ylabel("Number of Customers")

plt.show()
plt.figure(figsize=(7,5))

plt.hist(df["MonthlyCharges"], bins=20)

plt.title("Monthly Charges Distribution")

plt.xlabel("Monthly Charges")

plt.ylabel("Customers")

plt.show()
plt.figure(figsize=(7,5))

plt.hist(df["tenure"], bins=20)

plt.title("Customer Tenure")

plt.xlabel("Months")

plt.ylabel("Customers")

plt.show()
