import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# Top-level folder
data_folder = "bank-full.csv"

# Find all CSV files inside this folder & subfolders
csv_files = []
for root, dirs, files in os.walk(data_folder):
    for f in files:
        if f.endswith(".csv"):
            csv_files.append(os.path.join(root, f))

if not csv_files:
    print("❌ No CSV files found in", data_folder)
    exit()

for file_path in csv_files:
    csv_file = os.path.basename(file_path)
    print(f"\n===============================")
    print(f"📂 Processing dataset: {csv_file}")
    print(f"===============================")

    try:
        # Load dataset (semicolon separated in this project)
        df = pd.read_csv(file_path, sep=";")
        print(f"✅ Loaded {csv_file} with {df.shape[0]} rows and {df.shape[1]} columns")
    except Exception as e:
        print(f"❌ Error loading {csv_file}: {e}")
        continue

    # Encode categorical variables
    df_encoded = pd.get_dummies(df, drop_first=True)

    if "y_yes" not in df_encoded.columns:
        print(f"❌ Target column 'y_yes' not found in {csv_file}")
        continue

    # Features and target
    X = df_encoded.drop("y_yes", axis=1)
    y = df_encoded["y_yes"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train Decision Tree
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    # Predictions & evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"🔹 Accuracy on {csv_file}: {acc:.4f}")
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # Optional: visualize first dataset only
    if csv_file == os.path.basename(csv_files[0]):
        plt.figure(figsize=(25, 12))
        plot_tree(
            model,
            feature_names=X.columns,
            class_names=["No", "Yes"],
            filled=True,
            rounded=True,
            fontsize=8
        )
        plt.title(f"Decision Tree - {csv_file}")
        plt.show()
