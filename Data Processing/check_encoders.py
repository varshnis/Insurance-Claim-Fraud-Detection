import joblib

encoders = joblib.load("label_encoders.pkl")

for column, encoder in encoders.items():
    print(f"\n{column}")
    print(list(encoder.classes_))