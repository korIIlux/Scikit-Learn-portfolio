import pandas as pd
import joblib


model = joblib.load("../artifacts/models/best_hist_gradient_boosting.pkl")

sample = pd.DataFrame([{
    "Rooms": 3,
    "Distance": 5.2,
    "Postcode": 3000,
    "Bedroom2": 3,
    "Bathroom": 2,
    "Car": 1,
    "Landsize": 250,
    "BuildingArea": 120,
    "YearBuilt": 2005,
    "Lattitude": -37.81,
    "Longtitude": 144.96,
    "SellerG_freq": 150,
    "DistanceToCBD": 0.2,
    "Suburb": "Richmond",
    "Type": "h",
    "Method": "S",
    "CouncilArea": "Yarra",
    "Regionname": "Northern Metropolitan",
    "Season": "Spring"
}])

prediction = model.predict(sample)

print(f"\nPredicted house price: {prediction[0]:.2f}")