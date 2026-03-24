import pandas as pd
import joblib

from common.config import load_config, build_paths

CONFIG_PATH_DATA = "projects/house_price_prediction/config.yaml"
config = load_config(CONFIG_PATH_DATA)
df_path, model_path = build_paths(config)

model = joblib.load(model_path)

sample = pd.DataFrame([{
    "Rooms": 5,
    "Distance": 5.2,
    "Postcode": 3000,
    "Bedroom2": 5,
    "Bathroom": 3,
    "Car": 2,
    "Landsize": 350,
    "BuildingArea": 175,
    "YearBuilt": 2010,
    "Lattitude": -37.81,
    "Longtitude": 144.96,
    "SellerG_freq": 150,
    "DistanceToCBD": 0.2,
    "Suburb": "Richmond",
    "Type": "h",
    "Method": "S",
    "CouncilArea": "Yarra",
    "Regionname": "Northern Metropolitan",
    "Season": "Summer"
}])

prediction = model.predict(sample)

print(f"\nPredicted house price: {prediction[0]:.2f}")