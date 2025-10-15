import pandas as pd
import numpy as np
import random

# Seed for reproducibility
np.random.seed(42)

regions = ['North', 'South', 'East', 'West']
project_types = ['Substation', 'Overhead Line', 'Underground Cable']
material_types = ['Steel', 'Copper', 'Transformer']
seasons = list(range(1, 13))

data = []
for i in range(1, 101):
    region = random.choice(regions)
    project_type = random.choice(project_types)
    material_type = random.choice(material_types)
    budget = round(np.random.uniform(1, 50), 2)  # Budget in Cr
    historical_demand = random.randint(50, 500)
    season = random.choice(seasons)
    
    predicted_demand = int(historical_demand * np.random.uniform(0.9, 1.2))
    
    data.append([i, region, project_type, material_type, budget, historical_demand, season, predicted_demand])

df = pd.DataFrame(data, columns=[
    'Project_ID', 'Region', 'Project_Type', 'Material_Type',
    'Budget', 'Historical_Demand', 'Season', 'Predicted_Demand'
])

# Save mock data
df.to_csv("mock_material_data.csv", index=False)
print("✅ Mock dataset saved as 'mock_material_data.csv'")
