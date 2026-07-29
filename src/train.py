import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import openml

# 1. Descargar el dataset Ames Housing desde OpenML
dataset = openml.datasets.get_dataset(42165)  # ID del dataset Ames Housing
df, *_ = dataset.get_data()

# 2. Seleccionar variables relevantes
features = ["GrLivArea", "OverallQual", "GarageCars", "TotalBsmtSF", "FullBath"]
target = "SalePrice"

X = df[features]
y = df[target]

# 3. Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Entrenar modelo Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
joblib.dump(model, "house_price_model.pkl")
print("Modelo guardado en house_price_model.pkl")

# 5. Predicciones
y_pred = model.predict(X_test)

# 6. Evaluación
print("Error cuadrático medio:", mean_squared_error(y_test, y_pred))

# 7. Visualización
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Precio real")
plt.ylabel("Precio predicho")
plt.title("Predicción de precios de casas - Random Forest")
plt.show()

# 8. Probar con un ejemplo
sample_house = X_test.iloc[0].values.reshape(1, -1)
predicted_price = model.predict(sample_house)
print("Precio estimado para la primera casa de prueba:", predicted_price[0])
