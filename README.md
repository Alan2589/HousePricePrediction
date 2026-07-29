# 🏠 House Price Prediction - Ames Housing

This project uses **Machine Learning (Random Forest)** to predict house prices based on the Ames Housing dataset.  
It includes a training pipeline, a saved model, and an interactive web app built with **Streamlit**.

## 🚀 Live Demo
Try the app here: [Streamlit Cloud Deployment](https://your-app-url.streamlit.app)

## 📂 Project Structure
- `src/train.py`: Train and save the model.
- `src/app.py`: Streamlit interactive app.
- `models/house_price_model.pkl`: Trained model.
- `requirements.txt`: Dependencies.
- `README.md`: Documentation.

## ⚙️ How to run locally
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
pip install -r requirements.txt
python src/train.py
streamlit run src/app.py
