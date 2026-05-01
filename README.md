# 🏏 T20 Cricket Score Predictor

## 📌 Overview

This project predicts the **final score of a T20 cricket innings** using machine learning.
It takes match conditions like current score, overs, wickets, and recent performance to estimate the final score.

---

## 🚀 Features

* Predict final T20 innings score
* Interactive web app using Streamlit
* Real-time input-based prediction
* Uses machine learning pipeline for prediction

---

## 🛠 Tech Stack

* Python
* Pandas & NumPy
* Scikit-learn
* XGBoost
* Streamlit
* PyYAML

---

## 📂 Dataset

Dataset used:
👉 https://www.kaggle.com/datasets/veeralakrishna/cricsheet-a-retrosheet-for-cricket

### ⚠️ Important:

* Download only **T20 match data**
* Extract and place it inside the `data/` folder

---

## ⚙️ How to Run the Project

### 1️⃣ Clone the repository

```
git clone https://github.com/Nitheeshsiddegowda/T20I-Innings-Score-Predictor.git
cd T20I-Innings-Score-Predictor
```

---

### 2️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

### 3️⃣ Run the application

```
streamlit run app.py
```

---

## 📊 Input Parameters

* Batting Team
* Bowling Team
* City
* Current Score
* Overs Completed
* Wickets Fallen
* Runs in Last 5 Overs

---

## 📈 Output

* Predicted final score of the innings

---

## ⚠️ Notes

* The trained model file (`pipe.pkl`) is **not included** due to GitHub file size limitations
* The model must be available locally for predictions
* Ensure correct dependency versions (especially scikit-learn)

---

## 💡 Future Improvements

* Improve model accuracy with advanced features
* Add match win probability prediction
* Deploy the app online
* Use deep learning models

---

## 🤝 Contributing

Feel free to fork this repository and improve it.

---

## 📧 Contact

If you need the trained model file or have any queries, feel free to reach out.

---

⭐ If you found this project useful, give it a star!
