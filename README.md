# Low Birth Weight Prediction Interface

A Machine Learning powered web application built with **Streamlit** to predict the risk level of low birth weight based on maternal health indicators.

## 📋 Project Overview
This project uses a Decision Tree Classifier to analyze various patient vitals (such as Age, BMI, Blood Pressure, glucose levels, etc.) and predicts whether a patient is "at risk" or "low risk" for low birth weight outcomes.

## 🚀 Features
- **Interactive Web Interface**: Easy-to-use form to input patient data.
- **Real-time Prediction**: Instant risk assessment upon data entry.
- **Automatic Model Training**: Retrains the model on startup using the provided dataset.

## 🛠️ Technologies Used
- **Python 3.x**
- **Streamlit** (Frontend)
- **Scikit-learn** (Machine Learning)
- **Pandas & NumPy** (Data Manipulation)

## 📂 Project Structure
- `app.py`: The main Streamlit application script.
- `ML_PROJECT.ipynb`: Jupyter notebook containing the original exploratory data analysis and model experimentation.
- `final_dataset.csv`: The dataset used for training the model.
- `requirements.txt`: List of Python dependencies.

## ⚙️ How to Run

1.  **Clone the repository** (if you haven't already):
    ```bash
    git clone <repository-url>
    cd <repository-folder>
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the App**:
    ```bash
    python -m streamlit run app.py
    ```

4.  The application will open in your default web browser.

## 📊 Dataset
The application requires `final_dataset.csv` to be present in the root directory. This dataset contains the historical training data.


## OUTPUT

![IMG-20251206-WA0000](https://github.com/user-attachments/assets/094699e8-0d61-4940-87b3-7affa7073428)

