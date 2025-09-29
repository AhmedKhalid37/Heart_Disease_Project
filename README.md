# Comprehensive Machine Learning Full Pipeline on Heart Disease UCI Dataset

This project demonstrates a complete machine learning pipeline for heart disease prediction using the UCI Heart Disease dataset. The pipeline covers data preprocessing, feature engineering, model training, evaluation, and deployment.

## Project Structure
Heart_Disease_Project/
│── data/
│ ├── heart_disease.csv
│ ├── heart_disease_cleaned.csv (generated)
│ ├── heart_disease_pca.csv (generated)
│ └── heart_disease_selected.csv (generated)
│── notebooks/
│ ├── 01_data_preprocessing.ipynb
│ ├── 02_pca_analysis.ipynb
│ ├── 03_feature_selection.ipynb
│ ├── 04_supervised_learning.ipynb
│ ├── 05_unsupervised_learning.ipynb
│ └── 06_hyperparameter_tuning.ipynb
│── models/
│ ├── final_model.pkl (generated)
│ └── random_forest_model.pkl (generated)
│── ui/
│ └── app.py (Streamlit UI)
│── results/
│ └── evaluation_metrics.txt (generated)
│── README.md
│── requirements.txt
│── .gitignore

## Setup & Usage

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd Heart_Disease_Project
    ```
2.  **Download the dataset:**
    Download the Cleveland version of the Heart Disease UCI dataset and place the `.csv` file in the `data/` directory. You can find it on the UCI Machine Learning Repository or Kaggle. Rename the file to `heart_disease.csv`.
3.  **Create a virtual environment and install dependencies:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    pip install -r requirements.txt
    ```
4.  **Run the notebooks:**
    Execute the Jupyter notebooks in the `notebooks/` directory in sequential order to perform the analysis, training, and model saving.
5.  **Run the Streamlit UI (Bonus):**
    After running the notebooks and saving the final model, you can launch the UI.
    ```bash
    streamlit run ui/app.py
    ```
    This will open the web application in your browser.

## Deployment with Ngrok (Bonus)

To make your Streamlit app publicly accessible, you can use Ngrok.
1.  Install Ngrok: Follow the instructions on the [Ngrok official website](https://ngrok.com/download).
2.  Run your Streamlit app locally as described above.
3.  In a new terminal, run Ngrok to create a tunnel to your local port (usually 8501 for Streamlit):
    ```bash
    ngrok http 8501
    ```
    Ngrok will provide a public URL that you can share.

