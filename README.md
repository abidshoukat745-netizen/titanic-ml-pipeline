🚢 Titanic Survival Predictor — End to End ML Pipeline
A complete machine learning project demonstrating a production-ready pipeline from raw data to a live REST API. Built to practice real ML engineering workflows — not just model training.

📌 Project Purpose
This project is not about achieving the highest accuracy on Titanic data.
The goal is to demonstrate the complete ML engineering workflow that is used in real industry projects:

Exploratory data analysis in a Jupyter notebook
Feature engineering and data preprocessing
Experiment tracking with MLflow
Model serving with FastAPI
Containerization with Docker
Clean, modular, production-ready code structure


🗂️ Project Structure
titanic-ml-pipeline/
│
├── notebooks/
│   └── 01_exploration.ipynb      # EDA, feature engineering, model comparison
│
├── src/
│   ├── preprocess.py             # shared cleaning and feature engineering
│   ├── train.py                  # model training with MLflow tracking
│   └── app.py                    # FastAPI REST API
│
├── tests/
│   └── test_api.py               # API testing script
│
├── screenshots/
│   ├── mlflow_ui.png             # MLflow experiment tracking UI
│   ├── api_swagger.png           # FastAPI auto-generated docs
│   └── confusion_matrix.png      # model evaluation output
│
├── Dockerfile                    # container definition
├── requirements.txt              # project dependencies
├── .gitignore
└── README.md

🔧 Tech Stack
ToolPurposePython 3.10Core languagePandas / NumPyData manipulationScikit-learnModel training and evaluationMLflowExperiment tracking and model registryFastAPIREST API for model servingUvicornASGI server for FastAPIDockerContainerizationJupyter NotebookEDA and exploration

📊 Dataset
Source: Titanic Dataset — Data Science Dojo
PropertyValueRows891 passengersTargetSurvived (0 = No, 1 = Yes)Features used12 (original + engineered)
Features Used
FeatureTypeDescriptionPclassOriginalPassenger class (1, 2, 3)SexOriginalGender (encoded: male=0, female=1)AgeOriginalAge in years (missing filled with median)SibSpOriginalSiblings / spouses aboardParchOriginalParents / children aboardFareOriginalTicket fareEmbarkedOriginalPort of embarkation (S=0, C=1, Q=2)FamilySizeEngineeredSibSp + Parch + 1IsAloneEngineered1 if travelling alone, else 0TitleEngineeredExtracted from name (Mr, Mrs, Miss, Master, Rare)AgeGroupEngineeredChild / Teen / Young Adult / Adult / SeniorFareBandEngineeredFare quartile (Low / Medium / High / Very High)

🔬 Experiment Tracking — MLflow
All training runs are tracked with MLflow including:

Parameters: n_estimators, max_depth, random_state
Metrics: accuracy, F1 score
Artifacts: trained model, fitted scaler
Tags: dataset name, model type

Logged Results
ParameterValueModelRandom Forest Classifiern_estimators100max_depth5Test Accuracy~0.83F1 Score~0.79

🚀 How to Run This Project
1. Clone the repository
bashgit clone https://github.com/YOUR_USERNAME/titanic-ml-pipeline.git
cd titanic-ml-pipeline
2. Create virtual environment
bashpython -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
3. Install dependencies
bashpip install -r requirements.txt
4. Run the notebook (EDA phase)
bashcd notebooks
jupyter notebook 01_exploration.ipynb
5. Train the model
bashpython src/train.py
This will:

Train a Random Forest classifier
Log all parameters, metrics, and artifacts to MLflow
Print the Run ID in the terminal

6. View MLflow UI
bashmlflow ui
Open http://localhost:5000 in your browser to see all tracked experiments and runs.
7. Add your Run ID to app.py
After training, copy the Run ID printed in the terminal and paste it into app.py:
pythonRUN_ID = "paste_your_run_id_here"
8. Start the API
bashpython src/app.py
Open http://localhost:8000/docs to see the auto-generated Swagger UI.
9. Test the API
Open a second terminal:
bashpython tests/test_api.py

🐳 Run with Docker
bash# Build the image
docker build -t titanic-api .

# Run the container
docker run -p 8000:8000 titanic-api

# API is now live at
# http://localhost:8000

📡 API Endpoints
GET /health
Check if the API is running.
Response:
json{
  "status": "ok",
  "model": "titanic_survival"
}

POST /predict
Predict survival for a passenger.
Request body:
json{
  "Pclass":   3,
  "Sex":      "male",
  "Age":      22.0,
  "SibSp":    1,
  "Parch":    0,
  "Fare":     7.25,
  "Embarked": "S",
  "Name":     "Braund, Mr. Owen Harris"
}
Response:
json{
  "survived":    false,
  "probability": 0.12,
  "message":     "Did not survive"
}

🧪 Sample Test Results
PassengerClassGenderResultProbabilityMr. Owen Harris3rdMale❌ Did not survive12%Miss. Elizabeth Bonnell1stFemale✅ Survived91%

📈 Model Evaluation
Classification Report:

              precision    recall  f1-score   support

        Died       0.85      0.89      0.87       110
    Survived       0.81      0.75      0.78        69

    accuracy                           0.83       179
   macro avg       0.83      0.82      0.82       179
weighted avg       0.83      0.83      0.83       179

🔄 Complete Pipeline Overview
Notebook (EDA)
  └── Explore data, handle missing values,
      engineer features, compare models

preprocess.py
  └── Clean reusable preprocessing function
      shared by both train.py and app.py

train.py
  └── Load data → preprocess → train → log to MLflow

MLflow UI
  └── Compare runs → pick best model → register it

app.py
  └── Load registered model → serve via FastAPI

Docker
  └── Package everything → run anywhere

Deployment
  └── Live URL → client can call from any system

📚 Key Learnings from This Project

Notebooks vs .py files: Notebooks for exploration, .py files for production
MLflow: Never lose a good result — every experiment is tracked and reproducible
Modular code: preprocess.py is shared by training and serving — single source of truth
FastAPI: Wrapping a model in an API is how clients actually use ML models
Docker: The model runs the same on your laptop and on any server

👤 Author
Abid Ali

Profile: AI/ML Engineer
GitHub: ([(https://github.com/abidshoukat745-netizen)])
