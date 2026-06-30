
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from matplotlib import pyplot as plt
import seaborn as sns
import os
import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000/")

df = pd.read_csv("../Churn_Modelling.csv")
df.drop(columns=['RowNumber', 'CustomerId', 'Surname'], inplace=True, errors='ignore')
df1 = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True, dtype=int)
X = df1.drop(columns=['Exited'])
y = df1['Exited']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=10)
X_train.shape, X_test.shape, y_train.shape, y_test.shape


scalor = StandardScaler()
scalor.fit(X_train)
X_train = scalor.transform(X_train)
X_test = scalor.transform(X_test)

os.makedirs('../Plots', exist_ok=True)
def plot_confusion_metrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    cmd = ConfusionMatrixDisplay(cm)
    cmd.plot()
    plt.savefig(f'../Plots/{model_name}_CM.png')
    plt.show()    

mlflow.autolog()
mlflow.set_experiment("Churn_Modeling_Autolog")

lr = LogisticRegression(class_weight="balanced", penalty='l2', max_iter=500)
rf = RandomForestClassifier(class_weight="balanced", n_estimators=250, max_depth=20)

model_dict = {'Logistic_Regression':lr,
              'Random_Forest':rf}

for ml_model in model_dict:
    with mlflow.start_run(run_name=ml_model) as run:
        model_temp = model_dict[ml_model]
        model_temp.fit(X_train, y_train)

        model_params = model_temp.get_params()
        model_params = {prm:value for prm, value in model_params.items() if value is not None}

        y_pred_temp = model_temp.predict(X_test)
        plot_confusion_metrix(y_test, y_pred_temp, ml_model)
        cr = classification_report(y_test, y_pred_temp, output_dict=True)

        mlflow.log_artifact(__file__)
        mlflow.set_tags({"Author":"Abhishek Verma", "Project":"Churn_Model"})