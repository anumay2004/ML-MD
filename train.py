#STEP1:Import libraries

import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScalar
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KneiborsClassifier
from sklearn.tree import Decision TreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm importSVC
from sklearn.metrics import(
f1_score,
accuracy_score,
classification_report,
confusion_matrix
)
#STEP2:load_dataset

data=load_breast_cancer()

X=pd.DataFrame(
data.data,
columns=data.feature_names
)
y=pd.Series(data.target,name="target")

print("Dataset shape:",X.shape)
print("\nFirst5rows:")
print(X.head())
print("\n Target values:")
print(y.value_counts())

#STEP3:Split dataset

X_train,X_test,y_train,Y_test=train_test_split(
  X,
  y,
  test_size=0.20,
  random_state=42,
  stratify=y
)
print("\n Training samples:",X_train.shape[0])
print("Testing sample:",X_test.shape[0])

#STEP4:Define classification algorithms
model={

  "Logistic Regression":LogisticRegression(
    max_iter=5000
  ),

  "KNN":KNeighborsClassifier(),

  "Decision Tree":Decision TreeClassifier(
    random_state=42
  ),

  "RandomForest":RandomForestClassifier(
    random-state=42
  ),

  "SVM":SVC()
}

#STEP5:Define hyperparameter grids

param_grids={

  "LogisticRegression":{
    "model__C":[0.1,1,10],
  },

  "KNN":{
    "model__n_neighbors":[3,5,7,9],
    "model__weights":["uniform","distance"]
  },

  "Decision Tree":{
    "model__max_depth":[None,3,5,10],
    "model__min_sample_split":[2,5,10]
  },
  
  "RandomForest":{
    "model__n_estimators":[100,200],
    "model__max_depth":[None,5,10]
    "model__min_samples_split":[2.5]
  },
        "SVM":{
                "model__C":[0.1,1,10],
                "model__Kernel":["linear","rbf"],
                "model__gamma":["scale","auto"]
        }
}

#STEP6:Run GridSearchCV for every algorithm
result=[]
best_model={}
for model_name,model in models.items():
        print("\n"+"="*60)
        print("Running:",model_name)
        print("="*60)
        pipeline=Pipeline([
                ("scaler",StandardScaler()),
                ("model",model)
        ])
        grid_search=GridSearchCV(
                estimator=pipeline,
                param_grid=param_grids[model_name],
                scoring="f1",
                cv=5,
                n_jobs=-1
        )
        grid_search.fit(X_train,y_train)
        best_models[model_name]=grid_search.best_estimator_
        result.append({
        "Model":model_name,
        "BestF1Score":grid_search.best_score_,
        "BestParameters":grid_search.best_params_
        })
        print("BestF1Score:",
        round(grid_serch.best_score_,4))
        print("Best Parameters":,
        grid_search.best_params_)

#STEP7:Compare all models
reslt_df=pd.DataFrame(results)
result_df=result_df.sort_values(
        by="BestF1Score",
        ascending=False
)
print("\n"+"="*60)
print("MODEL COMPARISON")
print("="*60)
print(
        result_df[
        ["Model","BestF1Score"]
        ].to_string(index=False)
)

#STEP8:Select the best model
best_model_name=result_df.iloc[0]["Model"]
best_model=best_models[best_model_name]
best_cv_f1=result_df.iloc[0]["BestF1Score"]
print("\nBest model based on CVF1-score:")
print(best_model_name)
print("\nBestCVF1-score:")
print(round(best_cv_f1,4))

#STEP9:Evaluate on unseen test data
y_pred=best_model.predict(X_test)
print("\n"="*60
print("FINAL MODEL EVALUATION")
print("="*60)
print("Accuracy:",accuracy_score(y_test,y_pred))
print("\nClassificationReport:")
print(
        classification_report(
                y_test,
                y_pred,
                target_names=data.target_names
        )
)
print("\nConfusionMatrix:")
print(confusion_matrix(y_test,y_pred))

#STEP10:Save the best model
joblib.dump(best_model,"best_model.joblib")
print("\nBest model saved succesfully!")
print("Model:",best_model_name)
