import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn import pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

df=sns.load_dataset("titanic")
#print(df.columns)
df.drop(columns=['class', 'who', 'adult_male', 'deck', 'embark_town',
       'alive', 'alone'],inplace=True)
#print(df.columns)
X = df.drop(columns='survived')
y=df['survived']
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

categoric_col=X_train.select_dtypes(include=['category','object']).columns
numeric_col=X_train.select_dtypes(include=['number','float']).columns
a = 1
# This is to check how the data is distributed.
l=len(numeric_col)
coll =3
row = math.ceil(l/coll)

ske=[]
nor=[]
for col in numeric_col:
     plt.subplot(row, coll, a)
     sns.histplot(X[col], kde=True)
     a += 1
     print(f"======{col}==========")
     print(" skew: ",X_train[col].skew())
     print(" mean: ",X_train[col].mean())
     print(" median: ",X_train[col].median())
     print(" mode: ",X_train[col].mode()[0])
     print()
     if X_train[col].skew()>.5 or X_train[col].skew()<-.5:
         ske.append(col)
     else:
         nor.append(col)
print("skew col: ",ske)
print("normal col:",nor)
class VisualOutlierHandler(BaseEstimator,TransformerMixin):
    def __init__(self,skew_thresh=0.5):
        self.skew_thresh = skew_thresh
    def fit(self,X,y=None):
        X=pd.DataFrame(X)
        self.columns=X.columns
        self.mean=X.mean()
        self.mode=X.mode()
        self.std=X.std()
        self.skew=X.skew()
        self.median=X.median()
        Q1=X.quantile(0.25)
        Q3=X.quantile(0.75)
        IQR=Q3-Q1
        self.skew_lower=(Q1-1.5*IQR).to_dict()
        self.skew_upper=(Q3+1.5*IQR).to_dict()
        self.upper=(self.mean + 3*self.std).to_dict()
        self.lower=(self.mean - 3*self.std).to_dict()
        return self

    def transform(self,X):
        X=pd.DataFrame(X)[self.columns].copy()
        for col in self.columns:
          if self.skew[col]>self.skew_thresh or self.skew[col]<-self.skew_thresh:
              X[col] = X[col].clip(lower=self.skew_lower[col], upper=self.skew_upper[col])
          else:
              X[col] = X[col].clip(lower=self.lower[col], upper=self.upper[col])
        return X
numeric_Transformer=pipeline.Pipeline([
    ('outlier',VisualOutlierHandler()),
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler()),
])

categoric_Transformer=pipeline.Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('OneHotEncoder', OneHotEncoder(handle_unknown='ignore',sparse_output=False))
])


preprocessor = ColumnTransformer([
    ('numeric_col',numeric_Transformer,numeric_col ),
    ('categorical_col',categoric_Transformer,categoric_col ),
])

pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model',KNeighborsClassifier()),
])
parameters = {
    'model__n_neighbors':np.arange(1,11),
    'model__weights':['uniform','distance'],
   # 'model__algorithm':['auto', 'ball_tree', 'kd_tree', 'brute'],
    'model__p':[1,2,3],
    #'model__metric':['minkowski','euclidean','manhattan']
}
model=GridSearchCV(pipe,param_grid= parameters,cv=5,n_jobs=-1)
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("\n====model profamance======")
print("accuracy_score: ",accuracy_score(y_test,y_pred))
print("precision_score: ",precision_score(y_test,y_pred))
print("recall_score: ",recall_score(y_test,y_pred))
print("f1_score: ",f1_score(y_test,y_pred))
print("confusion_matrix:\n ",confusion_matrix (y_test,y_pred))
plt.title("Checking data distribution")
plt.show()

import pickle
pickle.dump(model,open("modelml.pkl",'wb'))