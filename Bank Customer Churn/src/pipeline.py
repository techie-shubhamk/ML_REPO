# preprocessing pipeline

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
import joblib


# '''
#  #   Column            Non-Null Count  Dtype  
# ---  ------            --------------  -----  
#  0   customer_id       10000 non-null  int64  
#  1   credit_score      10000 non-null  int64  
#  2   country           10000 non-null  str    
#  3   gender            10000 non-null  str    
#  4   age               10000 non-null  int64  
#  5   tenure            10000 non-null  int64  
#  6   balance           10000 non-null  float64
#  7   products_number   10000 non-null  int64  
#  8   credit_card       10000 non-null  int64  
#  9   active_member     10000 non-null  int64  
#  10  estimated_salary  10000 non-null  float64
#  11  churn             10000 non-null  int64  
# dtypes: float64(2), int64(8), str(2)
# memory usage: 937.6 KB
# '''



def build_pipeline():
    numerical_columns = ["credit_score","age","tenure","balance","active_member","credit_card","products_number"
                         "estimated_salary"]
    categorical_colums = ["country","gender"]


    _pipeline = Pipeline(steps=[('num_scale',StandardScaler(),numerical_columns),
                                ("one_hot_country",OneHotEncoder(drop='first'),['country']),
                                ("gender_label",LabelEncoder(),['gender'])])
    
    return _pipeline


def preprocess_and_save(df,pipeline):
    df = df.drop(columns = ["customer_id"])
    y = df['churn']
    X = df.drop(columns = ['churn'])

    X_transformed = pipeline.fit_transform(X)

    joblib.dump(pipeline, "models/pipeline.pkl")

    return X_transformed,y
