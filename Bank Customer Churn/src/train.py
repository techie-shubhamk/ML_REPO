from pipeline import build_pipeline, preprocess_and_save
from dataset import churn_dataset

import pandas as pd
from sklearn.model_selection import train_test_split

from torch.utils.data import DataLoader


def training_stages(path):
    
    # read data from csv
    df = pd.read_csv(path)

    # data pipeline from here ---
    pipeline = build_pipeline()

    X,y = preprocess_and_save(pipeline)

    # tarin test split
    X_train,X_test,y_train,y_test = train_test_split(X,y,random_state=42,test_size= .2)

    # data to dataloader

    train_dataset = churn_dataset(X_train,y_train)
    test_dataset = churn_dataset(X_test,y_test)

    train_dataloader = DataLoader(train_dataset,batch_size=32,shuffle=True)
    test_dataloader = DataLoader(test_dataset,batch_size=32,shuffle=False)

    # Neural Network







    



    
    


if __name__ == "__main__":
    path = 'Bank Customer Churn/customer-churn-data/Bank Customer Churn Prediction.csv'
    training_stages(path)