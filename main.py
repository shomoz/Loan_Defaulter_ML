import pandas as pd
from preprocessed import preprocessedData
from train import trainModel
from evaluation import evaluate

path=r"dataset\Loan_default.csv\Loan_default.csv"

def main():
    encoder={}
    scaling={}
    x,y,encoder,scaling=preprocessedData(path)

    X_test,Y_test,lr,rfc=trainModel(x,y)

    #model,X_test,Y_Test,name

    evaluate(lr,X_test,Y_test,"Logistic Regression")
    evaluate(rfc,X_test,Y_test,"Random Forest")

if __name__ == "__main__":
    main()