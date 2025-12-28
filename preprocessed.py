#final function returnning the useful data

#importing necessary librabies
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

#main function
def preprocessedData(path):
    df=pd.read_csv(path)
    df=df.drop(['LoanID'],axis=1)
    df=df.drop(['LoanPurpose'],axis=1)

    df_encoded = df.copy()

    encoder = {}
    scaling = {}

    #Label Encoding (categorical columns)
    for col in df.columns[9:-1]:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        encoder[col] = le

    #Scaling (numerical columns)
    num_cols = df_encoded.select_dtypes(include=["int64", "float64"]).columns
    num_cols = num_cols.drop(df.columns[-1], errors="ignore")  # exclude target

    for col in num_cols:
        mms = MinMaxScaler()
        df_encoded[[col]] = mms.fit_transform(df_encoded[[col]])
        scaling[col] = mms

    df = df_encoded.copy()

    x=df.iloc[:,0:-1]
    y=df.iloc[:,-1]


    return x,y,encoder,scaling

