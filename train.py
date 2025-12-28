from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def trainModel(x,y):
    X_train,X_test,Y_train,Y_test=train_test_split(x,y,test_size=.3,random_state=42)
    lr=LogisticRegression()
    lr.fit(X_train,Y_train)

    rfc=RandomForestClassifier(n_estimators=100)
    rfc.fit(X_train,Y_train)
 



    return X_test,Y_test,lr,rfc
