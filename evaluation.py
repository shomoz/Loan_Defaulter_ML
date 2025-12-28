from sklearn.metrics import classification_report,confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate(model,X_test,Y_test,name):
    cm=confusion_matrix(Y_test,model.predict(X_test))

    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

    plt.xlabel('Predicted Label')
    plt.ylabel('Actual Label')
    plt.title(f'Confusion Matrix of {name}')
    plt.show()

    print(f"\n{name} Results:")
    print(classification_report(Y_test, model.predict(X_test)))