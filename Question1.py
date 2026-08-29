import pandas as pd 
 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import LabelEncoder 
from sklearn.tree import DecisionTreeClassifier 
from sklearn.ensemble import ( 
    BaggingClassifier, 
    RandomForestClassifier, 
    AdaBoostClassifier, 
    VotingClassifier 
) 
from  sklearn.metrics import( 
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix 
) 
 
 
################################################# 
#Step 01 : Load Dataset 
################################################# 
 
def LoadDataset(FileName): 
 
    df = pd.read_csv(FileName) 
 
    print("Datset Loaded Successfully") 
 
    print("\n First Five Record Display:") 
    print(df.head()) 
 
    print("\n Last Five Recoreded") 
    print(df.tail()) 
 
    return df 
 
 
################################################# 
#Step 02 : Data PreProcessing 
################################################# 
 
def Preprocessing(df): 
 
    #Convert Catogrical Columns into numerical values  
 
    for column in df.columns: 
 
        if df[column].dtype == "object": 
 
            Encoder = LabelEncoder() 
 
            df[column]=Encoder.fit_transform(df[column]) 
 
    return df 
 
 
################################################# 
#Step 03 : Seperate input And Output 
################################################# 
 
def SperateData(df): 
 
    X =df.drop("Fraud",axis=1) 
 
    Y = df["Fraud"] 
 
    return X,Y 
 
 
################################################# 
#Step 04 : Train Test Split  
################################################# 
 
def SpliData(X,Y): 
 
    X_train,X_test,Y_train,Y_test = train_test_split( 
        X, 
        Y, 
        test_size=0.2, 
        random_state=42 
    ) 
 
    return  X_train,X_test,Y_train,Y_test 
 
 
################################################# 
#Step 05 : Decision Tree Model 
################################################# 
 
def DecsionTreemodel(X_train,X_test,Y_train,Y_test): 
 
    model = DecisionTreeClassifier(random_state=42) 
 
    model.fit(X_train,Y_train) 
 
    Y_pred = model.predict(X_test) 
 
    accuracy = accuracy_score(Y_test,Y_pred) 
 
    precsion = precision_score(Y_test,Y_pred,zero_division=0) 
 
    Recall = recall_score(Y_test,Y_pred,zero_division=0) 
 
    F1 = f1_score(Y_test,Y_pred,zero_division=0) 
 
    Matrix = confusion_matrix(Y_test,Y_pred) 
 
    return accuracy,precsion,Recall,F1,Matrix 
 
 
################################################# 
#Step 06 : Bagging Classfier  
################################################# 
 
def Bgging(X_train,X_test,Y_train,Y_test): 
 
    model = BaggingClassifier(random_state=42) 
 
    model.fit(X_train,Y_train) 
 
    Y_pred = model.predict(X_test) 
 
    accuracy = accuracy_score(Y_test,Y_pred) 
 
    precsion = precision_score(Y_test,Y_pred,zero_division=0) 
 
    Recall = recall_score(Y_test,Y_pred,zero_division=0) 
 
    F1 = f1_score(Y_test,Y_pred,zero_division=0) 
 
    Matrix = confusion_matrix(Y_test,Y_pred) 
 
    return accuracy,precsion,Recall,F1,Matrix 
 
################################################# 
#Step 07 : Random Forest Model 
################################################# 
 
def RandomForestModel(X_train,X_test,Y_train,Y_test): 
    model = RandomForestClassifier(random_state=42) 
 
    model.fit(X_train,Y_train) 
 
    Y_pred = model.predict(X_test) 
 
    accuracy = accuracy_score(Y_test,Y_pred) 
 
    precsion = precision_score(Y_test,Y_pred,zero_division=0) 
 
    Recall = recall_score(Y_test,Y_pred,zero_division=0) 
 
    F1 = f1_score(Y_test,Y_pred,zero_division=0) 
 
    Matrix = confusion_matrix(Y_test,Y_pred) 
 
    return accuracy,precsion,Recall,F1,Matrix 
 
    
 
################################################# 
#Step 8 : AdaBoost Model 
################################################# 
 
def AddaBoost(X_train,X_test,Y_train,Y_test): 
 
    model = AdaBoostClassifier(random_state=42) 
 
    model.fit(X_train,Y_train) 
 
    Y_pred = model.predict(X_test) 
 
    accuracy = accuracy_score(Y_test,Y_pred) 
 
    precsion = precision_score(Y_test,Y_pred,zero_division=0) 
 
    Recall = recall_score(Y_test,Y_pred,zero_division=0) 
 
    F1 = f1_score(Y_test,Y_pred,zero_division=0) 
 
    Matrix = confusion_matrix(Y_test,Y_pred) 
 
    return accuracy,precsion,Recall,F1,Matrix 
 
 
################################################# 
#Step 9 : Voting Classfier Hard  
################################################# 
 
def Voting(X_train,X_test,Y_train,Y_test): 
 
    Decsiontree = DecisionTreeClassifier(random_state=42) 
 
    RandomForest = RandomForestClassifier(random_state=42) 
 
    Adaboost = AdaBoostClassifier(random_state=42) 
 
    model = VotingClassifier( 
        estimators=[ 
            ("Decsion Tree",Decsiontree), 
            ("RandomForest",RandomForest), 
            ("AdaBoost",Adaboost) 
        ], 
        voting="hard" 
    ) 
 
    model.fit(X_train,Y_train) 
 
    Y_pred = model.predict(X_test) 
 
    accuracy = accuracy_score(Y_test,Y_pred) 
 
    precsion = precision_score(Y_test,Y_pred,zero_division=0) 
 
    Recall = recall_score(Y_test,Y_pred,zero_division=0) 
 
    F1 = f1_score(Y_test,Y_pred,zero_division=0) 
 
    Matrix = confusion_matrix(Y_test,Y_pred) 
 
    return accuracy,precsion,Recall,F1,Matrix 


################################################# 
#Step 10 :  Dispaly Final Result 
################################################# 

def DisplayResult(

    Decsion_Accuracy,
    Decsiion_Precsion,
    Decsion_Recall,
    Decsion_F1,
   

    Bagging_Accuracy,
    Bagging_precsion,
    Bagging_Recall,
    Bagging_F1,

    RandomForest_Accuracy,
    RandomForest_presion,
    RandomForest_Recall,
    RandomForest_F1,

    Addboost_Accuracy,
    Addboost_precision,
    Addboost_Recall,
    Addboost_F1,

    HardVoting_Accuracy,
    HardVoting_precsion,
    Hardvoting_Recall,
    HardVoting_F1,

):

      print("\n Model Accuracy Comaprsion")
      print("---------------------------------")

      print("Decsion Tree Accuracy :",Decsion_Accuracy)
      print("bagging Accuracy :",Bagging_Accuracy)
      print("random Forest Recall :",RandomForest_Accuracy)
      print("AddaBoost Recall :",Addboost_Accuracy)
      print("Hard Voting Recall:",HardVoting_Accuracy)

      print("\nModel Precsion Comparsion")
      print("------------------------------------------")

      print("Decsion Tree Precsion :",Decsiion_Precsion)
      print("Bagging Precsion :",Bagging_precsion)
      print("Random Forest Precsion :",RandomForest_presion)
      print("AddaBoost Precsion: ",Addboost_precision)
      print("Hard Voting Precsion :",HardVoting_precsion)

      print("\nModel Recall Recall :")
      print("--------------------------------------------")

      print("Decsion Tree Recall :",Decsion_Recall)
      print("Bagging Recall :",Bagging_Recall)
      print("Random Forest Recall :",RandomForest_Recall)
      print("Addaboost Recall:",Addboost_Recall)
      print("Hard Voting Recall :",Hardvoting_Recall)

      print("\n Model F1 Score Comaprasion")
      print("--------------------------------------------")

      print("Decsion Tree F1 :",Decsion_F1)
      print("Bagging Recall F1 :",Bagging_F1)
      print("Random Forest F1:",RandomForest_F1)
      print("Addaboost F1 :",Addboost_F1)
      print("Hard Voting F1 :",HardVoting_F1)

def main(): 
 
    df = LoadDataset("Fraudulent_Transaction_Detection.csv") 
 
    prreprocessing = Preprocessing(df) 
 
    X,Y = SperateData(df) 
 
    X_train,X_test,Y_train,Y_test = SpliData(X,Y) 
 
    Decsion_Accuracy ,Decsiion_Precsion,Decsion_Recall,Decsion_F1,Decsion_matrix=DecsionTreemodel( 
        X_train, 
        X_test, 
        Y_train, 
        Y_test) 
 
    Bagging_Accuracy,Bagging_precsion,Bagging_Recall,Bagging_F1,Bagging_matrix=Bgging( 
        X_train, 
        X_test, 
        Y_train, 
        Y_test 
    ) 
 
    RandomForest_Accuracy,RandomForest_presion,RandomForest_Recall,RandomForest_F1,RandomForest_matrix=RandomForestModel( 
        X_train, 
        X_test, 
        Y_train, 
        Y_test 
    ) 

    Addboost_Accuracy,Addboost_precision,Addboost_Recall,Addboost_F1,Addaboost_matrix =AddaBoost( 
        X_train, 
        X_test, 
        Y_train, 
        Y_test 
    ) 
 
    HardVoting_Accuracy,HardVoting_precsion,Hardvoting_Recall,HardVoting_F1,HardVoting_matrx =Voting( 
        X_train, 
        X_test, 
        Y_train, 
        Y_test 
    ) 

    DisplayResult(

        
    Decsion_Accuracy,
    Decsiion_Precsion,
    Decsion_Recall,
    Decsion_F1,
   

    Bagging_Accuracy,
    Bagging_precsion,
    Bagging_Recall,
    Bagging_F1,

    RandomForest_Accuracy,
    RandomForest_presion,
    RandomForest_Recall,
    RandomForest_F1,

    Addboost_Accuracy,
    Addboost_precision,
    Addboost_Recall,
    Addboost_F1,

    HardVoting_Accuracy,
    HardVoting_precsion,
    Hardvoting_Recall,
    HardVoting_F1,

)

    
 
 
 
 
 
 
if __name__ == "__main__": 
    main()