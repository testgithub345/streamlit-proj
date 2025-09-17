import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import streamlit as st

#load dataset
file_loc=r"C:\Users\91812\Downloads\diabetes.csv"
df=pd.read_csv(file_loc)
X=df.iloc[:,0:8]
y=df.iloc[:,-1].values
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

knn=KNeighborsClassifier(n_neighbors=5)#value of k
#now fit is used to connect coreesponding x1 and x2 to its y.matching
knn.fit(X_train,y_train)

y_predict=knn.predict(X_test)
accuracy_score(y_test,y_predict)

#stramlit ui
st.title("Predict Diabetics")
st.sidebar.header("Input Features")
input_data={}
for column in X.columns:
    input_data[column]=st.sidebar.number_input(f"Enter the {column}",value=float(X[column].mean()))
if st.sidebar.button("Predict"):
    input_df=pd.DataFrame([input_data])
    prediction=knn.predict(input_df)[0]
    pred_pro=knn.predict_proba(input_df)[0]

    st.subheader("Prediction")
    if prediction ==1:
        st.write("predicts as Diabetics")
    else:
        st.write("predicts no issue")
    st.subheader("prediction Probabilities")
    st.write(f"prob of not diabetic:{pred_pro[0]:.2f}")
    st.write(f"prob of  diabetic:{pred_pro[1]:.2f}")
if st.checkbox("show data model"):
    st.subheader("diabetics")
    st.write(df)
if st.checkbox("show model perfomance"):
    st.subheader("diabetics model")
    st.write('accuracy:',accuracy_score(y_test,y_predict))

@st.cache
def convert_df_to_csv(df):
    return df.to_csv(index= False).encode('utf-8')
if st.checkbox("download"):
    st.subheader("Download dataset")
    csv_data=convert_df_to_csv(df)
    st.download_button(
        label="download as csv",
        data=csv_data,
        file_name="diabetics.csv",
        mime='text/csv'

    )