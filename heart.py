import pandas as pd 
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score , confusion_matrix , classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import plot_tree
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler



# load data
@st.cache_data
def load_data() :
    data = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\Medicaldataset.csv")
    #positive → مصاب
    #negative → غير مصاب    
    return data
@st.cache_data
def fig_1():
    st.write("Infection rate compared to age")

    sns.set_style("darkgrid")
    
    fig, ax = plt.subplots()   # create figure
    
    sns.boxplot(x="Result", y="Age", data=data, ax=ax)
    
    ax.set_title("Age Distribution by Result")
    ax.set_xlabel("Result")
    ax.set_ylabel("Age")
    
    st.pyplot(fig)  
    
    st.write("We observe that older people are more susceptible to heart attacks")

@st.cache_data
def fig_2():
    st.title("The Systolic blood pressure with Result")
    sns.set_style("darkgrid")
    fig, ax = plt.subplots()   # create figure
    
    sns.lineplot(x="Systolic blood pressure", y="Result", data=data, ax=ax)

    ax.set_title("Systolic blood pressure VS Result")
    ax.set_xlabel("Systolic blood pressure")
    ax.set_ylabel("Result")

    st.pyplot(fig)
    st.write("Normal average of Systolic blood pressure between 120-129 mmHg")
@st.cache_data  
def fig_3():
    st.title("The Diastolic blood pressure with Result")
    sns.set_style("darkgrid")
    fig, ax = plt.subplots()   # create figure
    
    sns.lineplot(x="Diastolic blood pressure", y="Result", data=data, ax=ax)

    ax.set_title("Diastolic blood pressure VS Result")
    ax.set_xlabel("Diastolic blood pressure")
    ax.set_ylabel("Result")

    st.pyplot(fig)
    st.write("Normal average of Diastolic blood pressure between 60-80 mmHg")

    

# 
data = load_data()
st.set_page_config(page_title="Heart Attach",page_icon=r"C:\Users\HP\Downloads\heart.png")

# header title
st.title("Data set for heart attach")
st.write("On this website, we have compiled a database of heart attack patients, along with other data related to blood pressure, blood sugar, age, and gender. We will explain how each of these factors influences the risk of heart attack.")
st.image(r"C:\Users\HP\OneDrive\Desktop\pic1.jpg")

# ============================tab============================= #
t1 , t2 , t3 , t4 , t5 ,t6 , t7 , t8 ,t9= st.tabs(["What is heart attach","General info about data","mean of some data","rsmat","LogisticRegression" , "SVC" , "DecisionTreeClassifier","Enter your case","Advices"])
# ============================tab1============================ #
with t1 : 
    st.title("Heart Attack")
    
    st.write("""
    A heart attack occurs when blood flow to a part of the heart muscle stops.
    The main cause is usually a blockage in one of the coronary arteries that supply the heart with blood and oxygen.
    """)
    
    st.title("First: Causes of a Heart Attack")
    
    st.write("""
    The most common cause is a disease called Atherosclerosis.
    """)
    
    st.write("How it happens step by step:")
    
    st.write("""
    1. Fat and cholesterol accumulate inside the artery wall.
    2. Fatty plaques form inside the artery.
    3. Over time, the artery becomes narrower and blood flow decreases.
    4. Sometimes the plaque ruptures.
    5. A blood clot forms and blocks the artery completely.
    6. Oxygen can no longer reach part of the heart → a heart attack occurs.
    """)
    
    st.title("What happens in the heart during a heart attack?")
    
    st.write("""
    When the artery becomes blocked, the following happens:
    """)
    
    st.write("""
    - Lack of oxygen in part of the heart muscle.
    - Heart muscle cells begin to die within minutes.
    - The damaged part of the heart stops working normally.
    """)
    
    st.write("If the damage is severe, it may lead to:")
    
    st.write("""
    - Weak pumping of blood
    - Irregular heartbeats
    - Heart failure in severe cases
    """)
    
    st.title("Risk Factors for Heart Attack")
    
    st.write("""
    - Smoking 🚬
    - High cholesterol
    - High blood pressure
    - Diabetes
    - Obesity
    - Lack of physical activity
    - Severe stress
    """)
    
    st.title("Common Symptoms")
    
    st.write("""
    - Strong chest pain or pressure
    - Pain spreading to the arm or jaw
    - Shortness of breath
    - Heavy sweating
    - Nausea or dizziness
    """)
with t2 :
    st.title("The shape of data")
    st.write("Rows :",data.shape[0])
    st.write("col :",data.shape[1])
    
    # the first 5 col
    st.title("First 5 rows in data")
    st.write(data.head())
    
    # missing val
    st.title("Missing data")
    st.write(data.isna().sum())
    
    
    # dtype for every col
    st.title("dtype for every col")
    dic = {
        "Col Name" : ["Age","Gender","Heart rate","Systolic blood pressure","Diastolic blood pressure","Blood sugar","CK-MB","Troponin","Result "],                                   
        "dtype" : ["int64","int64","int64","int64","int64","float64","float64","float64","object"]
        }
    dic = pd.DataFrame(dic)
    st.table(dic)   
    
with t3 :
    st.write("Number of positive and negative casess")
    #positive -> 1 → مصاب
    #negative -> 0 → غير مصاب  
    st.warning("positive → مصاب  ||  negative → غير مصاب")
    st.write(data["Result"].value_counts())
    st.title("The mean of Age and blood pruser for positive cases")
    st.subheader("Males :")
    st.write("The mean of males age :",int(data[data["Gender"] == 1]["Age"].mean()))
    st.write("The mean of Systolic blood pressure :",int(data[(data["Result"]=="positive") & (data["Gender"]==1)]["Systolic blood pressure"].mean()))
    st.write("The mean of Diastolic blood pressure :",int(data[(data["Result"]=="positive" )& (data["Gender"]==1)]["Diastolic blood pressure"].mean()))
    st.subheader("Females :")
    st.write("The mean of females age :",int(data[data["Gender"]==0]["Age"].mean()))
    st.write("The mean of Systolic blood pressure :",int(data[(data["Result"]=="positive") & (data["Gender"]==0)]["Systolic blood pressure"].mean()))
    st.write("The mean of Diastolic blood pressure :",int(data[(data["Result"]=="positive") & (data["Gender"]==0)]["Diastolic blood pressure"].mean()))
with t4 :
    st.title("Number of positive and negative casses")
    fig, ax = plt.subplots()
    sns.countplot(x="Result", data=data, ax=ax)
    st.pyplot(fig)
    fig_1()
    st.title("Feature Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10,8))
    sns.heatmap(data.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm")

    st.pyplot(fig)
    fig_2()
    fig_3() 



mapping = {"positive": 1,"negative": 0}
data["Result"] = data["Result"].map(mapping) 
x = data.drop('Result',axis = 1)
y = data["Result"]
x_train , x_test , y_train , y_test = train_test_split(x,y,test_size = 0.2 ,random_state = 42)
smote = SMOTE(random_state=42)
x_train, y_train = smote.fit_resample(x_train,y_train)


with t5:
    # =====================build the model =====================
    st.title("LogisticRegression")
    model_lr = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(class_weight="balanced"))
    ])
    model_lr.fit(x_train,y_train)
    # =====================predection =====================
    y_pred = model_lr.predict(x_test)
    df_lr = pd.DataFrame({'Actual':y_test,'Predicted':y_pred})
    st.write(df_lr.head())
    
    # ===================== test the accuracy =====================#
    st.title("Test accuracy")
    ac = accuracy_score(y_test,y_pred)
    cm = confusion_matrix(y_test,y_pred)
    cr = classification_report(y_test,y_pred)
    # ===================== ac ===================== #
    st.subheader("1) accuracy score ")
    st.write(ac)
    # ===================== cm ===================== #
    st.subheader("2) Confusion Matrix")
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt='d', ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted Labels')
    ax.set_ylabel('True Labels')
    st.pyplot(fig)
    # ===================== cr ===================== #
    st.subheader("3) classification report")
    st.write(cr)

with t6 :
    # =====================build the model =====================
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(C=1, probability=True))
    ])
    model.fit(x_train,y_train)
    st.title("SVC")
    # =====================predection =====================
    y_pred = model.predict(x_test)
    df = pd.DataFrame({'Actual':y_test,'Predicted':y_pred})
    st.write(df.head())
    # ===================== test the accuracy =====================#
    st.title("Test accuracy")
    ac = accuracy_score(y_test,y_pred)
    cm = confusion_matrix(y_test,y_pred)
    cr = classification_report(y_test,y_pred)
    # ===================== as ===================== #
    st.subheader("1) accuracy score ")
    st.write(ac)
    # ===================== cm ===================== #
    st.subheader("2) Confusion Matrix")
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt='d', ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted Labels')
    ax.set_ylabel('True Labels')
    st.pyplot(fig)
    # ===================== cr ===================== #
    st.subheader("3) classification report")
    st.write(cr)

with t7:
    # =====================build the model =====================
    model = DecisionTreeClassifier(max_depth=4,min_samples_split=10,min_samples_leaf=5,random_state=42)
    model.fit(x_train , y_train)
    # =====================predection =====================
    y_pred = model.predict(x_test)
    df = pd.DataFrame({'Actual':y_test,'Predicted':y_pred})
    st.write(df.head())
    # ===================== test the accuracy =====================#
    st.title("Test accuracy")
    ac = accuracy_score(y_test,y_pred)
    cm = confusion_matrix(y_test,y_pred)
    cr = classification_report(y_test,y_pred)
    # ===================== as ===================== #
    st.subheader("1) accuracy score ")
    st.write(ac)
    # ===================== cm ===================== #
    st.subheader("2) Confusion Matrix")
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt='d', ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted Labels')
    ax.set_ylabel('True Labels')
    st.pyplot(fig)
    # ===================== cr ===================== #
    st.subheader("3) classification report")
    st.write(cr)
    
    fig, ax = plt.subplots(figsize=(12, 8))

    plot_tree(
        model,
        filled=True,
        feature_names=x.columns,
        class_names=['negative', 'positive'],
        ax=ax
        )   

    st.pyplot(fig)

with t8 :
    gender = st.selectbox("Gender 1--> male || 0--> female",[0,1])
    age = st.slider("Age",20,100)
    heart_reat = st.slider("Heart rate",40,200)
    Systolic_blood_pressure = st.slider("Systolic blood pressure",70,250)
    Diastolic_blood_pressure = st.slider("Diastolic blood pressure",40,150)
    Blood_sugar = st.slider("Blood sugar",50,500)
    CK_MB = st.slider("CK-MB",0.0,50.0)
    Troponin = st.slider("Troponin",0.0,10.0)
    #

    if st.button("Predict") :
        prediction = [[gender,age,heart_reat,Systolic_blood_pressure,Diastolic_blood_pressure,Blood_sugar,CK_MB,Troponin]]
        probability = model.predict_proba(prediction)
        if model.predict(prediction)== 1  :
            st.error("The patient is likely to have a heart attack")
            st.error(
    f"Class 0 : {probability[0][0]*100:.2f}% || "
    f"Class 1 : {probability[0][1]*100:.2f}%"
)
        else :
            st.success("The patient is unlikely to have a heart attack")
            st.success(
    f"Class 0 : {probability[0][0]*100:.2f}% || "
    f"Class 1 : {probability[0][1]*100:.2f}%"
)
    

with t9 :
    st.subheader("How to mainpualit with a person he has heart attack")
    st.video(r"C:\Users\HP\OneDrive\Desktop\How to Help Someone Experiencing Cardiac Arrest (1).mp4")
    st.title("How to Prevent a Heart Attack")

    st.write("""
    A heart attack happens when blood flow to part of the heart is blocked.
    However, many heart attacks can be prevented by following healthy lifestyle habits.
    """)
    
    st.header("1. Eat a Healthy Diet")
    st.write("""
    Eat more fruits, vegetables, whole grains, and fish.
    Try to reduce foods that contain a lot of salt, sugar, and unhealthy fats.
    """)
    
    st.header("2. Exercise Regularly")
    st.write("""
    Physical activity improves heart health.
    It is recommended to exercise for at least 30 minutes a day such as walking, running, or cycling.
    """)
    
    st.header("3. Avoid Smoking")
    st.write("""
    Smoking damages blood vessels and increases the risk of heart disease.
    Quitting smoking greatly reduces the chance of having a heart attack.
    """)
    
    st.header("4. Maintain a Healthy Weight")
    st.write("""
    Being overweight increases the risk of heart problems.
    Maintaining a healthy weight helps reduce stress on the heart.
    """)
    
    st.header("5. Control Blood Pressure and Cholesterol")
    st.write("""
    High blood pressure and high cholesterol can damage arteries.
    Regular medical checkups help detect and control these problems early.
    """)
    
    st.header("6. Manage Stress")
    st.write("""
    High stress levels may affect heart health.
    Relaxation techniques such as meditation and deep breathing can help reduce stress.
    """)
    
    st.header("7. Get Enough Sleep")
    st.write("""
    Sleeping 7–8 hours per night helps the body and heart function properly.
    """)
    
    st.success("Healthy lifestyle habits can significantly reduce the risk of heart attack.")










    
