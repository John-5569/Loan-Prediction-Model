from fastapi import FastAPI
from pydantic import BaseModel
import pickle ,numpy as np
model=pickle.load(open("model.pkl","rb"))

app=FastAPI()

@app.get("/")
def hello():
    return {"message":"Loan prediction Model"}


class LoanDetails(BaseModel):
    Gender:str
    Married:str
    Dependents:int
    Education:str
    Self_Employed:str
    ApplicantIncome:float
    CoapplicantIncome:float
    LoanAmount:float
    Loan_Amount_Term:float
    Credit_History:float
    Property_Area:str


@app.post("/predict")
def predict(data: LoanDetails):
    Gender = 1 if data.Gender == "Male" else 0
    Married = 1 if data.Married == "Yes" else 0
    Education = 1 if data.Education == "Graduate" else 0
    Self_Employed = 1 if data.Self_Employed == "Yes" else 0

    Property_Area = {
        "Urban": 2,
        "Semiurban": 1,
        "Rural": 0
    }[data.Property_Area]

    input_data = np.array([[
        Gender,
        Married,
        data.Dependents,
        Education,
        Self_Employed,
        data.ApplicantIncome,
        data.CoapplicantIncome,
        data.LoanAmount,
        data.Loan_Amount_Term,
        data.Credit_History,
        Property_Area
    ]])

    pred=model.predict(input_data)[0]

    return {"message":f"The candidate is {"'eligible'" if pred==1 else "'not eligible'" } to take loan ."}