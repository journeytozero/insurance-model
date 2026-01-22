import gradio as gr
import pandas as pd
import pickle
import numpy as np

# load the model
with open("insurance_gb_pipeline.pkl", "rb")as file:
    model = pickle.load(file)

# main logic
def pred_charges(age, sex, bmi, children, smoker, region):

    # manual encoding
    # sex = 1 if sex == "Male" else 0
    # smoker = 1 if smoker == "Yes" else 0

    input_df = pd.DataFrame([[
        age, sex, bmi, children, smoker, region
    ]], columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region'])

    prediction = model.predict(input_df)[0]

    return f"Predicted Insurance Charge : {np.clip(prediction, 999, 99999):.2f}"


    
inputs = [
    gr.Number(value=25, label="Age"),
    gr.Radio(["Male", "Female"], label="Gender"),
    gr.Number(value=22.0, label="BMI"),
    gr.Number(value=0, label="Children"),
    gr.Dropdown(["Yes", "No"], label="Smoker"),
    gr.Dropdown(["Southwest", "Southeast", "Northwest", "Northeast"],label="Region")
]

# Interface

app = gr.Interface(
    fn = pred_charges,
    inputs=inputs,
    outputs="text",
    title="Charge Predictor"
)

# launch
app.launch(share=True)