from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os
import uvicorn
from pathlib import Path
from fastapi.responses import FileResponse


app = FastAPI()

model_path = os.path.join(os.path.dirname(__file__),'model/model.joblib')
model= joblib.load(model_path)

class Iris(BaseModel):
    sepal_length:float

@app.post("/predict")
def predict(data:Iris):
    prediction = model.predict([[data.sepal_length]])
    if prediction[0]==0:
        return {"prediction":"setosa"}
    elif prediction[0]==1:
        return {"prediction":"versicolor"}
    else:
        return {"prediction":"virginica"}

# @app.get("/iris")
# def iris_page():
#     return FileResponse(Path(__file__).with_name("index.html"))

@app.get("/iris")
def iris_page():
    html_path = Path(__file__).resolve().parent / "ui" / "index.html"
    return FileResponse(html_path)


if __name__=="__main__":
    uvicorn.run(app,host="0.0.0.0",port=8000)