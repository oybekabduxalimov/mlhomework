from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import joblib

model, class_names = joblib.load("iris_model.pkl")

app = FastAPI()

app.mount('/static', StaticFiles(directory = 'static'), name = 'static')

class IrisData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

images = {
    'setosa': '/static/setosa.png',
    'versicolor': '/static/versicolor.png',
    'virginica': '/static/virginica.png'
}

@app.post('/predict')
def predict_iris(data: IrisData):
    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    prediction = model.predict(features)[0]
    predicted_class = class_names[prediction]
    return {
        'predicted_species': predicted_class,
        'image_url': images[predicted_class]
    }

@app.get('/', response_class = HTMLResponse)
def form_page():
    return """
    <html>
        <head>
            <title>Iris Prediction</title>
        </head>
        <body style="font-family:Arial; margin:50px;">
            <h2>Iris Flower Classifier 🌸</h2>
            <form onsubmit="predict(event)">
                Sepal Length: <input type="number" step="any" id="sepal_length" required><br><br>
                Sepal Width: <input type="number" step="any" id="sepal_width" required><br><br>
                Petal Length: <input type="number" step="any" id="petal_length" required><br><br>
                Petal Width: <input type="number" step="any" id="petal_width" required><br><br>
                <button type="submit">Predict</button>
            </form>
            <h3 id="result"></h3>
            <img id="flower_img" src="" style="max-width:300px; margin-top:20px; display:none;">

            <script>
                async function predict(event) {
                    event.preventDefault();
                    let data = {
                        sepal_length: parseFloat(document.getElementById("sepal_length").value),
                        sepal_width: parseFloat(document.getElementById("sepal_width").value),
                        petal_length: parseFloat(document.getElementById("petal_length").value),
                        petal_width: parseFloat(document.getElementById("petal_width").value)
                    };
                    let response = await fetch("/predict", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(data)
                    });
                    let result = await response.json();
                    document.getElementById("result").innerText = "Predicted Species: " + result.predicted_species;
                    let img = document.getElementById("flower_img");
                    img.src = result.image_url;
                    img.style.display = "block";
                }
            </script>
        </body>
    </html>
    """