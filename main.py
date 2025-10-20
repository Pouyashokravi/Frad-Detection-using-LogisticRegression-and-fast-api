from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import nest_asyncio
from uvicorn import Config, Server

# بارگذاری مدل
model = joblib.load("fraud_model.joblib")  # اطمینان حاصل کنید که مدل در همان پوشه باشد

# ایجاد FastAPI app
app = FastAPI()

# تعریف ورودی داده‌ها با استفاده از Pydantic
class InputData(BaseModel):
    features: list

# تعریف مسیر پیش‌بینی
@app.post("/predict")
def predict(data: InputData):
    try:
        # تبدیل ورودی به فرمت مناسب برای مدل
        input_features = [data.features]
        # پیش‌بینی
        prediction = model.predict(input_features)
        # بازگشت نتیجه پیش‌بینی
        return {"prediction": prediction.tolist()}
    except Exception as e:
        return {"error": str(e)}

# اجرای سرور FastAPI در Jupyter Notebook
nest_asyncio.apply()  # رفع محدودیت برای Jupyter
config = Config(app=app, host="127.0.0.1", port=8000, log_level="info")
server = Server(config)
server.run()

