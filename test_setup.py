import os
import pandas as pd
import numpy as np
import sklearn
import streamlit
import matplotlib
import seaborn

print("=" * 55)
print("  فحص بيئة العمل والمكتبات بنجاح!")
print("=" * 55)
print(f"1. إصدار Pandas:       {pd.__version__}")
print(f"2. إصدار Scikit-learn:  {sklearn.__version__}")
print(f"3. إصدار Streamlit:     {streamlit.__version__}")
print(f"4. إصدار Matplotlib:    {matplotlib.__version__}")
print(f"5. إصدار Seaborn:       {seaborn.__version__}")

# التحقق من وجود ملف البيانات في مكانه
data_path = os.path.join("data", "raw", "Telco-Customer-Churn.csv")

print("-" * 55)
if os.path.exists(data_path):
    df = pd.read_csv(data_path)
    print(" تم العثور على ملف البيانات بنجاح!")
    print(f" أبعاد البيانات: {df.shape[0]} صفاً و {df.shape[1]} عموداً.")
else:
    print(f"❌ تنبيه: لم يتم العثور على الملف في المسار: {data_path}")
    print("يرجى التأكد من وضع الملف داخل مجلد data/raw وتسميته Telco-Customer-Churn.csv")
print("=" * 55)