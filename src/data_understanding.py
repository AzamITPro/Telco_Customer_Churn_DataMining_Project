import os
import pandas as pd
import numpy as np

# 1. تحديد مسار الملف وقراءة البيانات
file_path = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
df = pd.read_csv(file_path)

print("=" * 65)
print("             1. الأبعاد العامة للبيانات (Dataset Shape)")
print("=" * 65)
print(f"عدد الصفوف (العملاء): {df.shape[0]:,}")
print(f"عدد الأعمدة (الخصائص): {df.shape}")

print("\n" + "=" * 65)
print("             2. عينة من أول 3 صفوف (First 3 Rows)")
print("=" * 65)
print(df.head(3).T)  # استخدام .T لتدوير العرض لسهولة القراءة في الشاشة

print("\n" + "=" * 65)
print("             3. أنواع البيانات وعدد القيم غير الفارغة (Data Types)")
print("=" * 65)
print(df.info())

print("\n" + "=" * 65)
print("             4. توزيع المتغير المستهدف (Target: Churn Distribution)")
print("=" * 65)
churn_counts = df['Churn'].value_counts()
churn_percentage = df['Churn'].value_counts(normalize=True) * 100
target_summary = pd.DataFrame({
    'عدد العملاء (Count)': churn_counts,
    'النسبة المئوية (%)': churn_percentage.round(2)
})
print(target_summary)

print("\n" + "=" * 65)
print("             5. فحص مبدئي للمتغيرات الرقمية (Numerical Summary)")
print("=" * 65)
print(df.describe())

print("\n" + "=" * 65)
print("             6. كشف القيم الفارغة المخفية (Blank Spaces Check)")
print("=" * 65)
# فحص هل توجد مسافات بيضاء خفية في عمود TotalCharges
blank_total_charges = (df['TotalCharges'] == ' ').sum()
print(f"عدد الفراغات المخفية في عمود TotalCharges: {blank_total_charges}")
print("=" * 65)