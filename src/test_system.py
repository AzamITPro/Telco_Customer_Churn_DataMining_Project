import os
import pandas as pd
import numpy as np
import joblib

print("=" * 65)
print("         🧪 بدء الاختبارات الآلية الشاملة للنظام (System Testing)")
print("=" * 65)

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
models_dir = os.path.join(project_root, "models")
data_dir = os.path.join(project_root, "data", "processed")

# الاختبار 1: التحقق من وجود كافة ملفات النماذج والبيانات
print("\n[Test 1] التحقق من اكتمال وجود الملفات والنماذج:")
required_files = [
    os.path.join(data_dir, "telco_cleaned.csv"),
    os.path.join(data_dir, "X_train.csv"),
    os.path.join(models_dir, "best_churn_model.pkl"),
    os.path.join(models_dir, "kmeans_cluster_model.pkl"),
    os.path.join(models_dir, "scaler.pkl"),
    os.path.join(models_dir, "feature_names.pkl")
]

all_passed = True
for f in required_files:
    if os.path.exists(f):
        print(f"  ✅ موجود: {os.path.basename(f)}")
    else:
        print(f"  ❌ مفقود: {os.path.basename(f)}")
        all_passed = False

assert all_passed, "❌ فشل الاختبار: بعض الملفات الأساسية مفقودة!"

# تحميل النماذج
model = joblib.load(os.path.join(models_dir, "best_churn_model.pkl"))
kmeans = joblib.load(os.path.join(models_dir, "kmeans_cluster_model.pkl"))
scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
feature_names = joblib.load(os.path.join(models_dir, "feature_names.pkl"))

# الاختبار 2: تجربة عميل عالي الخطورة (High-Risk Profile)
print("\n[Test 2] اختبار التنبؤ لعميل عالي الخطورة (عقد شهري، فاتورة عالية، بدون دعم):")
high_risk_client = pd.DataFrame([0] * len(feature_names), index=feature_names).T
high_risk_client['tenure'] = 1
high_risk_client['MonthlyCharges'] = 110.0
high_risk_client['TotalCharges'] = 110.0
high_risk_client['InternetService_Fiber optic'] = 1
high_risk_client['PaymentMethod_Electronic check'] = 1

high_risk_scaled = high_risk_client.copy()
high_risk_scaled[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(high_risk_client[['tenure', 'MonthlyCharges', 'TotalCharges']])

prob_high = np.take(model.predict_proba(high_risk_scaled), 1, axis=1)[0]
print(f"  📊 احتمالية مغادرة العميل الخطر: {prob_high:.1%}")
assert prob_high > 0.5, "❌ منطق التنبؤ غير سليم للعميل عالي الخطورة!"
print("  ✅ نجاح التنبؤ للعميل عالي الخطورة (احتمالية مغادرة مرتفعة كما هو متوقع).")

# الاختبار 3: تجربة عميل منخفض الخطورة ومستقر (Loyal Stable Profile)
print("\n[Test 3] اختبار التنبؤ لعميل وفي ومنخفض الخطورة (عقد سنتين، اشتراك 60 شهراً، دعم فني متوفر):")
loyal_client = pd.DataFrame([0] * len(feature_names), index=feature_names).T
loyal_client['tenure'] = 60
loyal_client['MonthlyCharges'] = 45.0
loyal_client['TotalCharges'] = 2700.0
loyal_client['Contract_Two year'] = 1
loyal_client['TechSupport_Yes'] = 1
loyal_client['OnlineSecurity_Yes'] = 1

loyal_scaled = loyal_client.copy()
loyal_scaled[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(loyal_client[['tenure', 'MonthlyCharges', 'TotalCharges']])

prob_loyal = np.take(model.predict_proba(loyal_scaled), 1, axis=1)[0]
print(f"  📊 احتمالية مغادرة العميل الوفي: {prob_loyal:.1%}")
assert prob_loyal < 0.3, "❌ منطق التنبؤ غير سليم للعميل الوفي!"
print("  ✅ نجاح التنبؤ للعميل الوفي (احتمالية مغادرة منخفضة واستقرار تام).")

print("\n" + "=" * 65)
print("     🎉 جميع الاختبارات الـ 3 اجتازت بنجاح 100%! النظام جاهز تماماً.")
print("=" * 65)