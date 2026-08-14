import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from PIL import Image

# إعداد الصفحة العامة
st.set_page_config(
    page_title="Telecom Customer Churn Intelligence System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# تحديد المسارات بمرونة
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
data_path = os.path.join(project_root, "data", "processed", "telco_cleaned.csv")
rules_path = os.path.join(project_root, "data", "processed", "association_rules.csv")
models_dir = os.path.join(project_root, "models")
reports_dir = os.path.join(project_root, "reports")

# تحميل النماذج والبيانات
@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(models_dir, "best_churn_model.pkl"))
    kmeans = joblib.load(os.path.join(models_dir, "kmeans_cluster_model.pkl"))
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(models_dir, "feature_names.pkl"))
    return model, kmeans, scaler, feature_names

@st.cache_data
def load_data():
    df_data = pd.read_csv(data_path)
    df_rules = pd.read_csv(rules_path) if os.path.exists(rules_path) else pd.DataFrame()
    return df_data, df_rules

model, kmeans, scaler, feature_names = load_artifacts()
df, rules_df = load_data()

# رأس الصفحة
st.title("📊 نظام تنقيب بيانات وسلوك عملاء الاتصالات")
st.markdown("**Telecom Customer Churn Analytics & Prediction System** | *End-to-End Data Mining Project*")
st.divider()

# القائمة العلوية للتبويبات الخمسة
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 1. نظرة عامة وتصفية البيانات",
    "📊 2. الرسوم البيانية والرؤى (EDA)",
    "🔮 3. التنبؤ بمغادرة عميل (Classification)",
    "🎯 4. شرائح العملاء (K-Means)",
    "🔗 5. قواعد الارتباط (Apriori)"
])

# ==========================================
# التبويب 1: نظرة عامة واستعراض البيانات
# ==========================================
with tab1:
    st.subheader("📌 المؤشرات الإحصائية الرئيسية (Key Metrics)")
    col1, col2, col3, col4 = st.columns(4)
    
    total_cust = len(df)
    churn_rate = (df['Churn'] == 'Yes').mean() * 100
    avg_monthly = df['MonthlyCharges'].mean()
    avg_tenure = df['tenure'].mean()
    
    col1.metric("إجمالي العملاء", f"{total_cust:,}")
    col2.metric("معدل المغادرة (Churn Rate)", f"{churn_rate:.1f}%", delta=f"-{churn_rate:.1f}%", delta_color="inverse")
    col3.metric("متوسط الفاتورة الشهرية", f"${avg_monthly:.2f}")
    col4.metric("متوسط مدة الاشتراك", f"{avg_tenure:.1f} شهراً")
    
    st.divider()
    st.subheader("🔍 استعراض وتصفية البيانات المنظفة")
    
    c1, c2, c3 = st.columns(3)
    contract_filter = c1.multiselect("تصفية حسب نوع العقد:", df['Contract'].unique(), default=df['Contract'].unique())
    internet_filter = c2.multiselect("تصفية حسب نوع الإنترنت:", df['InternetService'].unique(), default=df['InternetService'].unique())
    churn_filter = c3.multiselect("تصفية حسب حالة المغادرة:", df['Churn'].unique(), default=df['Churn'].unique())
    
    filtered_df = df[
        (df['Contract'].isin(contract_filter)) &
        (df['InternetService'].isin(internet_filter)) &
        (df['Churn'].isin(churn_filter))
    ]
    
    st.dataframe(filtered_df, use_container_width=True, height=350)
    st.caption(f"عدد السجلات المعروضة بعد التصفية: {len(filtered_df):,} عميلاً.")

# ==========================================
# التبويب 2: التحليلات والرسوم البيانية
# ==========================================
with tab2:
    st.subheader("📊 المخططات البيانية المستخرجة من التحليل الاستكشافي")
    
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.markdown("#### 1. توزيع المتغير المستهدف (Churn)")
        img1_path = os.path.join(reports_dir, "01_churn_distribution.png")
        if os.path.exists(img1_path):
            st.image(img1_path, use_container_width=True)
            
        st.markdown("#### 2. تأثير نوع العقد على المغادرة")
        img2_path = os.path.join(reports_dir, "02_churn_by_contract.png")
        if os.path.exists(img2_path):
            st.image(img2_path, use_container_width=True)
            
    with chart_col2:
        st.markdown("#### 3. تأثير الدعم الفني وخدمات الإنترنت")
        img3_path = os.path.join(reports_dir, "03_services_impact.png")
        if os.path.exists(img3_path):
            st.image(img3_path, use_container_width=True)
            
        st.markdown("#### 4. مصفوفة أقوى العوامل ارتباطاً")
        img5_path = os.path.join(reports_dir, "05_correlation_analysis.png")
        if os.path.exists(img5_path):
            st.image(img5_path, use_container_width=True)

# ==========================================
# التبويب 3: التنبؤ بمغادرة عميل
# ==========================================
with tab3:
    st.subheader("🔮 حاسبة الذكاء الاصطناعي للتنبؤ بمغادرة العميل (Churn Prediction)")
    st.markdown("أدخل بيانات العميل في النموذج أدناه، ثم اضغط على زر **توقع حالة العميل**:")
    
    with st.form("prediction_form"):
        f1, f2, f3 = st.columns(3)
        with f1:
            tenure_input = st.number_input("مدة الاشتراك بالأشهر (Tenure):", min_value=0, max_value=72, value=6)
            monthly_input = st.number_input("الفاتورة الشهرية بالدولار (Monthly Charges):", min_value=18.0, max_value=120.0, value=85.0)
            total_input = st.number_input("إجمالي المبالغ المدفوعة (Total Charges):", min_value=0.0, max_value=9000.0, value=float(tenure_input * monthly_input))
            contract_input = st.selectbox("نوع العقد (Contract):", ["Month-to-month", "One year", "Two year"])
            
        with f2:
            internet_input = st.selectbox("خدمة الإنترنت (Internet Service):", ["Fiber optic", "DSL", "No"])
            tech_support_input = st.selectbox("الدعم الفني (Tech Support):", ["No", "Yes", "No internet service"])
            online_sec_input = st.selectbox("الأمان عبر الإنترنت (Online Security):", ["No", "Yes", "No internet service"])
            payment_input = st.selectbox("طريقة الدفع (Payment Method):", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            
        with f3:
            paperless_input = st.selectbox("الفواتير الإلكترونية (Paperless Billing):", ["Yes", "No"])
            senior_input = st.selectbox("هل العميل من كبار السن؟ (Senior Citizen):", ["No", "Yes"])
            partner_input = st.selectbox("متزوج / لديه شريك؟ (Partner):", ["No", "Yes"])
            dependents_input = st.selectbox("لديه مُعالون؟ (Dependents):", ["No", "Yes"])
            
        submit_btn = st.form_submit_button("🚀 توقع حالة العميل فوراً", use_container_width=True)
        
    if submit_btn:
        raw_input = {
            'SeniorCitizen': 1 if senior_input == 'Yes' else 0,
            'tenure': tenure_input,
            'MonthlyCharges': monthly_input,
            'TotalCharges': total_input,
            'gender': 1,
            'Partner': 1 if partner_input == 'Yes' else 0,
            'Dependents': 1 if dependents_input == 'Yes' else 0,
            'PhoneService': 1,
            'PaperlessBilling': 1 if paperless_input == 'Yes' else 0,
            'MultipleLines_No phone service': 0,
            'MultipleLines_Yes': 1,
            'InternetService_Fiber optic': 1 if internet_input == 'Fiber optic' else 0,
            'InternetService_No': 1 if internet_input == 'No' else 0,
            'OnlineSecurity_No internet service': 1 if internet_input == 'No' else 0,
            'OnlineSecurity_Yes': 1 if online_sec_input == 'Yes' else 0,
            'OnlineBackup_No internet service': 1 if internet_input == 'No' else 0,
            'OnlineBackup_Yes': 0,
            'DeviceProtection_No internet service': 1 if internet_input == 'No' else 0,
            'DeviceProtection_Yes': 0,
            'TechSupport_No internet service': 1 if internet_input == 'No' else 0,
            'TechSupport_Yes': 1 if tech_support_input == 'Yes' else 0,
            'StreamingTV_No internet service': 1 if internet_input == 'No' else 0,
            'StreamingTV_Yes': 1,
            'StreamingMovies_No internet service': 1 if internet_input == 'No' else 0,
            'StreamingMovies_Yes': 1,
            'Contract_One year': 1 if contract_input == 'One year' else 0,
            'Contract_Two year': 1 if contract_input == 'Two year' else 0,
            'PaymentMethod_Credit card (automatic)': 1 if payment_input == 'Credit card (automatic)' else 0,
            'PaymentMethod_Electronic check': 1 if payment_input == 'Electronic check' else 0,
            'PaymentMethod_Mailed check': 1 if payment_input == 'Mailed check' else 0,
            'tenure_group_Tenure_13-24_Months': 1 if (12 < tenure_input <= 24) else 0,
            'tenure_group_Tenure_25-48_Months': 1 if (24 < tenure_input <= 48) else 0,
            'tenure_group_Tenure_49-72_Months': 1 if (48 < tenure_input <= 72) else 0
        }
        
        input_df = pd.DataFrame([raw_input])
        for col in feature_names:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[feature_names]
        
        num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
        input_df[num_cols] = scaler.transform(input_df[num_cols])
        
        pred = model.predict(input_df)[0]
        prob = np.take(model.predict_proba(input_df), 1, axis=1)[0]
        
        st.divider()
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            if pred == 1:
                st.error(f"⚠️ **النتيجة: العميل معرض للمغادرة!**")
                st.metric("احتمالية المغادرة (Risk Probability)", f"{prob * 100:.1f}%")
            else:
                st.success(f"✅ **النتيجة: العميل مستمر ومستقر.**")
                st.metric("احتمالية البقاء (Loyalty Probability)", f"{(1 - prob) * 100:.1f}%")
                
        with res_col2:
            st.markdown("#### 💡 التوصيات الذكية المقترحة للاحتفاظ بالعميل:")
            if pred == 1:
                if contract_input == "Month-to-month":
                    st.warning("• العميل على عقد شهري: قدم له خصماً بنسبة 15% للتحويل إلى عقد سنوي.")
                if tech_support_input == "No":
                    st.warning("• العميل يفتقر للدعم الفني: اعرض عليه تجربة مجانية لخدمة الدعم الفني المخصص.")
                if payment_input == "Electronic check":
                    st.warning("• اقترح تفعيل الدفع التلقائي بالبطاقة لتفادي عوائق الدفع اليدوي.")
            else:
                st.info("• العميل في حالة ولاء جيدة: يمكن ترشيح باقات إضافية (Cross-selling) ومكافآت ولاء.")

# ==========================================
# التبويب 4: شرائح العملاء (K-Means)
# ==========================================
with tab4:
    st.subheader("🎯 تقسيم العملاء إلى شرائح سلوكية (Customer Segmentation - K-Means)")
    
    seg_col1, seg_col2 = st.columns(2)
    
    with seg_col1:
        st.markdown("#### وصف المجموعات المكتشفة:")
        st.markdown("""
        * **الشريحة A (العملاء القدامى - إنفاق عالي):** مدة اشتراك طويلة وفواتير مرتفعة (أعلى ولاء وأكبر قيمة مالية).
        * **الشريحة B (العملاء الجدد - إنفاق معتدل):** مشتركون جدد يحتاجون متابعة مكثفة لمنع مغادرتهم.
        * **الشريحة C (العملاء الاقتصاديون):** فواتير منخفضة واشتراكات أساسية (حساسية عالية للسعر).
        """)
        
    with seg_col2:
        img8_path = os.path.join(reports_dir, "08_customer_clusters.png")
        if os.path.exists(img8_path):
            st.image(img8_path, use_container_width=True)

# ==========================================
# التبويب 5: قواعد الارتباط (Apriori)
# ==========================================
with tab5:
    st.subheader("🔗 قواعد الارتباط المستخرجة بخوارزمية Apriori (Association Rules)")
    st.markdown("توضح القواعد التالية السلوكيات والخدمات المشتركة الأكثر ارتباطاً بمغادرة العملاء (مرتبة حسب معامل الرفع **Lift**):")
    
    if not rules_df.empty:
        st.dataframe(rules_df, use_container_width=True)
        st.info("💡 **دليل قراءة المقاييس:**\n"
                "* **Support (الدعم):** نسبة تواجد هذه الحزمة بين جميع العملاء في قاعدة البيانات.\n"
                "* **Confidence (الثقة):** نسبة احتمال حدوث المغادرة عند اشتراك العميل في هذه الحزمة المحددة.\n"
                "* **Lift (معامل الرفع):** قوة الارتباط؛ كلما زادت القيمة عن 1 دلت على ارتباط سببي قوي جداً.")
    else:
        st.warning("⚠️ ملف قواعد الارتباط غير موجود.")