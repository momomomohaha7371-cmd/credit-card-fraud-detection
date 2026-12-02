# ==================================================
#  نموذج كشف الاحتيال المالي باستخدام LightGBM + Optuna
# الهدف: رفع Recall إلى >80%
# ==================================================

# !pip install lightgbm shap optuna imbalanced-learn pandas numpy matplotlib seaborn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import classification_report, precision_recall_curve, average_precision_score, recall_score, precision_score
from imblearn.combine import SMOTETomek
import lightgbm as lgb
import shap
import optuna
from optuna.samplers import TPESampler
import joblib
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# إعدادات محسنة
# ==================================================
N_TRIALS = 100                # زيادة عدد المحاولات
N_FOLDS = 3
SAMPLING_STRATEGY = 0.5      # رفع نسبة الاحتيال المصطنع إلى 50% من الطبيعي
TARGET_RECALL = 0.79         # نريد اكتشاف 79% من الاحتيال
RESUME_STUDY = True
STUDY_DB_NAME = "optuna_fraud_improved.db"
global_iso_forest = None
global_kmeans = None

# ==================================================
# 1. تحميل البيانات وتقسيمها بشكل نظيف (بدون تسريب)
# ==================================================
df_raw = pd.read_csv('creditcard.csv')

X_temp = df_raw.drop('Class', axis=1)
y_temp = df_raw['Class']

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
)

print(f"تدريب: {X_train.shape}, تحقق: {X_val.shape}, اختبار: {X_test.shape}")

# ==================================================
# 2. بناء ميزات متقدمة (بما فيها تفاعلية)
# ==================================================
# ==================================================
# الدالة المطورة (تُضاف بدلاً من القديمة)
# ==================================================
def build_advanced_features(X, fit_quantile=False, amount_quantile=None):
    global global_iso_forest, global_kmeans
    df = X.copy()
   
    # --- 1. الميزات الأساسية (الموجودة بالفعل) ---
    df['Hour'] = (df['Time'] / 3600) % 24
    df['Day_of_week'] = (df['Time'] / (3600*24)) % 7
    df['Time_Sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
    df['Time_Cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
    df['Amount_Log'] = np.log1p(df['Amount'])
   
    # --- 2. الميزات الجديدة (المستوى الأول: تربيعات وتفاعلات V-V) ---
    df['V14_sq'] = df['V14'] ** 2
    df['V4_sq']  = df['V4'] ** 2
    df['V14_V4'] = df['V14'] * df['V4']
    df['V14_V10'] = df['V14'] * df['V10']
    df['V4_V10']  = df['V4'] * df['V10']
   
    # --- 3. الميزات الجديدة (تقسيم الوقت إلى أرباع فئوية) ---
    hour_series = (df['Time'] / 3600) % 24
    df['Time_Quadrant'] = pd.cut(
        hour_series,
        bins=[0, 6, 12, 18, 24],
        labels=['0', '1', '2', '3'],
        include_lowest=True
    ).astype(int)  # LightGBM يتعامل معها كـ categorical مباشرة
   
    # --- 4. الميزات الجديدة (Isolation Forest + KMeans - المستوى الثاني) ---
    # نختار ميزات PCA + المبلغ اللوغاريتمي لتدريب النماذج غير الخاضعة للإشراف
    unsup_features = [f'V{i}' for i in range(1, 29)] + ['Amount_Log']
    X_unsup = df[unsup_features]
   
    if fit_quantile:
        # ---------- مرحلة التدريب (تُنفذ مرة واحدة على X_train) ----------
        # حساب الـ Quantile الخاص بالمبلغ (كما في الكود الأصلي)
        amount_99 = df['Amount'].quantile(0.99)
       
        # تدريب Isolation Forest
        global_iso_forest = IsolationForest(
            n_estimators=100,
            contamination=0.01,  # نفترض أن 1% من البيانات شاذة
            random_state=42
        )
        global_iso_forest.fit(X_unsup)
        df['IF_Score'] = global_iso_forest.decision_function(X_unsup)
       
        # تدريب KMeans (12 عنقود)
        global_kmeans = KMeans(
            n_clusters=12,
            random_state=42,
            n_init=10
        )
        global_kmeans.fit(X_unsup)
        distances = global_kmeans.transform(X_unsup)
        df['Cluster_Distance'] = np.min(distances, axis=1)
       
        # ميزات المبلغ (الموجودة سابقاً)
        df['Amount_High'] = (df['Amount'] > amount_99).astype(int)
        df['V14_x_Amount'] = df['V14'] * df['Amount_Log']
        df['V4_x_Amount']  = df['V4']  * df['Amount_Log']
        df['V8_x_Amount']  = df['V8']  * df['Amount_Log']
       
        # حذف الأعمدة الأصلية وإرجاع البيانات مع الـ Quantile
        return df.drop(['Time', 'Amount'], axis=1), amount_99
   
    else:
        # ---------- مرحلة التحويل (تُنفذ على X_val و X_test) ----------
        # استخدام النماذج المدربة مسبقاً (مع التحقق من وجودها)
        if global_iso_forest is not None:
            df['IF_Score'] = global_iso_forest.decision_function(X_unsup)
            distances = global_kmeans.transform(X_unsup) # type: ignore
            df['Cluster_Distance'] = np.min(distances, axis=1)
        else:
            # في حالة تشغيل الكود بدون تدريب مسبق (حماية احتياطية)
            df['IF_Score'] = 0
            df['Cluster_Distance'] = 0
       
        # ميزات المبلغ (باستخدام الـ Quantile المحفوظ من التدريب)
        df['Amount_High'] = (df['Amount'] > amount_quantile).astype(int)
        df['V14_x_Amount'] = df['V14'] * df['Amount_Log']
        df['V4_x_Amount']  = df['V4']  * df['Amount_Log']
        df['V8_x_Amount']  = df['V8']  * df['Amount_Log']
       
        # حذف الأعمدة الأصلية وإرجاع البيانات فقط
        return df.drop(['Time', 'Amount'], axis=1)
# بناء الميزات على التدريب (حساب الكوانتايل)
X_train_feat, amount_99 = build_advanced_features(X_train, fit_quantile=True)
X_val_feat = build_advanced_features(X_val, fit_quantile=False, amount_quantile=amount_99)
X_test_feat = build_advanced_features(X_test, fit_quantile=False, amount_quantile=amount_99)

feature_names = X_train_feat.columns.tolist()
print("عدد الميزات الجديدة:", len(feature_names))
print("الميزات المضافة: V14_x_Amount, V4_x_Amount, V8_x_Amount")

# ==================================================
# 3. تطبيع RobustScaler
# ==================================================
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_feat)
X_val_scaled = scaler.transform(X_val_feat)
X_test_scaled = scaler.transform(X_test_feat)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names)
X_val_scaled = pd.DataFrame(X_val_scaled, columns=feature_names)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names)

# ==================================================
# 4. دالة الهدف لـ Optuna مع SMOTETomek داخل CV
# ==================================================
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 150, 400),
        'max_depth': trial.suggest_int('max_depth', 4, 9),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.08, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.9),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 5.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 5.0, log=True),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 40),
        'scale_pos_weight': scale_pos_weight,
        'random_state': 42,
        'verbose': -1
    }
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    auc_pr_scores = []
    for train_idx, val_idx in skf.split(X_train_scaled, y_train):
        X_tr_fold = X_train_scaled.iloc[train_idx] # type: ignore
        X_val_fold = X_train_scaled.iloc[val_idx] # type: ignore
        y_tr_fold = y_train.iloc[train_idx]
        y_val_fold = y_train.iloc[val_idx]
        # SMOTETomek بنسبة أعلى
        smt = SMOTETomek(random_state=42, sampling_strategy=SAMPLING_STRATEGY) # type: ignore
        X_tr_res, y_tr_res = smt.fit_resample(X_tr_fold, y_tr_fold) # type: ignore
        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr_res, y_tr_res,
                  eval_set=[(X_val_fold, y_val_fold)],
                  eval_metric='auc',
                  callbacks=[lgb.early_stopping(20, verbose=False)])
        proba = model.predict_proba(X_val_fold)[:, 1] # type: ignore
        auc_pr_scores.append(average_precision_score(y_val_fold, proba))
    return np.mean(auc_pr_scores)

# ==================================================
# 5. تشغيل Optuna مع الاستئناف
# ==================================================
if RESUME_STUDY:
    storage_url = f"sqlite:///{STUDY_DB_NAME}"
    try:
        study = optuna.load_study(study_name="fraud_study_improved", storage=storage_url, sampler=TPESampler(seed=42))
        print(f"✅ استئناف الدراسة. المحاولات السابقة: {len(study.trials)}")
    except:
        study = optuna.create_study(study_name="fraud_study_improved", storage=storage_url,
                                    direction='maximize', sampler=TPESampler(seed=42))
else:
    study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))

remaining = max(0, N_TRIALS - len(study.trials))
if remaining > 0:
    study.optimize(objective, n_trials=remaining, show_progress_bar=True) # type: ignore

# ==================================================
# 6. تدريب النموذج النهائي بكامل التدريب (مع SMOTETomek)
# ==================================================
best_params = study.best_params
best_params['scale_pos_weight'] = scale_pos_weight
best_params['random_state'] = 42
best_params['verbose'] = -1

print("\nأفضل المعاملات المحسنة:")
for k, v in best_params.items():
    print(f"  {k}: {v}")

# تطبيق SMOTETomek على كامل التدريب بنفس الاستراتيجية
smt_final = SMOTETomek(random_state=42, sampling_strategy=SAMPLING_STRATEGY) # type: ignore
X_train_res, y_train_res = smt_final.fit_resample(X_train_scaled, y_train) # type: ignore

final_model = lgb.LGBMClassifier(**best_params)
final_model.fit(X_train_res, y_train_res)

# ==================================================
# 7. إيجاد عتبة تحقق Recall المستهدف على Validation
# ==================================================
y_val_proba = final_model.predict_proba(X_val_scaled)[:, 1] # type: ignore
precision_val, recall_val, thresholds_val = precision_recall_curve(y_val, y_val_proba)
# نجد أقرب عتبة تحقق Recall المستهدف (أو أكبر)
idx = np.argmin(np.abs(recall_val - TARGET_RECALL))
target_threshold = thresholds_val[idx]
print(f"\nعتبة تحقيق Recall {TARGET_RECALL*100:.0f}% على Validation = {target_threshold:.4f}")
print(f"عند هذه العتبة: Precision={precision_val[idx]:.4f}, Recall={recall_val[idx]:.4f}")

# تطبيق العتبة على Validation (للتأكد)
y_val_pred = (y_val_proba >= target_threshold).astype(int)
print("\n=== أداء النموذج على مجموعة التحقق (بعد تطبيق العتبة المستهدفة) ===")
print(classification_report(y_val, y_val_pred, target_names=['غير احتيال', 'احتيال']))

# ==================================================
# 8. التقييم النهائي على مجموعة الاختبار (لم تُستخدم أبداً)
# ==================================================
y_test_proba = final_model.predict_proba(X_test_scaled)[:, 1] # type: ignore
y_test_pred = (y_test_proba >= target_threshold).astype(int)

print("\n" + "="*60)
print("التقييم النهائي على بيانات الاختبار (غير المرئية سابقاً)")
print("="*60)
print(classification_report(y_test, y_test_pred, target_names=['غير احتيال', 'احتيال']))
test_auc_pr = average_precision_score(y_test, y_test_proba)
test_recall = recall_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
print(f"AUC-PR على الاختبار: {test_auc_pr:.4f}")
print(f"Recall على الاختبار: {test_recall:.4f}")
print(f"Precision على الاختبار: {test_precision:.4f}")

# ==================================================
# 9. مقارنة مع النموذج القديم (إذا كنت تريد الاحتفاظ بالمعاملات السابقة)
# ==================================================
# يمكنك إلغاء التعليق أدناه لتقييم نموذج baseline من تجربتك السابقة
# old_params = {'n_estimators': 183, 'max_depth': 8, 'learning_rate': 0.01, ...}  # أدخل معاملاتك
# old_model = lgb.LGBMClassifier(**old_params)
# old_model.fit(X_train_res, y_train_res)  # أو بدون SMOTETomek
# y_old_proba = old_model.predict_proba(X_test_scaled)[:, 1]
# print("\nمقارنة مع النموذج القديم: Recall =", recall_score(y_test, (y_old_proba >= 0.5).astype(int)))

# ==================================================
# 10. SHAP لتفسير الميزات الجديدة
# ==================================================
X_test_sample = X_test_scaled.sample(n=500, random_state=42)
explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_test_sample)
if isinstance(shap_values, list):
    shap_vals = shap_values[1]
else:
    shap_vals = shap_values

plt.figure(figsize=(12, 8))
shap.summary_plot(shap_vals, X_test_sample, feature_names=feature_names, show=False)
plt.title("SHAP Summary - النموذج المحسن (مع ميزات تفاعلية)")
plt.tight_layout()
plt.show()

# ==================================================
# 11. حفظ النموذج والأدوات
# ==================================================
joblib.dump(final_model, 'lgb_improved_recall.pkl')
joblib.dump(scaler, 'scaler_improved.pkl')
joblib.dump(target_threshold, 'threshold_improved.pkl')
print("\n✅ تم حفظ النموذج المحسن والعتبة الجديدة.")

# ==================================================
# 12. دالة التنبؤ النهائية
# ==================================================
def predict_fraud_improved(new_data):
    if isinstance(new_data, list):
        new_data = pd.DataFrame([new_data], columns=X_train_feat.columns)
    # تطبيق نفس تحويل الميزات (ملاحظة: يجب أن يحتوي new_data على Time و Amount أصليين)
    # لكن هنا نفترض أن new_data يحتوي على الأعمدة المطلوبة بعد التحويل (لتجنب التعقيد)
    new_scaled = scaler.transform(new_data)
    proba = final_model.predict_proba(new_scaled)[0][1] # type: ignore
    pred = int(proba >= target_threshold)
    print(f"احتمالية الاحتيال: {proba:.4f} -> {'احتيال' if pred else 'طبيعي'}")
    return pred, proba