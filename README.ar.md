# توقّع أسعار سيارات أودي المستعملة

[English](README.md) | **العربية**

مشروع بيتوقّع سعر سيارة أودي مستعملة (بالجنيه الإسترليني) من الموديل والعمر وعدد الكيلومترات وضريبة الطريق واستهلاك الوقود وسعة الموتور ونوع الوقود وناقل الحركة. بيقارن خمس نماذج انحدار بالـ cross-validation وبيعرض الخطأ الحقيقي بالجنيه.

![السعر المتوقع مقابل الفعلي](results/predicted_vs_actual.png)

## النتائج

على بيانات الاختبار (2,103 سيارة ماتدرّبش عليها النموذج ولا اتضبط عليها):

| النموذج | MAE (جنيه) | RMSE (جنيه) | R² | MAPE |
| --- | ---: | ---: | ---: | ---: |
| Random forest | 1,633 | 2,517 | 0.957 | 7.4% |
| Gradient boosting (مضبوط) | 1,568 | 2,691 | 0.951 | 6.9% |
| Decision tree | 2,022 | 2,998 | 0.940 | 9.4% |
| Gradient boosting (افتراضي) | 1,713 | 3,065 | 0.937 | 7.4% |
| Ridge regression | 2,107 | 3,075 | 0.937 | 9.3% |
| خط أساس (دايمًا السعر الوسيط) | 8,341 | 12,600 | -0.066 | 39.6% |

- التوقع العادي غلطه حوالي 1,600 جنيه (حوالي 7%)، بينما تخمين السعر الوسيط غلطه حوالي 8,300 جنيه.
- السعر بيتحدد أساسًا بعمر السيارة وسعة الموتور واستهلاك الوقود، وبعدها الكيلومترات والموديل.
- النموذج أقل دقة (بالجنيه) في الموديلات الأغلى زي Q7 وA7 وA8.
- النسخة الأولى من المشروع كانت بتمسح 42% من الصفوف بطريقة IQR، وكل السيارات الغالية كانت بتتمسح. النموذج ده كان شكله كويس على اختباره السهل (MAE 1,371) لكن على السوق الحقيقي الـ R² بينزل لـ 0.68. التفاصيل في القسم 8 من النوت بوك.

نتائج الـ cross-validation في [`results/cv_results.csv`](results/cv_results.csv) ونتائج الاختبار في [`results/test_results.csv`](results/test_results.csv).

## الطريقة باختصار

1. التنظيف: حذف 103 صف مكرر و52 سيارة سعة موتورها 0، وإزالة المسافات من النصوص. من غير حذف للقيم الشاذة.
2. التقسيم 80/20 الأول. الـ scaling والـ one-hot encoding جوه `Pipeline` عشان مفيش تسريب من بيانات الاختبار.
3. النموذج بيتوقّع `log(price)` ويرجّعه لجنيه (السعر منحرف لليمين).
4. مقارنة النماذج بـ 5-fold cross-validation، وضبط الـ forest والـ gradient boosting بـ randomized search، وبعدين اختبار واحد على بيانات الاختبار.

تفاصيل أكتر: [docs/methodology.md](docs/methodology.md) (بالإنجليزي).

## البيانات

[`data/audi.csv`](data/audi.csv): 10,668 إعلان لسيارات أودي مستعملة (حتى موديل 2020) فيها `model` و`year` و`price` و`transmission` و`mileage` و`fuelType` و`tax` و`mpg` و`engineSize`. المصدر: النسخة الأصلية ماسجلتوش، لكن الأعمدة مطابقة لمجموعة "100,000 UK Used Car Data set" على Kaggle (ملف Audi) وغالبًا منها.

## هيكل المشروع

```
audi-car-price-prediction/
├── data/audi.csv
├── notebooks/01_audi_price_prediction.ipynb   # متنفّذ والمخرجات ظاهرة
├── src/audi_price.py                          # الـ pipeline كامل وبيشتغل لوحده
├── results/                                   # المقاييس والرسم
├── docs/methodology.md
├── requirements.txt
└── README.md / README.ar.md
```

## التشغيل

```bash
git clone https://github.com/Ibrahim-Al-Jid/audi-car-price-prediction.git
cd audi-car-price-prediction
pip install -r requirements.txt
python src/audi_price.py          # حوالي دقيقة، وبيحدّث results/
jupyter notebook notebooks/01_audi_price_prediction.ipynb
```

## الحدود والخطوات الجاية

- البيانات لقطة واحدة من السوق (سيارات لحد 2020) من غير فئة الموديل (trim) أو الإضافات أو الحالة، وصفوف قليلة للموديلات الفاخرة النادرة. لازم إعادة التدريب على بيانات حديثة قبل الاستخدام الفعلي في التسعير.
- الجاي: ميزات الـ trim والحالة، target encoding للموديل، quantile regression لمدى السعر، وتطبيق Streamlit صغير.

## المؤلف

من تنفيذ [إبراهيم حمدي](https://github.com/Ibrahim-Al-Jid). [زينب أحمد](https://github.com/ZeinbAhmed21) collaborator في الريبو.

جزء من مشاريعي في تعلّم الآلة، شوف [Machine-Learning-Portfolio](https://github.com/Ibrahim-Al-Jid/Machine-Learning-Portfolio).

مرخّص تحت [MIT License](LICENSE).
