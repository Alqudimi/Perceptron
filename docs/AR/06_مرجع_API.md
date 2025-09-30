# مرجع API الكامل

## 📚 نظرة عامة

هذا المرجع يحتوي على توثيق كامل لجميع الفئات والدوال في المكتبة.

## 🎨 الفئة الرئيسية: Perceptron

### الموقع
```python
from advanced_perceptron import Perceptron
```

### البناء (Constructor)
```python
Perceptron(
    num_inputs: int,
    learning_rate: float = 0.01,
    activation: ActivationFunction = ActivationFunction.RELU,
    optimizer: Optimizer = Optimizer.ADAM,
    loss_function: LossFunction = LossFunction.MSE,
    regularization: Regularization = Regularization.L2,
    reg_lambda: float = 0.01,
    use_batch_norm: bool = False,
    dropout_rate: float = 0.0
)
```

#### المعاملات:
- **num_inputs** (int): عدد المدخلات (مطلوب)
- **learning_rate** (float): معدل التعلم (افتراضي: 0.01)
- **activation** (ActivationFunction): دالة التنشيط (افتراضي: RELU)
- **optimizer** (Optimizer): خوارزمية التحسين (افتراضي: ADAM)
- **loss_function** (LossFunction): دالة الخسارة (افتراضي: MSE)
- **regularization** (Regularization): نوع التنظيم (افتراضي: L2)
- **reg_lambda** (float): قوة التنظيم (افتراضي: 0.01)
- **use_batch_norm** (bool): استخدام تطبيع الدفعات (افتراضي: False)
- **dropout_rate** (float): معدل الإسقاط 0-1 (افتراضي: 0.0)

#### مثال:
```python
model = Perceptron(
    num_inputs=10,
    learning_rate=0.001,
    activation=ActivationFunction.SWISH,
    optimizer=Optimizer.ADAM,
    use_batch_norm=True,
    dropout_rate=0.2
)
```

---

### الطرق (Methods)

#### 1. train()
تدريب النموذج على البيانات.

```python
model.train(
    training_inputs: List[List[float]],
    labels: List[float],
    epochs: int = 100,
    batch_size: int = 32,
    validation_data: Tuple[List, List] = None,
    callbacks: List[Callback] = None,
    verbose: bool = True
) -> None
```

**المعاملات:**
- **training_inputs**: بيانات التدريب (قائمة من القوائم)
- **labels**: التسميات (قائمة من الأرقام)
- **epochs**: عدد دورات التدريب (افتراضي: 100)
- **batch_size**: حجم الدفعة (افتراضي: 32)
- **validation_data**: بيانات التحقق اختيارية (افتراضي: None)
- **callbacks**: قائمة الاستدعاءات (افتراضي: None)
- **verbose**: طباعة التقدم (افتراضي: True)

**مثال:**
```python
model.train(
    training_inputs=[[1, 2], [3, 4]],
    labels=[0, 1],
    epochs=100,
    batch_size=16,
    validation_data=(val_data, val_labels),
    callbacks=[EarlyStopping(patience=10)],
    verbose=True
)
```

---

#### 2. predict()
التنبؤ بفئة المدخل.

```python
model.predict(
    inputs: List[float],
    return_confidence: bool = False
) -> Union[int, Tuple[int, float]]
```

**المعاملات:**
- **inputs**: قائمة المدخلات
- **return_confidence**: إرجاع الثقة أيضاً (افتراضي: False)

**القيمة المرجعة:**
- إذا `return_confidence=False`: الفئة المتوقعة (0 أو 1)
- إذا `return_confidence=True`: (الفئة، الثقة)

**مثال:**
```python
# تنبؤ بسيط
prediction = model.predict([0.5, 0.8])
print(f"الفئة: {prediction}")  # 0 أو 1

# مع الثقة
prediction, confidence = model.predict([0.5, 0.8], return_confidence=True)
print(f"الفئة: {prediction}, الثقة: {confidence:.2%}")
```

---

#### 3. predict_proba()
الحصول على الاحتمالية الخام.

```python
model.predict_proba(inputs: List[float]) -> float
```

**المعاملات:**
- **inputs**: قائمة المدخلات

**القيمة المرجعة:**
- احتمالية (0 إلى 1)

**مثال:**
```python
probability = model.predict_proba([0.5, 0.8])
print(f"الاحتمالية: {probability:.4f}")
```

---

#### 4. evaluate()
تقييم أداء النموذج.

```python
model.evaluate(
    test_inputs: List[List[float]],
    test_labels: List[float],
    detailed: bool = True
) -> Tuple[float, float]
```

**المعاملات:**
- **test_inputs**: بيانات الاختبار
- **test_labels**: تسميات الاختبار
- **detailed**: طباعة النتائج التفصيلية (افتراضي: True)

**القيمة المرجعة:**
- (الخسارة_المتوسطة، الدقة)

**مثال:**
```python
loss, accuracy = model.evaluate(test_data, test_labels)
print(f"الخسارة: {loss:.4f}, الدقة: {accuracy:.2%}")
```

---

#### 5. summary()
طباعة ملخص النموذج.

```python
model.summary() -> None
```

**مثال:**
```python
model.summary()
```

**المخرجات:**
```
======================================================================
Advanced Perceptron Summary - Mini Neural Network System
======================================================================
Architecture:
  Inputs: 10 → Perceptron → Outputs: 1
  Batch Norm: True, Dropout: 0.2
Settings:
  Activation: swish
  Optimizer: adam
  Loss: binary_crossentropy
  Regularization: l2 (λ=0.01)
...
```

---

### الخصائص (Properties)

#### training_history
```python
model.training_history: Dict[str, List[float]]
```

سجل التدريب يحتوي على:
- `train_loss`: خسارة التدريب لكل دورة
- `train_accuracy`: دقة التدريب لكل دورة
- `val_loss`: خسارة التحقق لكل دورة
- `val_accuracy`: دقة التحقق لكل دورة
- `learning_rates`: معدلات التعلم لكل دورة
- `gradient_norms`: معايير التدرج
- `weight_norms`: معايير الأوزان
- `epoch_times`: وقت كل دورة

**مثال:**
```python
# آخر خسارة
last_loss = model.training_history['train_loss'][-1]

# رسم منحنى التعلم
import matplotlib.pyplot as plt
plt.plot(model.training_history['train_loss'])
plt.title('Training Loss')
plt.show()
```

---

## 📊 التعدادات (Enums)

### ActivationFunction

```python
from advanced_perceptron import ActivationFunction

# القيم المتاحة:
ActivationFunction.STEP
ActivationFunction.SIGMOID
ActivationFunction.TANH
ActivationFunction.RELU
ActivationFunction.LEAKY_RELU
ActivationFunction.ELU
ActivationFunction.SWISH
ActivationFunction.SOFTMAX
```

**مثال:**
```python
model = Perceptron(
    num_inputs=5,
    activation=ActivationFunction.SWISH
)
```

---

### Optimizer

```python
from advanced_perceptron import Optimizer

# القيم المتاحة:
Optimizer.SGD
Optimizer.MOMENTUM
Optimizer.NESTEROV
Optimizer.ADAGRAD
Optimizer.RMSPROP
Optimizer.ADAM
```

**مثال:**
```python
model = Perceptron(
    num_inputs=5,
    optimizer=Optimizer.ADAM
)
```

---

### LossFunction

```python
from advanced_perceptron import LossFunction

# القيم المتاحة:
LossFunction.MSE
LossFunction.BINARY_CROSSENTROPY
LossFunction.CATEGORICAL_CROSSENTROPY
LossFunction.HINGE
```

**مثال:**
```python
model = Perceptron(
    num_inputs=5,
    loss_function=LossFunction.BINARY_CROSSENTROPY
)
```

---

### Regularization

```python
from advanced_perceptron import Regularization

# القيم المتاحة:
Regularization.NONE
Regularization.L1
Regularization.L2
Regularization.ELASTIC_NET
```

**مثال:**
```python
model = Perceptron(
    num_inputs=5,
    regularization=Regularization.L2,
    reg_lambda=0.01
)
```

---

## 🔄 الاستدعاءات (Callbacks)

### EarlyStopping

```python
from advanced_perceptron.training.callbacks import EarlyStopping

EarlyStopping(
    patience: int = 10,
    min_delta: float = 0.001,
    restore_best_weights: bool = True,
    monitor: str = 'val_loss'
)
```

**المعاملات:**
- **patience**: عدد الدورات للانتظار
- **min_delta**: الحد الأدنى للتحسن
- **restore_best_weights**: استرجاع أفضل أوزان
- **monitor**: المقياس المراقب

**مثال:**
```python
early_stop = EarlyStopping(patience=15, min_delta=0.0001)
model.train(data, labels, callbacks=[early_stop])
```

---

### ModelCheckpoint

```python
from advanced_perceptron.training.callbacks import ModelCheckpoint

ModelCheckpoint(
    filepath: str = 'checkpoint.json',
    monitor: str = 'val_loss',
    save_best_only: bool = True,
    mode: str = 'min'
)
```

**المعاملات:**
- **filepath**: مسار الحفظ
- **monitor**: المقياس المراقب
- **save_best_only**: حفظ الأفضل فقط
- **mode**: 'min' أو 'max'

**مثال:**
```python
checkpoint = ModelCheckpoint(
    filepath='best_model.json',
    monitor='val_accuracy',
    mode='max'
)
model.train(data, labels, callbacks=[checkpoint])
```

---

### LearningRateScheduler

```python
from advanced_perceptron.training.callbacks import LearningRateScheduler

LearningRateScheduler(
    schedule: Callable[[int, float], float]
)
```

**المعاملات:**
- **schedule**: دالة تأخذ (epoch, lr) وترجع lr جديد

**مثال:**
```python
# تقليل 5% كل دورة
scheduler = LearningRateScheduler(lambda epoch, lr: lr * 0.95)

# Step decay
from advanced_perceptron.training.callbacks import step_decay
scheduler = LearningRateScheduler(
    lambda e, lr: step_decay(e, lr, drop_rate=0.5, epochs_drop=10)
)

model.train(data, labels, callbacks=[scheduler])
```

---

### ReduceLROnPlateau

```python
from advanced_perceptron.training.callbacks import ReduceLROnPlateau

ReduceLROnPlateau(
    monitor: str = 'val_loss',
    factor: float = 0.5,
    patience: int = 5,
    min_lr: float = 1e-7,
    mode: str = 'min'
)
```

**المعاملات:**
- **monitor**: المقياس المراقب
- **factor**: نسبة التقليل
- **patience**: الدورات قبل التقليل
- **min_lr**: الحد الأدنى
- **mode**: 'min' أو 'max'

**مثال:**
```python
reduce_lr = ReduceLROnPlateau(factor=0.5, patience=10)
model.train(data, labels, callbacks=[reduce_lr])
```

---

## 💾 الحفظ والتحميل

### save_model()

```python
from advanced_perceptron.utils.saver import save_model

save_model(model: Perceptron, filepath: str) -> None
```

**المعاملات:**
- **model**: نموذج Perceptron
- **filepath**: مسار الحفظ (JSON)

**مثال:**
```python
save_model(model, 'my_model.json')
```

---

### load_model()

```python
from advanced_perceptron.utils.saver import load_model

load_model(
    filepath: str,
    perceptron_class: Type[Perceptron]
) -> Perceptron
```

**المعاملات:**
- **filepath**: مسار الملف
- **perceptron_class**: فئة Perceptron

**القيمة المرجعة:**
- نموذج Perceptron محمل

**مثال:**
```python
loaded_model = load_model('my_model.json', Perceptron)
```

---

## 🧪 القياس والاختبار

### performance_benchmark()

```python
from advanced_perceptron.experiments.benchmark import performance_benchmark

performance_benchmark(
    test_data: List = None,
    test_labels: List = None,
    epochs: int = 50,
    verbose: bool = True
) -> List[Dict]
```

**المعاملات:**
- **test_data**: بيانات الاختبار (افتراضي: XOR)
- **test_labels**: التسميات
- **epochs**: عدد الدورات
- **verbose**: طباعة النتائج

**القيمة المرجعة:**
- قائمة من نتائج كل إعداد

**مثال:**
```python
results = performance_benchmark(
    test_data=[[0, 0], [0, 1], [1, 0], [1, 1]],
    test_labels=[0, 0, 0, 1],
    epochs=100,
    verbose=True
)
```

---

### run_all_tests()

```python
from advanced_perceptron.experiments.test_features import run_all_tests

run_all_tests() -> Dict[str, str]
```

**القيمة المرجعة:**
- قاموس بنتائج الاختبارات

**مثال:**
```python
results = run_all_tests()
for test_name, status in results.items():
    print(f"{test_name}: {status}")
```

---

## 📝 ملاحظات مهمة

### 1. أنواع البيانات
- جميع البيانات يجب أن تكون قوائم Python
- المدخلات: `List[List[float]]`
- التسميات: `List[float]` (0 أو 1 للتصنيف)

### 2. معايرة البيانات
- يفضل معايرة المدخلات إلى نطاق [0, 1] أو [-1, 1]
- خاصة مع Sigmoid أو Tanh

### 3. حجم الدفعة
- دفعة صغيرة: تحديثات أكثر، قد يكون صاخباً
- دفعة كبيرة: تحديثات مستقرة، يحتاج ذاكرة

### 4. معدل التعلم
- صغير جداً: بطيء
- كبير جداً: قد لا يتقارب
- ابدأ بـ 0.01 أو 0.001

### 5. عدد الدورات
- استخدم EarlyStopping بدلاً من تحديد رقم ثابت
- راقب validation loss

---

## 🔗 روابط مفيدة

- `01_نظرة_عامة.md`: المقدمة والمميزات
- `02_دليل_البداية_السريعة.md`: البدء السريع
- `03_المكونات_الأساسية.md`: شرح المكونات
- `04_نظام_التدريب.md`: نظام التدريب المتقدم
- `05_أمثلة_متقدمة.md`: أمثلة عملية

---

## 📞 الدعم

للأسئلة أو المشاكل:
1. راجع الأمثلة في `05_أمثلة_متقدمة.md`
2. تحقق من الكود المصدري
3. شغّل `test.py` للتحقق من عمل المكتبة

---

**ملاحظة:** هذا التوثيق يتطابق مع الإصدار الحالي من المكتبة. قد تتغير بعض التفاصيل في الإصدارات المستقبلية.
