مكتبة الشبكات العصبية المتقدمة من نوع بيرسيترون (Perceptron)

مكتبة احترافية للشبكات العصبية تُنفذ طبقة بيرسيترون واحدة متقدمة من الصفر باستخدام بايثون الخالص. توفر هذه المكتبة إطار عمل شامل لتعلم الآلة مع دعم دوال التنشيط المتعددة، وخوارزميات التحسين، ودوال الخسارة، وتقنيات التنظيم، وأدوات التدريب المتقدمة.

🌟 المميزات

المكونات الأساسية

· 8 دوال تنشيط: Step, Sigmoid, Tanh, ReLU, Leaky ReLU, ELU, Swish, Softmax
· 6 خوارزميات تحسين: SGD, Momentum, Nesterov, AdaGrad, RMSprop, Adam
· 4 دوال خسارة: MSE, Binary Cross-Entropy, Categorical Cross-Entropy, Hinge
· 4 تقنيات تنظيم: None, L1, L2, Elastic Net

مميزات متقدمة

· تطبيع الدُفعات (Batch Normalization): لتحقيق استقرار التدريب
· تنظيم الإسقاط (Dropout): لمنع التكيف المفرط (Overfitting)
· تهيئة الأوزان الذكية: تهيئة He لدوال ReLU، وتهيئة Xavier لدوال Sigmoid/Tanh
· نداءات الرجوع (Callbacks) للتدريب: EarlyStopping, ModelCheckpoint, LearningRateScheduler, ReduceLROnPlateau
· تتبع تاريخ التدريب: تسجيل شامل للمقاييس
· استمرارية النموذج: حفظ/تحميل النماذج بصيغة JSON
· معايير الأداء: مقارنة التكوينات وخوارزميات التحسين

📦 التثبيت

هذه المكتبة لا تعتمد على مكتبات خارجية وتستخدم فقط المكتبة القياسية لبايثون. ببساطة انسخ المستودع أو حمّله:

```bash
git clone https://github.com/Alqudimi/Perceptron.git
cd advanced_perceptron
```

المتطلبات: بايثون 3.7 أو أعلى

🚀 البدء السريع

الاستخدام الأساسي

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer

# إنشاء بيرسيترون
model = Perceptron(
    num_inputs=2,
    learning_rate=0.01,
    activation=ActivationFunction.RELU,
    optimizer=Optimizer.ADAM
)

# بيانات التدريب (مشكلة XOR)
data = [[0, 0], [0, 1], [1, 0], [1, 1]]
labels = [0, 0, 0, 1]

# تدريب النموذج
model.train(data, labels, epochs=100, batch_size=4)

# عمل التوقعات
prediction = model.predict([1, 1])
print(f"التوقع: {prediction}")

# تقييم النموذج
loss, accuracy = model.evaluate(data, labels)
print(f"الدقة: {accuracy:.2%}")
```

استخدام متقدم مع نداءات الرجوع (Callbacks)

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer, LossFunction, Regularization
from advanced_perceptron.training.callbacks import EarlyStopping, ModelCheckpoint, LearningRateScheduler

# إنشاء نموذج متقدم
model = Perceptron(
    num_inputs=3,
    learning_rate=0.01,
    activation=ActivationFunction.SWISH,
    optimizer=Optimizer.ADAM,
    loss_function=LossFunction.BINARY_CROSSENTROPY,
    regularization=Regularization.L2,
    reg_lambda=0.01,
    use_batch_norm=True,
    dropout_rate=0.2
)

# إعداد نداءات الرجوع
callbacks = [
    EarlyStopping(patience=10, min_delta=0.001),
    ModelCheckpoint(filepath='best_model.json', save_best_only=True),
    LearningRateScheduler(lambda epoch, lr: lr * 0.99)
]

# التدريب مع بيانات التحقق
model.train(
    training_inputs=train_data,
    labels=train_labels,
    epochs=100,
    batch_size=32,
    validation_data=(val_data, val_labels),
    callbacks=callbacks,
    verbose=True
)
```

استمرارية النموذج

```python
from advanced_perceptron.utils.saver import save_model, load_model

# حفظ النموذج المدرب
save_model(model, 'my_model.json')

# تحميل النموذج لاحقاً
loaded_model = load_model('my_model.json', Perceptron)
```

📊 تشغيل الأمثلة

تشغيل العرض التوضيحي الكامل

```bash
python3 main.py
```

هذا يعرض:

· إنشاء النموذج بالمميزات المتقدمة
· التدريب مع نداءات الرجوع
· التقييم والتوقعات
· حفظ/تحميل النماذج
· معايير الأداء

تشغيل مجموعة الاختبارات

```bash
python3 test.py
```

اختبارات شاملة لجميع المميزات تشمل:

· دوال التنشيط
· خوارزميات التحسين
· التقنيات التنظيمية
· تطبيع الدُفعات
· الإسقاط (Dropout)
· نداءات الرجوع
· استمرارية النماذج
· معايير الأداء

📁 هيكل المشروع

```
advanced_perceptron/
├─┄1�7 core/                   # المكونات الأساسية للشبكة العصبية
┄1�7   ├─┄1�7 activations.py     # دوال التنشيط
┄1�7   ├─┄1�7 losses.py          # دوال الخسارة
┄1�7   ├─┄1�7 optimizers.py      # خوارزميات التحسين
┄1�7   └─┄1�7 regularizers.py    # تقنيات التنظيم
├─┄1�7 layers/                 # طبقات النموذج
┄1�7   └─┄1�7 perceptron.py      # تنفيذ البيرسيترون
├─┄1�7 training/               # بنية التدريب
┄1�7   ├─┄1�7 trainer.py         # تنظيم التدريب
┄1�7   ├─┄1�7 history.py         # تتبع المقاييس
┄1�7   └─┄1�7 callbacks.py       # نداءات الرجوع للتدريب
├─┄1�7 utils/                  # الدوال المساعدة
┄1�7   ├─┄1�7 initializer.py     # تهيئة الأوزان
┄1�7   ├─┄1�7 saver.py           # استمرارية النماذج
┄1�7   └─┄1�7 logger.py          # أدوات التسجيل
└─┄1�7 experiments/            # الاختبارات ومعايير الأداء
    ├─┄1�7 benchmark.py       # معايير الأداء
    └─┄1�7 test_features.py   # الاختبارات الوحدوية
```

🎯 المفاهيم الأساسية

دوال التنشيط

تتحكم في مخرجات الخلايا العصبية وتقدم اللاخطية:

· Sigmoid: سلس، مخرجات بين 0 و 1
· Tanh: مشابه لـSigmoid، مخرجات بين -1 و 1
· ReLU: سريع، يتجنب مشكلة اختفاء التدرجات
· Leaky ReLU: نوع من ReLU لا "يموت"
· Swish: دالة تنشيط ذاتية البوابات

خوارزميات التحسين

خوارزميات لتحديث الأوزان أثناء التدريب:

· SGD: بسيط، خط أساسي مستقر
· Momentum: يسرع التقارب
· Adam: معدلات تعلم تكيفية، غالباً أفضل خيار افتراضي
· RMSprop: جيد للهياكل المتكررة

التقنيات التنظيمية

تقنيات لمنع التكيف المفرط:

· L1: يشجع التخلخل في الأوزان
· L2: يعاقب الأوزان الكبيرة
· Dropout: يسقط الخلايا العصبية عشوائياً أثناء التدريب
· تطبيع الدُفعات: ينظم مدخلات الطبقات

🔬 معايير أداء الأداء

تتضمن المكتبة أدوات شاملة لمعايير الأداء:

```python
from advanced_perceptron.experiments.benchmark import performance_benchmark

# مقارنة التكوينات المختلفة
results = performance_benchmark(
    test_data=data,
    test_labels=labels,
    epochs=50,
    verbose=True
)
```

📚 الوثائق

الوثائق الشاملة متاحة في مجلد docs/ (باللغة العربية):

· نظرة عامة على الهندسة المعمارية
· دليل المكونات الأساسية
· دليل نظام التدريب
· أمثلة الاستخدام
· مرجع API

🧪 الاختبار

جميع المكونات مختبرة بدقة:

· ✄1�7 جميع دوال التنشيط
· ✄1�7 جميع خوارزميات التحسين
· ✄1�7 جميع دوال الخسارة
· ✄1�7 تقنيات التنظيم
· ✄1�7 تطبيع الدُفعات
· ✄1�7 الإسقاط (Dropout)
· ✄1�7 نداءات الرجوع للتدريب
· ✄1�7 استمرارية النماذج

شغّل الاختبارات باستخدام:

```bash
python3 test.py
```

🤝 المساهمة

هذا تنفيذ تعليمي مصمم لعرض مفاهيم الشبكات العصبية الأساسية. الترحيب بالمساهمات للتحسينات!

📄 الترخيص

هذا المشروع مُقدم كما هو للأغراض التعليمية.

🎓 الغرض التعليمي

تم بناء هذه المكتبة من الصفر باستخدام فقط المكتبة القياسية لبايثون لعرض:

· كيفية عمل الشبكات العصبية من الداخل
· تنفيذ خوارزميات التحسين المختلفة
· تقنيات التدريب ونداءات الرجوع
· أفضل الممارسات لهندسة مكتبات تعلم الآلة

مثالية للطلاب والباحثين الذين يريدون فهم الرياضيات وتفاصيل التنفيذ وراء الشبكات العصبية!

📧 الدعم

للأسئلة، المشاكل، أو الاقتراحات، يرجى الرجوع إلى الوثائق في مجلد docs/.