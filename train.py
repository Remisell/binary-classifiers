from pathlib import Path
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input
import numpy as np
import pickle

IMG_SIZE = (380, 380)
BATCH_SIZE = 24
EPOCHS_STAGE1 = 15
EPOCHS_STAGE2 = 20
TRAIN_DIR = 'dataset/train'
VAL_DIR = 'dataset/val'


class BinaryImageDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, generator, target_class_idx, batch_size, preprocessing_function=None, balance_ratio=0.5):
        self.generator = generator
        self.target_class_idx = target_class_idx
        self.batch_size = batch_size
        self.preprocessing_function = preprocessing_function
        self.balance_ratio = balance_ratio
        self.class_indices = {f'class_{target_class_idx}': 0, 'other': 1}

        # Получаем все пути к файлам и исходным меткам
        self.file_paths = np.array(generator.filepaths)
        self.original_labels = np.array(generator.classes)

        # Создание двоичных меток
        self.binary_labels = (self.original_labels == target_class_idx).astype(int)

        # Разделяем индексы на позитивные и негативные примеры
        self.positive_indices = np.where(self.binary_labels == 1)[0]
        self.negative_indices = np.where(self.binary_labels == 0)[0]

        # Вычисляем размер позитивных и негативных примеров в батче
        self.positive_per_batch = max(1, int(batch_size * balance_ratio))
        self.negative_per_batch = batch_size - self.positive_per_batch

        # Сохраняем имена классов
        self.class_names = list(generator.class_indices.keys())

        # Сохраняем параметры генератора
        self.target_size = generator.target_size
        self.interpolation = generator.interpolation
        self.shuffle = generator.shuffle

        # Количество батчей за эпоху
        self.steps_per_epoch = self.calculate_steps()

        print(f"Генератор для класса {target_class_idx}:")
        print(f"  Позитивные примеры: {len(self.positive_indices)}")
        print(f"  Негативные примеры: {len(self.negative_indices)}")
        print(f"  Позитивных примеров в одном батче: {self.positive_per_batch}")
        print(f"  Негативных примеров в одном батче: {self.negative_per_batch}")
        print(f"  Шагов за эпоху: {self.steps_per_epoch}")

    # Расчет количества шагов за эпоху
    def calculate_steps(self):
        max_possible_batches = min(
            len(self.positive_indices) // self.positive_per_batch,
            len(self.negative_indices) // self.negative_per_batch
        )
        return max(1, max_possible_batches)

    def __len__(self):
        return self.steps_per_epoch

    # Загрузка и предобработка изображения
    def load_image(self, filepath):
        img = tf.keras.utils.load_img(
            filepath,
            target_size=self.target_size,
            interpolation=self.interpolation
        )
        img = tf.keras.utils.img_to_array(img)

        if self.preprocessing_function:
            img = self.preprocessing_function(img)

        return img

    def __getitem__(self, idx):
        # Случайно выбираем позитивные примеры
        if len(self.positive_indices) > 0:
            pos_indices = np.random.choice(
                self.positive_indices,
                size=self.positive_per_batch,
                replace=len(self.positive_indices) < self.positive_per_batch
            )
        else:
            pos_indices = np.array([])

        # Случайно выбираем негативные примеры
        if len(self.negative_indices) > 0:
            neg_indices = np.random.choice(
                self.negative_indices,
                size=self.negative_per_batch,
                replace=len(self.negative_indices) < self.negative_per_batch
            )
        else:
            neg_indices = np.array([])

        # Объединяем и перемешиваем
        batch_indices = np.concatenate([pos_indices, neg_indices])
        np.random.shuffle(batch_indices)

        # Загружаем изображения
        batch_images = []
        batch_labels = []

        for idx in batch_indices:
            img = self.load_image(self.file_paths[idx])
            batch_images.append(img)
            batch_labels.append(self.binary_labels[idx])

        batch_images = np.array(batch_images)
        y = tf.keras.utils.to_categorical(batch_labels, num_classes=2)

        return batch_images, y

    # Перемешиваем изображения
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.positive_indices)
            np.random.shuffle(self.negative_indices)


def create_binary_generators(class_idx, train_dir, val_dir, img_size, batch_size, balance_ratio=0.5):
    # Аугментация данных для обучения
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=90,
        width_shift_range=0.3,
        height_shift_range=0.3,
        zoom_range=[0.7, 1.3],
        shear_range=20,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.5, 1.5],
        channel_shift_range=30.0,
        fill_mode='constant',
        cval=0
    )

    # Без аугментации для валидации
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    # Создание оригинальных генераторов
    original_train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )

    original_val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    # Создание сбалансированных генераторов
    train_binary_gen = BinaryImageDataGenerator(
        original_train_gen,
        class_idx,
        batch_size,
        preprocessing_function=preprocess_input,
        balance_ratio=balance_ratio
    )

    # Для валидации сохраняем исходное распределение
    val_binary_gen = BinaryImageDataGenerator(
        original_val_gen,
        class_idx,
        batch_size,
        preprocessing_function=preprocess_input,
        balance_ratio=0.5
    )

    return train_binary_gen, val_binary_gen, original_train_gen.class_indices

# Создание модели бинарной классификации
def create_binary_model(input_shape=(380, 380, 3)):
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base_model.trainable = False

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(256, activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = Dropout(0.3)(x)
    output = Dense(2, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=output)

    return model, base_model


def train_binary_classifier(class_idx, class_name, train_dir, val_dir):
    print(f"Обучение бинарного классификатора для класса: {class_name}")

    # Создание сбалансированных генераторов
    train_gen, val_gen, class_indices = create_binary_generators(
        class_idx, train_dir, val_dir, IMG_SIZE, BATCH_SIZE, balance_ratio=0.5
    )

    # Создание модели
    model, base_model = create_binary_model()

    callbacks_stage1 = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            f'binary_model_{class_name}.keras',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    callbacks_stage2 = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            f'binary_model_{class_name}.keras',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    # Этап 1: Тренируем только добавленные слои классификатора
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=0.001,
            weight_decay=0.01
        ),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )

    print("\nЭтап 1: Тренируем только добавленные слои классификатора")
    history_stage1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_STAGE1,
        callbacks=callbacks_stage1,
        verbose=1
    )

    # Этап 2: Размораживаем часть EfficientNet для тонкой настройки
    base_model.trainable = True
    total_layers = len(base_model.layers)
    freeze_until = int(total_layers * 0.3)  # Замораживаем только 30% нижних слоёв

    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False

    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0001,
        decay_steps=EPOCHS_STAGE2 * len(train_gen)
    )

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=lr_schedule,
            weight_decay=0.01,),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )

    print("\nЭтап 2: Размораживаем часть EfficientNet для тонкой настройки")
    history_stage2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_STAGE2,
        callbacks=callbacks_stage2,
        verbose=1
    )

    print(f"\nМодель для класса '{class_name}' успешно сохранена")
    print(f"Лучшая точность на валидации: {max(history_stage2.history['val_accuracy']):.4f}")

    return model, class_indices, history_stage1, history_stage2


def main():
    # Получение имен классов из структуры каталогов
    temp_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    temp_gen = temp_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=1,
        class_mode='categorical',
        shuffle=False
    )

    class_names = list(temp_gen.class_indices.keys())
    print(f"Найдены классы: {class_names}")
    print(f"Всего классов: {len(class_names)}")

    # Обучение бинарного классификатора для каждого класса
    models_info = []

    for class_idx, class_name in enumerate(class_names):
        model, _, hist1, hist2 = train_binary_classifier(
            class_idx, class_name, TRAIN_DIR, VAL_DIR
        )
        models_info.append({
            'name': class_name,
            'model_path': f'binary_model_{class_name}.keras',
            'class_idx': class_idx,
            'best_val_acc': max(hist2.history['val_accuracy']),
            'history_stage1': hist1.history,
            'history_stage2': hist2.history
        })

    # Сохранение информации обо всех моделях
    Path('binary_ensemble_info.pkl').write_bytes(pickle.dumps({
        'models_info': models_info,
        'class_names': class_names,
        'img_size': IMG_SIZE
    }))

    print(f"Обучение завершено! Обучено {len(models_info)} бинарных классификаторов")
    print("Все модели сохранены!")

    # Вывод результатов
    print("\nРезультаты обучения:")
    for info in models_info:
        print(f"  {info['name']}: лучшая точность = {info['best_val_acc']:.4f}")


if __name__ == "__main__":
    main()