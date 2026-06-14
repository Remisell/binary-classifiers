import tensorflow as tf
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
import os
import threading
from PIL import Image, ImageTk
import glob
from sklearn.metrics import confusion_matrix, roc_curve, auc
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


class BinaryClassifierManager:
    def __init__(self):
        self.models = []
        self.current_results = {}

    def find_and_load_models(self, pattern='binary_model_*.keras'):
        model_files = glob.glob(pattern)
        self.models = []

        for model_file in model_files:
            class_name = model_file.replace('.keras', '').replace('binary_model_', '')
            try:
                print(f"Загрузка модели {class_name}...")
                model = tf.keras.models.load_model(model_file)
                self.models.append({
                    'path': model_file,
                    'class_name': class_name,
                    'model': model
                })
            except Exception as e:
                print(f"Ошибка загрузки модели {class_name}: {e}")

        print(f"Загружено моделей: {len(self.models)}")
        return self.models

    def predict_image_all_models(self, image_path, img_size=(380, 380)):
        img = image.load_img(image_path, target_size=img_size)
        img_array = image.img_to_array(img)
        img_array = preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)

        results = []
        for model_info in self.models:
            predictions = model_info['model'].predict(img_array, verbose=0)
            prob_target = float(predictions[0][1])

            results.append({
                'class_name': model_info['class_name'],
                'probability': prob_target,
                'confidence': prob_target * 100
            })

        results.sort(key=lambda x: x['probability'], reverse=True)
        self.current_results = {r['class_name']: r['probability'] for r in results}

        return results

    def get_top_predictions(self, results, top_n=3):
        return results[:top_n]

    def predict_with_threshold(self, results, threshold=0.5):
        if not results:
            return "Не определено", 0

        best = results[0]
        if best['probability'] >= threshold:
            return best['class_name'], best['probability']
        else:
            return "Не определено", best['probability']


class BinaryClassifierEvaluator:
    def __init__(self, dataset_path='dataset/train', img_size=(380, 380)):
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.models = []
        self.results = {}

    def set_models(self, models):
        self.models = models

    def get_all_classes(self):
        if not os.path.exists(self.dataset_path):
            return []
        classes = [d for d in os.listdir(self.dataset_path)
                   if os.path.isdir(os.path.join(self.dataset_path, d))]
        return sorted(classes)

    def collect_test_data(self, max_images_per_class=50):
        all_classes = self.get_all_classes()

        if not all_classes:
            print(f"Предупреждение: Папка {self.dataset_path} не найдена или пуста")
            return []

        test_data = []

        for class_name in all_classes:
            class_path = os.path.join(self.dataset_path, class_name)
            images = glob.glob(os.path.join(class_path, '*.jpg')) + \
                     glob.glob(os.path.join(class_path, '*.png')) + \
                     glob.glob(os.path.join(class_path, '*.jpeg')) + \
                     glob.glob(os.path.join(class_path, '*.JPG')) + \
                     glob.glob(os.path.join(class_path, '*.PNG'))

            print(f"Класс {class_name}: найдено {len(images)} изображений")

            for img_path in images[:max_images_per_class]:
                test_data.append((img_path, class_name))

        print(f"Собрано тестовых изображений: {len(test_data)}")
        return test_data

    def predict_image_binary(self, model, image_path):
        try:
            img = image.load_img(image_path, target_size=self.img_size)
            img_array = image.img_to_array(img)
            img_array = preprocess_input(img_array)
            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(img_array, verbose=0)
            prob_target = predictions[0][1]
            return prob_target
        except Exception as e:
            print(f"Ошибка при предсказании {image_path}: {e}")
            return 0.0

    def test_model(self, model_info, test_data):
        model = model_info['model']
        target_class = model_info['class_name']

        y_true = []
        y_scores = []
        y_pred = []

        print(f"\nТестирование модели: {target_class}")
        print(f"Всего тестовых примеров: {len(test_data)}")

        for img_path, true_class in test_data:
            prob_target = self.predict_image_binary(model, img_path)
            true_label = 1 if true_class == target_class else 0
            pred_label = 1 if prob_target >= 0.5 else 0

            y_true.append(true_label)
            y_scores.append(prob_target)
            y_pred.append(pred_label)

        if len(y_true) == 0:
            print(f"Ошибка: Нет данных для тестирования модели {target_class}")
            return

        # Проверка, что есть оба класса
        unique_true = np.unique(y_true)
        print(f"Уникальные метки в y_true: {unique_true}")
        print(f"Положительных примеров: {sum(y_true)}")
        print(f"Отрицательных примеров: {len(y_true) - sum(y_true)}")

        self.results[target_class] = {
            'y_true': np.array(y_true),
            'y_scores': np.array(y_scores),
            'y_pred': np.array(y_pred),
            'target_class': target_class
        }

    def test_all_models(self, test_data, progress_callback=None):
        if not test_data:
            print("Ошибка: Нет тестовых данных для оценки")
            return {}

        total = len(self.models)
        for i, model_info in enumerate(self.models):
            self.test_model(model_info, test_data)
            if progress_callback:
                progress_callback((i + 1) / total * 100)

        return self.results

    def get_metrics(self, target_class):
        if target_class not in self.results:
            print(f"Ошибка: Нет результатов для класса {target_class}")
            return None

        result = self.results[target_class]

        # Проверка, что массивы не пустые
        if len(result['y_true']) == 0:
            print(f"Ошибка: Пустые данные для класса {target_class}")
            return None

        accuracy = np.mean(result['y_true'] == result['y_pred'])

        # Обработка случая, когда confusion_matrix возвращает не 2x2
        cm = confusion_matrix(result['y_true'], result['y_pred'])

        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        elif cm.shape == (1, 1):
            # Все предсказания одного класса
            if result['y_true'][0] == 0:
                tp = 0
            else:
                tp = cm[0, 0]
            precision = tp if tp > 0 else 0
            recall = tp if tp > 0 else 0
            f1 = tp if tp > 0 else 0
        else:
            precision = recall = f1 = 0

        try:
            fpr, tpr, _ = roc_curve(result['y_true'], result['y_scores'])
            roc_auc = auc(fpr, tpr)
        except:
            roc_auc = 0.5  # Значение по умолчанию для случайного классификатора

        total_pos = np.sum(result['y_true'])
        total_neg = len(result['y_true']) - total_pos

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': roc_auc,
            'total_samples': len(result['y_true']),
            'positive_samples': int(total_pos),
            'negative_samples': int(total_neg),
            'confusion_matrix': cm
        }


class BinaryClassifierApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Бинарный классификатор изображений")
        self.root.geometry("1400x800")

        self.classifier_manager = BinaryClassifierManager()
        self.evaluator = BinaryClassifierEvaluator()
        self.current_image_path = None

        self.setup_ui()

    def setup_ui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=5, pady=5)

        self.classification_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.classification_frame, text="Классификация")
        self.setup_classification_tab()

        self.evaluation_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.evaluation_frame, text="Оценка моделей")
        self.setup_evaluation_tab()

    def setup_classification_tab(self):
        main_frame = ttk.Frame(self.classification_frame, padding="10")
        main_frame.pack(fill="both", expand=True)

        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill="x", pady=(0, 10))

        ttk.Button(button_frame, text="Загрузить модель(и)",
                   command=self.load_models_dialog).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Загрузить изображение",
                   command=self.load_image).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Загрузить папку",
                   command=self.load_folder).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Очистить",
                   command=self.clear_classification).pack(side="left", padx=5)

        models_frame = ttk.LabelFrame(main_frame, text="Загруженные модели", padding="5")
        models_frame.pack(fill="x", pady=(0, 10))

        self.models_listbox = tk.Listbox(models_frame, height=4)
        self.models_listbox.pack(fill="x", expand=True)

        settings_frame = ttk.LabelFrame(main_frame, text="Настройки", padding="5")
        settings_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(settings_frame, text="Порог уверенности:").pack(side="left", padx=5)
        self.threshold_var = tk.DoubleVar(value=0.5)
        threshold_scale = ttk.Scale(settings_frame, from_=0.0, to=1.0,
                                    variable=self.threshold_var, orient="horizontal",
                                    length=200)
        threshold_scale.pack(side="left", padx=5)

        self.threshold_label = ttk.Label(settings_frame, text="0.50")
        self.threshold_label.pack(side="left", padx=5)

        ttk.Label(settings_frame, text="  Топ-N предсказаний:").pack(side="left", padx=(20, 5))
        self.top_n_var = tk.IntVar(value=3)
        top_n_spin = ttk.Spinbox(settings_frame, from_=1, to=10,
                                 textvariable=self.top_n_var, width=5)
        top_n_spin.pack(side="left", padx=5)

        def update_threshold_label(*args):
            value = self.threshold_var.get()
            self.threshold_label.config(text=f"{value:.2f}")

        self.threshold_var.trace('w', update_threshold_label)

        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill="both", expand=True)

        self.image_frame = ttk.LabelFrame(content_frame, text="Изображение", padding="5")
        self.image_frame.pack(side="left", fill="both", expand=True, padx=(0, 5))

        self.image_label = ttk.Label(self.image_frame, text="Изображение не загружено")
        self.image_label.pack(expand=True, fill="both")

        self.results_frame = ttk.LabelFrame(content_frame, text="Результаты классификации", padding="5")
        self.results_frame.pack(side="right", fill="both", expand=True, padx=(5, 0))

        self.results_text = tk.Text(self.results_frame, height=25, width=60, font=('Courier', 10))
        self.results_text.pack(side="left", expand=True, fill="both")

        scrollbar = ttk.Scrollbar(self.results_frame, command=self.results_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.results_text.config(yscrollcommand=scrollbar.set)

        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(main_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill="x", pady=(10, 0))

        self.status_var = tk.StringVar(value="Готов к работе. Загрузите модели.")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief="sunken")
        status_bar.pack(fill="x", pady=(5, 0))

    def setup_evaluation_tab(self):
        main_frame = ttk.Frame(self.evaluation_frame, padding="10")
        main_frame.pack(fill="both", expand=True)

        control_frame = ttk.LabelFrame(main_frame, text="Управление оценкой", padding="5")
        control_frame.pack(fill="x", pady=(0, 10))

        params_frame = ttk.Frame(control_frame)
        params_frame.pack(fill="x", pady=5)

        ttk.Label(params_frame, text="Путь к датасету:").pack(side="left", padx=5)
        self.dataset_path_var = tk.StringVar(value="")
        dataset_entry = ttk.Entry(params_frame, textvariable=self.dataset_path_var, width=40)
        dataset_entry.pack(side="left", padx=5)

        ttk.Button(params_frame, text="Обзор",
                   command=self.select_dataset_folder).pack(side="left", padx=5)

        ttk.Label(params_frame, text="Изображений на класс:").pack(side="left", padx=(20, 5))
        self.images_per_class_var = tk.IntVar(value=50)
        images_per_class_spin = ttk.Spinbox(params_frame, from_=10, to=200,
                                            textvariable=self.images_per_class_var, width=10)
        images_per_class_spin.pack(side="left", padx=5)

        action_frame = ttk.Frame(control_frame)
        action_frame.pack(fill="x", pady=5)

        ttk.Button(action_frame, text="Загрузить модели для оценки",
                   command=self.load_models_for_evaluation).pack(side="left", padx=5)
        ttk.Button(action_frame, text="Запустить оценку",
                   command=self.run_evaluation).pack(side="left", padx=5)
        ttk.Button(action_frame, text="Очистить результаты",
                   command=self.clear_evaluation).pack(side="left", padx=5)

        models_frame = ttk.LabelFrame(main_frame, text="Модели для оценки", padding="5")
        models_frame.pack(fill="x", pady=(0, 10))

        self.eval_models_listbox = tk.Listbox(models_frame, height=5)
        self.eval_models_listbox.pack(fill="x", expand=True)

        results_frame = ttk.LabelFrame(main_frame, text="Результаты оценки", padding="5")
        results_frame.pack(fill="both", expand=True)

        tree_frame = ttk.Frame(results_frame)
        tree_frame.pack(fill="both", expand=True)

        columns = ("Модель", "Accuracy", "Precision", "Recall", "F1-Score", "AUC", "Samples")
        self.results_tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=10)

        column_widths = {"Модель": 150, "Accuracy": 100, "Precision": 100,
                         "Recall": 100, "F1-Score": 100, "AUC": 100, "Samples": 80}

        for col in columns:
            self.results_tree.heading(col, text=col)
            self.results_tree.column(col, width=column_widths.get(col, 120))

        self.results_tree.pack(side="left", fill="both", expand=True)

        tree_scrollbar = ttk.Scrollbar(tree_frame, command=self.results_tree.yview)
        tree_scrollbar.pack(side="right", fill="y")
        self.results_tree.config(yscrollcommand=tree_scrollbar.set)

        plot_frame = ttk.Frame(results_frame)
        plot_frame.pack(fill="x", pady=(10, 0))

        ttk.Button(plot_frame, text="Показать матрицу ошибок",
                   command=self.show_confusion_matrix).pack(side="left", padx=5)
        ttk.Button(plot_frame, text="Показать ROC кривую",
                   command=self.show_roc_curve).pack(side="left", padx=5)
        ttk.Button(plot_frame, text="Показать распределение",
                   command=self.show_distribution).pack(side="left", padx=5)
        ttk.Button(plot_frame, text="Сравнить все модели",
                   command=self.show_comparison_chart).pack(side="left", padx=5)
        ttk.Button(plot_frame, text="Полный отчет",
                   command=self.show_full_report).pack(side="left", padx=5)

        self.eval_status_var = tk.StringVar(value="Готов к оценке. Загрузите модели и датасет.")
        eval_status_bar = ttk.Label(main_frame, textvariable=self.eval_status_var, relief="sunken")
        eval_status_bar.pack(fill="x", pady=(10, 0))

    def load_models_dialog(self):
        model_files = filedialog.askopenfilenames(
            title="Выберите бинарные модели",
            filetypes=[("Keras models", "*.keras")]
        )

        if model_files:
            self.classifier_manager.models = []
            self.models_listbox.delete(0, tk.END)

            for model_file in model_files:
                class_name = os.path.basename(model_file).replace('.keras', '').replace('binary_model_', '')
                try:
                    model = tf.keras.models.load_model(model_file)
                    self.classifier_manager.models.append({
                        'path': model_file,
                        'class_name': class_name,
                        'model': model
                    })
                    self.models_listbox.insert(tk.END, f"{class_name}")
                    print(f"Загружена модель: {class_name}")
                except Exception as e:
                    messagebox.showerror("Ошибка", f"Не удалось загрузить {class_name}: {e}")

            self.status_var.set(f"Загружено моделей: {len(self.classifier_manager.models)}")

    def load_models_for_evaluation(self):
        model_files = filedialog.askopenfilenames(
            title="Выберите бинарные модели для оценки",
            filetypes=[("Keras models", "*.keras")]
        )

        if model_files:
            models = []
            self.eval_models_listbox.delete(0, tk.END)

            for model_file in model_files:
                class_name = os.path.basename(model_file).replace('.keras', '').replace('binary_model_', '')
                try:
                    model = tf.keras.models.load_model(model_file)
                    models.append({
                        'path': model_file,
                        'class_name': class_name,
                        'model': model
                    })
                    self.eval_models_listbox.insert(tk.END, f"{class_name}")
                    print(f"Загружена модель для оценки: {class_name}")
                except Exception as e:
                    messagebox.showerror("Ошибка", f"Не удалось загрузить {class_name}: {e}")

            self.evaluator.set_models(models)
            self.eval_status_var.set(f"Загружено моделей для оценки: {len(models)}")

    def load_image(self):
        if not self.classifier_manager.models:
            messagebox.showwarning("Предупреждение", "Сначала загрузите модели")
            return

        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.tiff")]
        )

        if file_path:
            self.current_image_path = file_path
            self.process_single_image(file_path)

    def load_folder(self):
        if not self.classifier_manager.models:
            messagebox.showwarning("Предупреждение", "Сначала загрузите модели")
            return

        folder_path = filedialog.askdirectory(title="Выберите папку с изображениями")

        if folder_path:
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPG', '.PNG'}
            image_files = []

            for file in os.listdir(folder_path):
                if os.path.splitext(file)[1].lower() in image_extensions:
                    image_files.append(os.path.join(folder_path, file))

            if image_files:
                self.process_batch_images(image_files)
            else:
                messagebox.showwarning("Предупреждение", "В выбранной папке нет изображений")

    def process_single_image(self, image_path):
        self.display_image(image_path)

        results = self.classifier_manager.predict_image_all_models(image_path)
        top_n = self.top_n_var.get()
        top_predictions = results[:top_n]
        threshold = self.threshold_var.get()
        final_class, confidence = self.classifier_manager.predict_with_threshold(results, threshold)

        self.display_classification_results(results, top_predictions, final_class, confidence, threshold)

    def process_batch_images(self, image_paths):
        self.status_var.set("Обработка изображений...")
        self.progress_var.set(0)

        def process_thread():
            batch_results = []
            total = len(image_paths)

            for i, img_path in enumerate(image_paths):
                results = self.classifier_manager.predict_image_all_models(img_path)
                threshold = self.threshold_var.get()
                final_class, confidence = self.classifier_manager.predict_with_threshold(results, threshold)

                batch_results.append({
                    'image_path': img_path,
                    'image_name': os.path.basename(img_path),
                    'results': results,
                    'predicted_class': final_class,
                    'confidence': confidence
                })

                progress = (i + 1) / total * 100
                self.root.after(0, self.update_progress, progress)

            self.root.after(0, self.display_batch_results, batch_results)
            self.root.after(0, lambda: self.status_var.set("Обработка завершена"))

        threading.Thread(target=process_thread, daemon=True).start()

    def display_image(self, image_path):
        try:
            pil_image = Image.open(image_path)
            pil_image.thumbnail((400, 400), Image.Resampling.LANCZOS)
            tk_image = ImageTk.PhotoImage(pil_image)

            self.image_label.config(image=tk_image, text="")
            self.image_label.image = tk_image
        except Exception as e:
            self.image_label.config(text=f"Ошибка загрузки изображения: {e}")

    def display_classification_results(self, all_results, top_predictions, final_class, confidence, threshold):
        self.results_text.delete(1.0, tk.END)

        self.results_text.insert(tk.END, "РЕЗУЛЬТАТЫ КЛАССИФИКАЦИИ\n")

        self.results_text.insert(tk.END, f"Итоговый класс: {final_class}\n")
        self.results_text.insert(tk.END, f"Уверенность: {confidence * 100:.2f}%\n")
        self.results_text.insert(tk.END, f"Порог: {threshold:.2f}\n\n")

        self.results_text.insert(tk.END, f"Топ-{len(top_predictions)} предсказаний:\n")
        self.results_text.insert(tk.END, "-" * 30 + "\n")
        for i, pred in enumerate(top_predictions, 1):
            self.results_text.insert(tk.END,
                                     f"{i}. {pred['class_name']}: {pred['confidence']:.2f}%\n")

        self.results_text.insert(tk.END, "ВСЕ ПРЕДСКАЗАНИЯ:\n")

        for pred in all_results:
            marker = "+" if pred['class_name'] == final_class else "-"
            self.results_text.insert(tk.END,
                                     f"[{marker}] {pred['class_name']:20s}: {pred['confidence']:6.2f}%\n")

    def display_batch_results(self, batch_results):
        self.results_text.delete(1.0, tk.END)

        self.results_text.insert(tk.END, f"РЕЗУЛЬТАТЫ ОБРАБОТКИ {len(batch_results)} ИЗОБРАЖЕНИЙ\n")

        class_counts = {}
        for result in batch_results:
            pred_class = result['predicted_class']
            class_counts[pred_class] = class_counts.get(pred_class, 0) + 1

        self.results_text.insert(tk.END, "СТАТИСТИКА ПРЕДСКАЗАНИЙ:\n")
        for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = count / len(batch_results) * 100
            self.results_text.insert(tk.END, f"  {class_name:20s}: {count:3d} ({percentage:5.1f}%)\n")

    def select_dataset_folder(self):
        folder_path = filedialog.askdirectory(title="Выберите папку с датасетом")
        if folder_path:
            self.dataset_path_var.set(folder_path)
            self.evaluator.dataset_path = folder_path

    def run_evaluation(self):
        if not self.evaluator.models:
            messagebox.showwarning("Предупреждение", "Сначала загрузите модели для оценки")
            return

        if not os.path.exists(self.dataset_path_var.get()):
            messagebox.showerror("Ошибка", f"Путь к датасету не существует: {self.dataset_path_var.get()}")
            return

        def evaluation_thread():
            self.root.after(0, lambda: self.eval_status_var.set("Сбор тестовых данных..."))
            test_data = self.evaluator.collect_test_data(self.images_per_class_var.get())

            if not test_data:
                self.root.after(0, lambda: messagebox.showerror("Ошибка",
                                                                f"Не найдено тестовых изображений в папке {self.dataset_path_var.get()}\n"
                                                                f"Проверьте структуру датасета (должны быть подпапки с классами, содержащие изображения)"))
                self.root.after(0, lambda: self.eval_status_var.set("Ошибка: нет тестовых данных"))
                return

            self.root.after(0, lambda: self.eval_status_var.set("Тестирование моделей..."))

            self.evaluator.test_all_models(test_data, None)

            self.root.after(0, self.display_evaluation_results)
            self.root.after(0, lambda: self.eval_status_var.set("Оценка завершена"))

        threading.Thread(target=evaluation_thread, daemon=True).start()

    def display_evaluation_results(self):
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)

        for class_name in self.evaluator.results.keys():
            metrics = self.evaluator.get_metrics(class_name)
            if metrics:
                self.results_tree.insert("", "end", values=(
                    class_name,
                    f"{metrics['accuracy']:.4f}",
                    f"{metrics['precision']:.4f}",
                    f"{metrics['recall']:.4f}",
                    f"{metrics['f1']:.4f}",
                    f"{metrics['auc']:.4f}",
                    metrics['total_samples']
                ))

    def show_confusion_matrix(self):
        selected = self.results_tree.selection()
        if not selected:
            messagebox.showwarning("Предупреждение", "Выберите модель в таблице результатов")
            return

        class_name = self.results_tree.item(selected[0])['values'][0]

        if class_name not in self.evaluator.results:
            messagebox.showerror("Ошибка", f"Нет данных для модели {class_name}")
            return

        fig = Figure(figsize=(8, 6))
        ax = fig.add_subplot(111)

        result = self.evaluator.results[class_name]
        cm = confusion_matrix(result['y_true'], result['y_pred'])

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=[f'Не {class_name}', class_name],
                    yticklabels=[f'Не {class_name}', class_name])
        ax.set_title(f'Матрица ошибок - {class_name}')
        ax.set_ylabel('Истинный класс')
        ax.set_xlabel('Предсказанный класс')

        self.show_matplotlib_window(fig, f"Матрица ошибок - {class_name}")

    def show_roc_curve(self):
        selected = self.results_tree.selection()
        if not selected:
            messagebox.showwarning("Предупреждение", "Выберите модель в таблице результатов")
            return

        class_name = self.results_tree.item(selected[0])['values'][0]

        if class_name not in self.evaluator.results:
            messagebox.showerror("Ошибка", f"Нет данных для модели {class_name}")
            return

        fig = Figure(figsize=(8, 6))
        ax = fig.add_subplot(111)

        result = self.evaluator.results[class_name]

        # Проверка, что есть оба класса для ROC кривой
        unique_true = np.unique(result['y_true'])
        if len(unique_true) < 2:
            ax.text(0.5, 0.5, 'ROC кривая недоступна\n(только один класс в данных)',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'ROC кривая - {class_name}')
        else:
            fpr, tpr, _ = roc_curve(result['y_true'], result['y_scores'])
            roc_auc = auc(fpr, tpr)

            ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC кривая (AUC = {roc_auc:.3f})')
            ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.05)
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'ROC кривая - {class_name}')
            ax.legend(loc="lower right")
            ax.grid(True, alpha=0.3)

        self.show_matplotlib_window(fig, f"ROC кривая - {class_name}")

    def show_distribution(self):
        selected = self.results_tree.selection()
        if not selected:
            messagebox.showwarning("Предупреждение", "Выберите модель в таблице результатов")
            return

        class_name = self.results_tree.item(selected[0])['values'][0]

        if class_name not in self.evaluator.results:
            messagebox.showerror("Ошибка", f"Нет данных для модели {class_name}")
            return

        fig = Figure(figsize=(14, 8), dpi=100)
        ax = fig.add_subplot(111)

        result = self.evaluator.results[class_name]
        pos_scores = result['y_scores'][result['y_true'] == 1]
        neg_scores = result['y_scores'][result['y_true'] == 0]

        n_bins = min(50, int(len(pos_scores) / 10) + 5)

        if len(pos_scores) > 0:
            ax.hist(pos_scores, bins=n_bins, alpha=0.7, label=f'{class_name}',
                    color='green', density=True, edgecolor='darkgreen', linewidth=0.5)
        if len(neg_scores) > 0:
            ax.hist(neg_scores, bins=n_bins, alpha=0.7, label=f'Другие классы',
                    color='red', density=True, edgecolor='darkred', linewidth=0.5)

        ax.axvline(x=0.5, color='blue', linestyle='--', linewidth=2, label='Порог (0.5)')
        ax.set_xlabel('Вероятность принадлежности к целевому классу', fontsize=14)
        ax.set_ylabel('Плотность распределения', fontsize=14)
        ax.set_title(f'Распределение предсказаний - {class_name}', fontsize=16, fontweight='bold')
        ax.legend(fontsize=12, loc='upper right')
        ax.grid(True, alpha=0.3, linestyle='--')

        ax.set_xlim(-0.05, 1.05)

        all_values = list(pos_scores) + list(neg_scores)
        if all_values:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.15)

        ax.tick_params(axis='both', which='major', labelsize=12)

        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

        fig.subplots_adjust()

        self.show_matplotlib_window(fig, f"Распределение предсказаний - {class_name}")

    def show_comparison_chart(self):
        if not self.evaluator.results:
            messagebox.showwarning("Предупреждение", "Сначала выполните оценку моделей")
            return

        fig = Figure(figsize=(12, 6))
        ax = fig.add_subplot(111)

        metrics_data = {}
        valid_models = []

        for class_name in self.evaluator.results.keys():
            metrics = self.evaluator.get_metrics(class_name)
            if metrics:
                metrics_data[class_name] = metrics
                valid_models.append(class_name)

        if not valid_models:
            messagebox.showwarning("Предупреждение", "Нет данных для отображения")
            return

        x = np.arange(len(valid_models))
        width = 0.2
        multiplier = 0

        for metric_name in ['accuracy', 'precision', 'recall', 'f1', 'auc']:
            values = [metrics_data[class_name][metric_name] for class_name in valid_models]
            offset = width * multiplier
            ax.bar(x + offset, values, width, label=metric_name.capitalize())
            multiplier += 1

        ax.set_ylabel('Значение метрики')
        ax.set_title('Сравнение метрик всех бинарных классификаторов')
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(valid_models, rotation=45, ha='right')
        ax.legend(loc='lower right')
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis='y')

        fig.tight_layout()
        self.show_matplotlib_window(fig, "Сравнение моделей")

    def show_full_report(self):
        selected = self.results_tree.selection()
        if not selected:
            messagebox.showwarning("Предупреждение", "Выберите модель в таблице результатов")
            return

        class_name = self.results_tree.item(selected[0])['values'][0]

        if class_name not in self.evaluator.results:
            messagebox.showerror("Ошибка", f"Нет данных для модели {class_name}")
            return

        report_window = tk.Toplevel(self.root)
        report_window.title(f"Отчет - {class_name}")
        report_window.geometry("800x600")

        text_widget = tk.Text(report_window, wrap="word", font=('Courier', 10))
        text_widget.pack(fill="both", expand=True)

        scrollbar = ttk.Scrollbar(text_widget)
        scrollbar.pack(side="right", fill="y")
        text_widget.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=text_widget.yview)

        metrics = self.evaluator.get_metrics(class_name)

        if not metrics:
            text_widget.insert(1.0, f"Нет данных для модели {class_name}")
            text_widget.config(state="disabled")
            return

        report = f"""
ОТЧЕТ О ТЕСТИРОВАНИИ МОДЕЛИ

Модель: {class_name}

ОСНОВНЫЕ МЕТРИКИ:
Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)
Precision: {metrics['precision']:.4f} ({metrics['precision'] * 100:.2f}%)
Recall:    {metrics['recall']:.4f} ({metrics['recall'] * 100:.2f}%)
F1-Score:  {metrics['f1']:.4f} ({metrics['f1'] * 100:.2f}%)
AUC:       {metrics['auc']:.4f} ({metrics['auc'] * 100:.2f}%)

СТАТИСТИКА ТЕСТОВЫХ ДАННЫХ:
Всего примеров:     {metrics['total_samples']}
Положительных ({class_name}): {metrics['positive_samples']}
Отрицательных (другие классы): {metrics['negative_samples']}

МАТРИЦА ОШИБОК:
"""
        cm = metrics['confusion_matrix']
        if cm.shape == (2, 2):
            report += f"""
                Предсказано
                Не {class_name}    {class_name}
Истинно:
Не {class_name}        {cm[0, 0]:5d}      {cm[0, 1]:5d}
{class_name:12s}        {cm[1, 0]:5d}      {cm[1, 1]:5d}
"""

        report += f"""

ДОПОЛНИТЕЛЬНАЯ СТАТИСТИКА:
"""

        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()

            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0
            fpr_metric = fp / (fp + tn) if (fp + tn) > 0 else 0
            fnr_metric = fn / (fn + tp) if (fn + tp) > 0 else 0

            report += f"""
Specificity (TNR): {specificity:.4f} ({specificity * 100:.2f}%)
NPV:              {npv:.4f} ({npv * 100:.2f}%)
False Positive Rate: {fpr_metric:.4f} ({fpr_metric * 100:.2f}%)
False Negative Rate: {fnr_metric:.4f} ({fnr_metric * 100:.2f}%)
"""
        text_widget.insert(1.0, report)
        text_widget.config(state="disabled")

        ttk.Button(report_window, text="Закрыть", command=report_window.destroy).pack(pady=10)

    def show_matplotlib_window(self, fig, title):
        window = tk.Toplevel(self.root)
        window.title(title)
        window.geometry("900x700")

        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        button_frame = ttk.Frame(window)
        button_frame.pack(pady=10)

        ttk.Button(button_frame, text="Сохранить",
                   command=lambda: self.save_figure(fig)).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Закрыть",
                   command=window.destroy).pack(side="left", padx=5)

    def save_figure(self, fig):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("All files", "*.*")]
        )
        if file_path:
            fig.savefig(file_path, dpi=150, bbox_inches='tight')
            messagebox.showinfo("Успех", f"График сохранен в {file_path}")

    def clear_classification(self):
        self.results_text.delete(1.0, tk.END)
        self.image_label.config(image="", text="Изображение не загружено")
        self.progress_var.set(0)
        self.status_var.set("Готов к работе")

    def clear_evaluation(self):
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        self.eval_models_listbox.delete(0, tk.END)
        self.evaluator.results = {}
        self.evaluator.models = []
        self.eval_status_var.set("Готов к оценке")

    def update_progress(self, value):
        self.progress_var.set(value)

    def run(self):
        self.root.mainloop()


def main():
    app = BinaryClassifierApp()
    app.run()


if __name__ == "__main__":
    main()