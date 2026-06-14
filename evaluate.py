import tensorflow as tf
import numpy as np
import os
import glob
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import seaborn as sns

class BinaryClassifierTester:
    def __init__(self, dataset_path='dataset/train', img_size=(380, 380)):
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.models = []
        self.results = {}

    def find_models(self, pattern='*.keras'):
        model_files = glob.glob(pattern)
        for model_file in model_files:
            class_name = model_file.replace('.keras', '').replace('binary_model_', '')
            self.models.append({
                'path': model_file,
                'class_name': class_name,
                'model': None
            })
        print(f"Найдено моделей: {len(self.models)}")
        for m in self.models:
            print(f"  - {m['class_name']} ({m['path']})")
        return self.models

    def load_models(self):
        for model_info in self.models:
            print(f"Загрузка модели {model_info['class_name']}...")
            model_info['model'] = tf.keras.models.load_model(model_info['path'])

    def get_all_classes(self):
        classes = [d for d in os.listdir(self.dataset_path)
                   if os.path.isdir(os.path.join(self.dataset_path, d))]
        return sorted(classes)

    def collect_test_data(self, max_images_per_class=50):
        all_classes = self.get_all_classes()
        test_data = []  # (image_path, true_class)

        for class_name in all_classes:
            class_path = os.path.join(self.dataset_path, class_name)
            images = glob.glob(os.path.join(class_path, '*.jpg')) + \
                     glob.glob(os.path.join(class_path, '*.png')) + \
                     glob.glob(os.path.join(class_path, '*.jpeg'))

            # Берем первые N изображений из каждого класса
            for img_path in images[:max_images_per_class]:
                test_data.append((img_path, class_name))

        print(f"Собрано тестовых изображений: {len(test_data)}")
        return test_data

    def predict_image(self, model, image_path, class_name):
        img = image.load_img(image_path, target_size=self.img_size)
        img_array = image.img_to_array(img)
        img_array = preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array, verbose=0)

        # [prob_not_target, prob_target]
        prob_target = predictions[0][1]

        return prob_target

    def test_model(self, model_info, test_data):
        model = model_info['model']
        target_class = model_info['class_name']

        y_true = []
        y_scores = []
        y_pred = []

        print(f"\nТестирование модели: {target_class}")

        for img_path, true_class in test_data:
            prob_target = self.predict_image(model, img_path, target_class)

            # Определяем истинную метку (1 если это целевой класс, иначе 0)
            true_label = 1 if true_class == target_class else 0

            # Предсказание с порогом 0.5
            pred_label = 1 if prob_target >= 0.5 else 0

            y_true.append(true_label)
            y_scores.append(prob_target)
            y_pred.append(pred_label)

        # Сохраняем результаты
        self.results[target_class] = {
            'y_true': np.array(y_true),
            'y_scores': np.array(y_scores),
            'y_pred': np.array(y_pred),
            'target_class': target_class
        }

        return y_true, y_scores, y_pred

    def plot_confusion_matrix(self, target_class, save=False):
        result = self.results[target_class]
        cm = confusion_matrix(result['y_true'], result['y_pred'])

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=[f'Не {target_class}', target_class],
                    yticklabels=[f'Не {target_class}', target_class])
        plt.title(f'Матрица ошибок - {target_class}')
        plt.ylabel('Истинный класс')
        plt.xlabel('Предсказанный класс')

        if save:
            plt.savefig(f'confusion_matrix_{target_class}.png', dpi=150, bbox_inches='tight')
        plt.show()

    def plot_roc_curve(self, target_class, save=False):
        result = self.results[target_class]
        fpr, tpr, thresholds = roc_curve(result['y_true'], result['y_scores'])
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'ROC кривая (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC кривая - {target_class}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)

        if save:
            plt.savefig(f'roc_curve_{target_class}.png', dpi=150, bbox_inches='tight')
        plt.show()

        return roc_auc

    def plot_prediction_distribution(self, target_class, save=False):
        result = self.results[target_class]

        # Разделяем предсказания для положительных и отрицательных примеров
        pos_scores = result['y_scores'][result['y_true'] == 1]
        neg_scores = result['y_scores'][result['y_true'] == 0]

        # Динамический расчет количества бинов
        n_bins = min(50, int(len(pos_scores) / 10) + 5)

        fig = plt.figure(figsize=(14, 8), dpi=100)
        ax = fig.add_subplot(111)

        if len(pos_scores) > 0:
            ax.hist(pos_scores, bins=n_bins, alpha=0.7, label=f'{target_class}',
                    color='green', density=True, edgecolor='darkgreen', linewidth=0.5)
        if len(neg_scores) > 0:
            ax.hist(neg_scores, bins=n_bins, alpha=0.7, label=f'Другие классы',
                    color='red', density=True, edgecolor='darkred', linewidth=0.5)

        ax.axvline(x=0.5, color='blue', linestyle='--', linewidth=2, label='Порог (0.5)')
        ax.set_xlabel('Вероятность принадлежности к целевому классу', fontsize=14)
        ax.set_ylabel('Плотность распределения', fontsize=14)
        ax.set_title(f'Распределение предсказаний - {target_class}', fontsize=16, fontweight='bold')
        ax.legend(fontsize=12, loc='upper right')
        ax.grid(True, alpha=0.3, linestyle='--')

        ax.set_xlim(-0.05, 1.05)

        # Автоматическая подстройка верхней границы по Y
        all_values = list(pos_scores) + list(neg_scores)
        if all_values:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.15)

        ax.tick_params(axis='both', which='major', labelsize=12)

        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

        fig.subplots_adjust()

        if save:
            plt.savefig(f'distribution_{target_class}.png', dpi=150, bbox_inches='tight')
        plt.show()

    def print_classification_report(self, target_class):
        result = self.results[target_class]
        print(f"Отчет для модели: {target_class}")
        print(classification_report(result['y_true'], result['y_pred'],
                                    target_names=[f'Не {target_class}', target_class]))

        # Дополнительная статистика
        accuracy = np.mean(result['y_true'] == result['y_pred'])
        print(f"Accuracy: {accuracy:.3f}")
        print(f"Всего тестовых примеров: {len(result['y_true'])}")
        print(f"Положительных (класс {target_class}): {sum(result['y_true'])}")
        print(f"Отрицательных (другие классы): {len(result['y_true']) - sum(result['y_true'])}")

    def plot_comparison_bar_chart(self, save=False):
        metrics = {}

        for target_class, result in self.results.items():
            accuracy = np.mean(result['y_true'] == result['y_pred'])
            cm = confusion_matrix(result['y_true'], result['y_pred'])

            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            else:
                precision = recall = f1 = 0

            metrics[target_class] = {
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1
            }

        # Построение графика
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(metrics))
        width = 0.2
        multiplier = 0

        for metric_name in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
            values = [metrics[class_name][metric_name] for class_name in metrics.keys()]
            offset = width * multiplier
            ax.bar(x + offset, values, width, label=metric_name)
            multiplier += 1

        ax.set_ylabel('Значение метрики')
        ax.set_title('Сравнение метрик всех бинарных классификаторов')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(metrics.keys(), rotation=45, ha='right')
        ax.legend(loc='lower right')
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        if save:
            plt.savefig('models_comparison.png', dpi=150, bbox_inches='tight')
        plt.show()

    def run_full_test(self, max_images_per_class=50, save_plots=False):
        print("Начало тестирования всех бинарных классификаторов")

        # Поиск и загрузка моделей
        self.find_models()
        if not self.models:
            print("Модели не найдены!")
            return

        self.load_models()

        # Сбор тестовых данных
        test_data = self.collect_test_data(max_images_per_class)

        # Тестирование каждой модели
        for model_info in self.models:
            self.test_model(model_info, test_data)

        # Вывод результатов и построение графиков
        for model_info in self.models:
            target_class = model_info['class_name']

            # Вывод отчета
            self.print_classification_report(target_class)

            # Построение графиков
            print(f"\nПостроение графиков для {target_class}...")
            self.plot_confusion_matrix(target_class, save=save_plots)
            auc_value = self.plot_roc_curve(target_class, save=save_plots)
            self.plot_prediction_distribution(target_class, save=save_plots)
            print(f"AUC: {auc_value:.3f}")
            print("-" * 60)

        # Сравнительная гистограмма
        self.plot_comparison_bar_chart(save=save_plots)

        print("Тестирование завершено")

def main():
    tester = BinaryClassifierTester(dataset_path='dataset/train', img_size=(380, 380))

    # Запускаем полное тестирование
    # max_images_per_class - сколько изображений из каждого класса использовать для тестирования
    # save_plots - сохранять ли графики в файлы
    tester.run_full_test(max_images_per_class=50, save_plots=True)

if __name__ == "__main__":
    main()