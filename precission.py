import numpy as np


def build_precision_recall_curve(
    true_labels: np.ndarray, predicted_probas: np.ndarray
) -> np.ndarray:
    """
    Данная функция строит PR-кривую для задачи бинарной классификации.
    В случае, когда нет ни одного объекта положительного класса функция должна вызывать ValueError().

    Args:
        true_labels (np.ndarray): Массив истинных меток класса. Состоит из 0 и 1.
            1 считается меткой положительного класса.
        predicted_probas (np.ndarray): Массив предсказанных вероятностей принадлежности объекта
            к положительному классу.

    Returns:
        np.ndarray: Массив размерами (len(true_labels)+1, 2), где в каждой строчке стоит пара (precision, recall), первым элементом всегда идет (0, 1)
    """
    if np.sum(true_labels) == 0:
        raise ValueError
    
    sorted_indices = np.argsort(predicted_probas)[::-1]
    sorted_labels = true_labels[sorted_indices]    
    res = [[0.0, 1.0]]
    total = np.sum(true_labels)
    tp = 0
    fp = 0
    for label in sorted_labels:
        if label == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / total
        precision = tp / (tp + fp)
        res.append([recall, precision])
    
    return np.array(res)