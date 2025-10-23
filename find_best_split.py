import numpy as np
import random

def calculate_impurity(data, len_R):
    p_0 = data[data[:, 1] == 0].shape[0] / data.shape[0]
    p_1 = 1 - p_0
    h = 1 - p_0**2 - p_1**2
    return (data.shape[0] / len_R) * h

def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """

    # Prepare data structure
    data = np.column_stack((feature_vector, target_vector))
    R_len = feature_vector.shape[0]
    # Handle case when feature_vector is constant
    if np.all(feature_vector == feature_vector[0]):
        rand_int = random.randint(1, data.shape[0] - 2)
        left, right = np.array(data[:rand_int], dtype=object), np.array(data[rand_int:], dtype=object)
        ginis = np.array([-calculate_impurity(left, R_len) - calculate_impurity(right, R_len)])
        thresholds = np.full(feature_vector.shape[0] - 1, rand_int)
        return thresholds, ginis, thresholds[0], ginis[0]
    # Create thresholds
    thresholds = np.sort((feature_vector[:-1] + feature_vector[1:]) / 2)
    # Create left and right descendants for each threshold
    left = np.array([data[data[:, 0] < t] for t in thresholds], dtype=object)
    right = np.array([data[data[:, 0] >= t] for t in thresholds], dtype=object)
    # Filter thresholds from those that lead to empty descendants
    left_len = np.array(list(map(len, left)))    
    invalid_indexes = np.nonzero((left_len == 0) | (left_len == feature_vector.shape[0]))[0]
    mask = np.ones(len(thresholds), dtype=bool)
    mask[invalid_indexes] = False
    thresholds = thresholds[mask]
    # Filter empty left and right descendants
    left = left[mask]
    right = right[mask]
    # Calculate Gini for each threshold
    ginis = np.array([-calculate_impurity(l, R_len) - calculate_impurity(r, R_len) for l, r in zip(left, right)])
    # Find the best threshold and Gini
    gini_best_idx = np.argmax(ginis)
    threshold_best = thresholds[gini_best_idx]
    gini_best = ginis[gini_best_idx]
        
    return thresholds, ginis, threshold_best, gini_best


thresholds, ginis, threshold_best, gini_best = find_best_split(np.array([ 1,2,3,4]), np.array([0, 1, 0, 1]))
print("Thresholds:", thresholds)
print("Ginis:", ginis)
print("Best Threshold:", threshold_best)
print("Best Gini:", gini_best)