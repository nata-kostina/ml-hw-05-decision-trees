import numpy as np
from collections import Counter
import random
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
    def gini(p0, p1):
        return 1 - p1**2 - p0**2
    
    sorted_idxs = np.argsort(feature_vector)
    feature_vector_sorted = feature_vector[sorted_idxs]
    target_vector_sorted = target_vector[sorted_idxs]
    
    diff = np.diff(feature_vector_sorted)
    mask = diff != 0
    
    thresholds = (feature_vector_sorted[:-1] + feature_vector_sorted[1:]) / 2
    thresholds = thresholds[mask]
    
    if(thresholds.size == 0):
        nb_left = random.randint(1, len(feature_vector_sorted) - 2)
        nb_right = len(feature_vector_sorted) - nb_left
        
        left_p1 = np.sum(target_vector_sorted[:nb_left] == 1) / nb_left
        left_p0 = np.sum(target_vector_sorted[:nb_left] == 0) / nb_left
        right_p1 = np.sum(target_vector_sorted[nb_left:] == 1) / nb_right
        right_p0 = np.sum(target_vector_sorted[nb_left:] == 0) / nb_right
        
        H_left = gini(left_p0, left_p1)
        H_right = gini(right_p0, right_p1)
        
        gini = - (nb_left / len(feature_vector_sorted)) * H_left - (nb_right / len(feature_vector_sorted)) * H_right    
        return np.array([feature_vector_sorted[0]]), np.array([gini]), feature_vector_sorted[0], gini
    
    is_class_1 = target_vector_sorted == 1
    is_class_0 = target_vector_sorted == 0
    
    cum_1 = np.cumsum(is_class_1)
    cum_0 = np.cumsum(is_class_0)
    
    left_1 = cum_1[:-1][mask]
    left_0 = cum_0[:-1][mask]
    left_total = left_1 + left_0
    
    right_1 = cum_1[-1] - left_1
    right_0 = cum_0[-1] - left_0
    right_total = right_1 + right_0
    
    left_p1 = left_1 / left_total
    left_p0 = left_0 / left_total
    right_p1 = right_1 / right_total
    right_p0 = right_0 / right_total
    
    H_left = gini(left_p0, left_p1)
    H_right = gini(right_p0, right_p1)
    
    try:
        ginis = - (left_total / len(feature_vector_sorted)) * H_left - (right_total / len(feature_vector_sorted)) * H_right    
        gini_argmax = np.argmin(ginis)
    except Exception as e:
        raise ValueError(f'feature_vector {feature_vector}, target_vector {target_vector}, thresholds {thresholds}, ginis {ginis}, error: {e}')

    return thresholds, ginis, thresholds[gini_argmax], ginis[gini_argmax]

thresholds, ginis, threshold_best, gini_best = find_best_split(np.array([1,1,1,1]), np.array([0, 1, 0, 1]))
print("Thresholds:", thresholds)
print("Ginis:", ginis)
print("Best Threshold:", threshold_best)
print("Best Gini:", gini_best)