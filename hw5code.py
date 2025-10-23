import numpy as np
import pandas as pd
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
    
    ginis = - (left_total / len(feature_vector_sorted)) * H_left - (right_total / len(feature_vector_sorted)) * H_right    
    gini_argmax = np.argmax(ginis)

    return thresholds, ginis, thresholds[gini_argmax], ginis[gini_argmax]


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf
    
    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]): # все объекты в листе относятся к одному классу
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return
        
        is_max_depth_reached = self._max_depth is not None and depth >= self._max_depth
        is_min_samples_split_reached = self._min_samples_split is not None and len(sub_y) < self._min_samples_split
        
        if is_max_depth_reached or is_min_samples_split_reached:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return
 
        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature]) # { 'red': 10, 'blue': 6, 'green': 3 }   {2.0: 4, 1.0: 3, 0.0: 3}
                clicks = Counter(sub_X[sub_y == 1, feature]) # { 'red': 2, 'blue': 1 }   {2.0: 2, 1.0: 1}
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    ratio[key] = current_click / current_count # { red: 0.2, 'blue': 0.16, 'green': 0.0 } Ratio: {2.0: 0.5, 1.0: 0.3333333333333333, 0.0: 0.0}
                '''
                sorted(ratio.items(), key=lambda x: x[1]) --> ('green', 0.0), ('blue', 0.16), ('red', 0.2)
                map(lambda x: x[1], sorted(ratio.items(), key=lambda x: x[1])) --> map object
                list(map_object) --> ['green', 'blue', 'red']
                '''
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                '''
                list(range(len(sorted_categories))) --> [0,1,2]]
                zip(sorted_categories, list(range(len(sorted_categories)))) --> zip_object ('green', 0), ('blue', 1), ('red', 2)
                dict(zip_object) --> { 'green': 0, 'blue': 1, 'red': 2 }
                '''
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))
                '''
                map(lambda x: categories_map[x], sub_X[:, feature]) --> map_object all categories in some feature are replaced with their indices
                list(map_object) --> [0, 1, 2, 0, 1, ...] where 0 is 'green', 1 is 'blue', 2 is 'red'
                np.array(list) --> numpy array with indices of categories
                '''
                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError

            if np.all(feature_vector == feature_vector[0]):  # не получается разбить
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y)
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError       
        
        left_child = sub_X[split]
        right_child = sub_X[np.logical_not(split)]
        
        if self._min_samples_leaf is not None and (left_child.shape[0] < self._min_samples_leaf or
            right_child.shape[0] < self._min_samples_leaf):
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return
               
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(left_child, sub_y[split], node["left_child"], depth + 1)
        self._fit_node(right_child, sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node['type'] == 'terminal':
            return node['class']
        feature = node['feature_split']
        if self._feature_types[feature] == 'real':
            if x[feature] < node['threshold']:
                return self._predict_node(x, node['left_child'])
            else:
                return self._predict_node(x, node['right_child'])
        elif self._feature_types[feature] == 'categorical':
            if x[feature] in node['categories_split']:
                return self._predict_node(x, node['left_child'])
            else:
                return self._predict_node(x, node['right_child'])
        else:
            raise ValueError("Unknown feature type")

    def fit(self, X, y):
        X = X.values
        y = y.values
        self._fit_node(X, y, self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)

class LinearRegressionTree():
    def __init__(self, feature_types, base_model_type=None, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        pass
