
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR


def multioutput_f_regression(X, y):
    """
    多输出F统计量评分函数。

    对10个SOH输出分别计算F统计量，
    然后对每个输入特征的F统计量取平均值。
    """

    y = np.asarray(y)

    if y.ndim == 1:
        y = y.reshape(-1, 1)

    scores_list = []
    pvalues_list = []

    for i in range(y.shape[1]):

        scores, pvalues = f_regression(
            X, y[:, i]
        )

        scores = np.nan_to_num(
            scores,
            nan=0.0,
            posinf=np.finfo(np.float64).max,
            neginf=0.0
        )

        pvalues = np.nan_to_num(
            pvalues,
            nan=1.0,
            posinf=1.0,
            neginf=0.0
        )

        scores_list.append(scores)
        pvalues_list.append(pvalues)

    mean_scores = np.mean(
        np.stack(scores_list, axis=0),
        axis=0
    )

    mean_pvalues = np.mean(
        np.stack(pvalues_list, axis=0),
        axis=0
    )

    return mean_scores, mean_pvalues


class Model_SVR:

    def __init__(
        self,
        selected_features=100,
        polynomial_degree=2,
        C=1.0,
        epsilon=0.05,
        gamma='scale'
    ):

        super(Model_SVR, self).__init__()

        self.selected_features = selected_features

        # SVR模型完整处理流程
        self.model = Pipeline([

            # 1. 特征标准化
            ('scaler', StandardScaler()),

            # 2. 特征选择
            ('select', SelectKBest(
                score_func=multioutput_f_regression,
                k=selected_features
            )),

            # 3. 多项式特征映射
            ('poly', PolynomialFeatures(
                degree=polynomial_degree,
                include_bias=False
            )),

            # 4. 多输出SVR回归
            ('regressor', MultiOutputRegressor(
                SVR(
                    kernel='rbf',
                    C=C,
                    epsilon=epsilon,
                    gamma=gamma
                ),
                n_jobs=1
            ))
        ])

    @staticmethod
    def reshape_input(X):

        X = np.asarray(X)

        if X.ndim == 4:
            X = X.reshape(X.shape[0], -1)

        elif X.ndim != 2:
            raise ValueError(
                f"输入数据维度错误: {X.shape}"
            )

        return X

    def fit(self, X, y):

        X = self.reshape_input(X)

        y = np.asarray(y)

        if y.ndim == 1:
            y = y.reshape(-1, 1)

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                "输入样本数量与标签数量不一致"
            )

        if X.shape[1] < self.selected_features:
            raise ValueError(
                "输入特征数量小于设定的特征筛选数量"
            )

        self.model.fit(X, y)

        return self

    def predict(self, X):

        X = self.reshape_input(X)

        return self.model.predict(X)

    def get_selected_features(self):

        return self.model.named_steps[
            'select'
        ].get_support()

