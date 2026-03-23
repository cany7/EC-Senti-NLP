"""
Classification Architectures Backend
"""
import numpy as np
from src.config import logger

def create_model(model_name: str, **kwargs):
    if model_name == 'bilstm':
        return BERTBiLSTM(**kwargs)
    elif model_name == 'classifier':
        return BERTClassifier(**kwargs)
    elif model_name == 'xgboost':
        return BERTXGBoost(**kwargs)
    elif model_name == 'svm':
        return BERTSVM(**kwargs)
    else:
        raise ValueError(f"Unknown architecture defined: {model_name}")


class BERTBiLSTM:
    def __init__(self, **kwargs):
        self.lstm_units = kwargs.get('lstm_units', 128)
        self.embedding_dim = kwargs.get('embedding_dim', 768)
        self.max_len = kwargs.get('max_len', 128)
        self.epochs = kwargs.get('epochs', 5)
        self.model = None

    def build_model(self):
        logger.info("Initializing TensorFlow Neural Core lazily...")
        from tensorflow.keras import layers, Model, Input

        input_tensor = Input(shape=(self.max_len, self.embedding_dim))
        x = layers.Bidirectional(layers.LSTM(self.lstm_units))(input_tensor)
        output_tensor = layers.Dense(3, activation='softmax')(x)
        self.model = Model(inputs=input_tensor, outputs=output_tensor)
        self.model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
        return self.model

    def train(self, X_train, y_train, X_val=None, y_val=None, class_weight=None, **kwargs):
        if self.model is None:
            self.build_model()

        fit_kwargs = {
            'epochs': self.epochs,
            'batch_size': 32,
            'verbose': 1,
        }
        if X_val is not None and y_val is not None:
            fit_kwargs['validation_data'] = (X_val, y_val)
        if class_weight:
            fit_kwargs['class_weight'] = class_weight

        self.model.fit(X_train, y_train, **fit_kwargs)

    def predict(self, X_test):
        probs = self.model.predict(X_test)
        return np.argmax(probs, axis=-1), probs


class BERTClassifier:
    def __init__(self, **kwargs):
        self.hidden_dim = kwargs.get('hidden_dim', 128)
        self.dropout = kwargs.get('dropout', 0.4)
        self.embedding_dim = kwargs.get('embedding_dim', 768)
        self.initial_learning_rate = kwargs.get('initial_learning_rate', 3.0e-5)
        self.min_learning_rate = kwargs.get('min_learning_rate', 1.0e-6)
        self.focal_gamma = kwargs.get('focal_gamma', 4.0)
        self.epochs = kwargs.get('epochs', 8)
        self.model = None
        self.class_weight_vector = None

    def _build_focal_loss(self, alpha_vector):
        import tensorflow as tf

        alpha = tf.constant(alpha_vector, dtype=tf.float32)
        gamma = tf.constant(self.focal_gamma, dtype=tf.float32)

        def focal_loss(y_true, y_pred):
            y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
            y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
            one_hot = tf.one_hot(y_true, depth=3)
            p_t = tf.reduce_sum(one_hot * y_pred, axis=-1)
            alpha_t = tf.reduce_sum(one_hot * alpha, axis=-1)
            ce = -tf.math.log(p_t)
            loss = alpha_t * tf.pow(1.0 - p_t, gamma) * ce
            return tf.reduce_mean(loss)

        return focal_loss

    def build_model(self, class_weight=None, steps_per_epoch=100):
        import tensorflow as tf
        from tensorflow.keras import layers, Sequential

        alpha = np.ones(3, dtype=np.float32)
        if class_weight:
            for cls_idx, weight in class_weight.items():
                alpha[int(cls_idx)] = float(weight)
        self.class_weight_vector = alpha

        alpha_ratio = self.min_learning_rate / self.initial_learning_rate if self.initial_learning_rate > 0 else 0.0
        lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=self.initial_learning_rate,
            decay_steps=max(1, int(self.epochs * steps_per_epoch)),
            alpha=alpha_ratio,
        )

        optimizer = tf.keras.optimizers.AdamW(learning_rate=lr_schedule)
        self.model = Sequential([
            layers.Input(shape=(self.embedding_dim,)),
            layers.Dense(self.hidden_dim, activation='gelu'),
            layers.Dropout(self.dropout),
            layers.Dense(3, activation='softmax')
        ])
        self.model.compile(
            optimizer=optimizer,
            loss=self._build_focal_loss(alpha),
            metrics=['accuracy']
        )
        return self.model

    def train(self, X_train, y_train, X_val=None, y_val=None, class_weight=None, **kwargs):
        if self.model is None:
            steps_per_epoch = max(1, len(X_train) // 64)
            self.build_model(class_weight=class_weight, steps_per_epoch=steps_per_epoch)

        fit_kwargs = {
            'epochs': self.epochs,
            'batch_size': 64,
            'verbose': 1,
        }
        if X_val is not None and y_val is not None:
            fit_kwargs['validation_data'] = (X_val, y_val)

        self.model.fit(X_train, y_train, **fit_kwargs)

    def predict(self, X_test):
        probs = self.model.predict(X_test)
        return np.argmax(probs, axis=-1), probs


class BERTXGBoost:
    def __init__(self, **kwargs):
        self.max_depth = kwargs.get('max_depth', 5)
        self.min_child_weight = kwargs.get('min_child_weight', 1)
        self.max_delta_step = kwargs.get('max_delta_step', 5)
        self.learning_rate = kwargs.get('learning_rate', 0.2)
        self.n_estimators = kwargs.get('n_estimators', 300)
        self.subsample = kwargs.get('subsample', 0.7)
        self.colsample_bytree = kwargs.get('colsample_bytree', 0.6)
        self.reg_lambda = kwargs.get('reg_lambda', 1.0)
        self.gamma = kwargs.get('gamma', 0.0)
        self.pca_components = kwargs.get('pca_components', 100)
        self.random_search_iter = kwargs.get('random_search_iter', 20)
        self.cv_folds = kwargs.get('cv_folds', 3)
        self.early_stopping_rounds = kwargs.get('early_stopping_rounds', 20)
        self.search_space = kwargs.get('search_space', {})
        self.model = None
        self.pca = None
        self.best_params_ = {}

    def _base_params(self, seed):
        return {
            'objective': 'multi:softprob',
            'eval_metric': 'mlogloss',
            'random_state': seed,
            'max_depth': self.max_depth,
            'min_child_weight': self.min_child_weight,
            'max_delta_step': self.max_delta_step,
            'learning_rate': self.learning_rate,
            'n_estimators': self.n_estimators,
            'subsample': self.subsample,
            'colsample_bytree': self.colsample_bytree,
            'reg_lambda': self.reg_lambda,
            'gamma': self.gamma,
        }

    def build_model(self, seed=42, extra_params=None):
        import xgboost as xgb
        model_params = self._base_params(seed)
        if extra_params:
            model_params.update(extra_params)
        self.model = xgb.XGBClassifier(**model_params)
        return self.model

    def train(self, X_train, y_train, X_val=None, y_val=None, sample_weight=None, seed=42, **kwargs):
        from sklearn.decomposition import PCA
        from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

        self.pca = PCA(n_components=self.pca_components, random_state=seed)
        X_train_pca = self.pca.fit_transform(X_train)
        X_val_pca = self.pca.transform(X_val) if X_val is not None else None

        final_params = self._base_params(seed)
        if self.search_space and self.random_search_iter > 0:
            logger.info("Running XGBoost RandomizedSearchCV for hyperparameter optimization...")
            candidate = self.build_model(seed=seed)
            search = RandomizedSearchCV(
                estimator=candidate,
                param_distributions=self.search_space,
                n_iter=self.random_search_iter,
                scoring='f1_macro',
                cv=StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=seed),
                random_state=seed,
                n_jobs=-1,
                verbose=0,
            )

            fit_params = {}
            if sample_weight is not None:
                fit_params['sample_weight'] = sample_weight
            search.fit(X_train_pca, y_train, **fit_params)
            self.best_params_ = search.best_params_
            final_params.update(self.best_params_)

        self.build_model(seed=seed, extra_params=final_params)
        fit_kwargs = {}
        if sample_weight is not None:
            fit_kwargs['sample_weight'] = sample_weight
        if X_val_pca is not None and y_val is not None:
            fit_kwargs['eval_set'] = [(X_val_pca, y_val)]
            fit_kwargs['early_stopping_rounds'] = self.early_stopping_rounds
            fit_kwargs['verbose'] = False

        self.model.fit(X_train_pca, y_train, **fit_kwargs)

    def predict(self, X_test):
        X_test_pca = self.pca.transform(X_test) if self.pca is not None else X_test
        probs = self.model.predict_proba(X_test_pca)
        preds = self.model.predict(X_test_pca)
        return preds, probs


class BERTSVM:
    def __init__(self, **kwargs):
        self.C = kwargs.get('C', 1.0)
        self.kernel = kwargs.get('kernel', 'rbf')
        self.gamma = kwargs.get('gamma', 'scale')
        self.probability = kwargs.get('probability', True)
        self.class_weight = kwargs.get('class_weight', 'balanced')
        self.model = None

    def build_model(self):
        from sklearn.svm import SVC
        self.model = SVC(
            probability=self.probability,
            C=self.C,
            kernel=self.kernel,
            gamma=self.gamma,
            class_weight=self.class_weight,
            random_state=42,
        )
        return self.model

    def train(self, X_train, y_train, sample_weight=None, **kwargs):
        if self.model is None:
            self.build_model()
        fit_kwargs = {}
        if sample_weight is not None:
            fit_kwargs['sample_weight'] = sample_weight
        self.model.fit(X_train, y_train, **fit_kwargs)

    def predict(self, X_test):
        probs = self.model.predict_proba(X_test)
        preds = self.model.predict(X_test)
        return preds, probs