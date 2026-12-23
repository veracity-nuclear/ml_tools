from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Dict, Mapping, Optional, Type, Union, Sequence, Any
from concurrent.futures import ProcessPoolExecutor
import warnings
import numpy as np
import h5py

from ml_tools.model import build_feature_processor, _PREDICTION_STRATEGY_REGISTRY
from ml_tools.model.state import SeriesCollection
from ml_tools.model.feature_processor import (
    FeatureProcessor,
    NoProcessing
)

FeatureSpec = Union[Dict[str, FeatureProcessor], str, Sequence[str]]


def merge_input_features(models: Mapping[str, PredictionStrategy]) -> Dict[str, FeatureProcessor]:
    """Merge compatible input processor maps from named prediction strategies.

    Parameters
    ----------
    models : Mapping[str, PredictionStrategy]
        Named strategies whose input feature definitions should be combined.

    Returns
    -------
    Dict[str, FeatureProcessor]
        Ordered union of the strategies' input feature definitions.

    Raises
    ------
    AssertionError
        If multiple strategies define different processors for the same input
        feature.
    """
    combined = {}
    for model_name, model in models.items():
        for name, processor in model.input_features.items():
            if name in combined and combined[name] != processor:
                raise AssertionError(
                    f"Input processor mismatch for '{name}' in model '{model_name}'; "
                    "access input_features on the individual models."
                )
            combined.setdefault(name, processor)
    return combined


class PredictionStrategy(ABC):
    """ An abstract class for prediction strategies. Not meant to be instantiated directly.

    Attributes
    ----------
    input_features : Dict[str, FeatureProcessor]
        Input feature and processor pairs, keyed by feature name.
    input_feature_names : List[str]
        Ordered input feature names.
    predicted_features : Dict[str, FeatureProcessor]
        Output feature and processor pairs, keyed by feature name.
    isTrained : bool
        Whether or not this model has been trained
    """

    @property
    def input_features(self) -> Dict[str, FeatureProcessor]:
        return self._input_features

    @input_features.setter
    def input_features(self, input_features: FeatureSpec) -> None:
        input_features = self.create_feature_processor_map(input_features)
        self._input_features = {}
        for feature, processor in input_features.items():
            assert feature not in self._predicted_features, f"'{feature}' is also a predicted feature"
            self._input_features[feature] = processor

    @property
    def input_feature_names(self) -> List[str]:
        return list(self.input_features)

    @property
    def predicted_features(self) -> Dict[str, FeatureProcessor]:
        return self._predicted_features

    @predicted_features.setter
    def predicted_features(self, predicted_features: FeatureSpec) -> None:
        predicted_features = self.create_feature_processor_map(predicted_features)
        assert len(predicted_features) > 0, "predicted_features must be non-empty"
        input_feature_names = set(self.input_feature_names)
        self._predicted_features = {}
        for feature, processor in predicted_features.items():
            assert isinstance(feature, str) and feature, "predicted feature keys must be non-empty strings"
            assert isinstance(processor, FeatureProcessor), f"Invalid processor for '{feature}'"
            assert feature not in input_feature_names, f"'{feature}' is also an input feature"
            self._predicted_features[feature] = processor
        self._predicted_feature_order = list(predicted_features.keys())
        self._predicted_feature_sizes = None

    @property
    def predicted_feature_names(self) -> List[str]:
        return list(self._predicted_feature_order)

    @property
    @abstractmethod
    def isTrained(self) -> bool:
        pass


    def __init__(self):
        self._predicted_features = {}
        self._predicted_feature_order = []
        self._predicted_feature_sizes = None
        self._input_features = {}

    @staticmethod
    def create_feature_processor_map(features: FeatureSpec) -> Dict[str, FeatureProcessor]:
        """Normalize feature specs into a name -> processor mapping.

        Parameters
        ----------
        features : FeatureSpec
            Feature specification in one of three forms:
            - Dict[str, FeatureProcessor]: explicit feature/processor mapping
            - str: a single feature name (mapped to NoProcessing)
            - Sequence[str]: feature names (mapped to NoProcessing)
        Returns
        -------
        Dict[str, FeatureProcessor]
            Normalized feature/processor mapping.

        Raises
        ------
        TypeError
            If features is not a dict, string, or sequence of strings.
        AssertionError
            If entries are invalid.
        """
        if isinstance(features, dict):
            feature_map = features
        elif isinstance(features, str):
            feature_map = {features: NoProcessing()}
        elif isinstance(features, (list, tuple)):
            feature_map = {name: NoProcessing() for name in features}
        else:
            raise TypeError("features must be a dict, string, or list/tuple of strings")

        for name, processor in feature_map.items():
            assert isinstance(name, str) and name, "feature names must be non-empty strings"
            assert isinstance(processor, FeatureProcessor), f"Invalid processor for '{name}'"
        return feature_map

    @staticmethod
    def features_to_dict(features: Dict[str, FeatureProcessor]) -> Dict[str, Dict[str, Any]]:
        """Serialize feature/processor mappings into dictionary payloads.

        Parameters
        ----------
        features : Dict[str, FeatureProcessor]
            Feature/processor pairs keyed by feature name.

        Returns
        -------
        Dict[str, Dict[str, Any]]
            Serialized feature mapping suitable for strategy config dictionaries.
        """
        return {name: processor.to_dict() for name, processor in features.items()}

    @staticmethod
    def features_from_dict(features: Dict[str, Dict[str, Any]]) -> Dict[str, FeatureProcessor]:
        """Deserialize feature/processor mappings from dictionary payloads.

        Parameters
        ----------
        features : Dict[str, Dict[str, Any]]
            Serialized feature mapping keyed by feature name.

        Returns
        -------
        Dict[str, FeatureProcessor]
            Feature/processor pairs keyed by feature name.
        """
        return {name: FeatureProcessor.from_dict(payload) for name, payload in features.items()}


    @abstractmethod
    def train(self,
              train_data: SeriesCollection,
              validation_data: Optional[SeriesCollection] = None,
              num_procs: int = 1,
              *,
              validation_split: float = 0.2,
              validation_seed: Optional[int] = 42) -> None:
        """Train the prediction strategy using an optional validation policy.

        Parameters
        ----------
        train_data : SeriesCollection
            State series used to fit the model.
        validation_data : SeriesCollection, optional
            State series used for validation by strategies that require it. When
            supplied, this collection takes precedence over validation_split and
            is not included in model parameter updates.
        num_procs : int
            Number of parallel processors used during training.
        validation_split : float
            Fraction of train_data reserved for validation when validation_data
            is omitted and the strategy requires validation. Must be strictly
            between 0 and 1 when used. Because whole series are assigned, the
            realized fraction may differ for small collections.
        validation_seed : int, optional
            Random seed used when splitting train_data for validation.

        Notes
        -----
        Strategies that do not require validation accept and ignore
        validation_data, validation_split, and validation_seed. Strategies that
        require validation must use explicit validation_data when supplied and
        otherwise derive it from train_data using validation_split and
        validation_seed.
        """


    @staticmethod
    def preprocess_features(series_collection: SeriesCollection,
                            features: Dict[str, FeatureProcessor],
                            num_procs: int = 1) -> np.ndarray:
        """ Preprocesses all the input state series into the series of processed features of the model

        Parameters
        ----------
        series_collection : SeriesCollection
            The list of state series to be pre-processed into a collection of model input series
        features : Dict[str, FeatureProcessor]
            Feature/processor pairs specifying what to preprocess and how to do so
        num_procs : int
            The number of parallel processors to use when processing the data

        Returns
        -------
        np.ndarray
            The preprocessed collection of state series input features. All series are padded
            with 0.0 to match the length of the longest series.
        """
        assert num_procs > 0, f"num_procs must be > 0, got {num_procs}"

        # NoProcessing leaves values unchanged, so skip the cost of process_features.
        if all(isinstance(processor, NoProcessing) for processor in features.values()):
            return series_collection.to_array(list(features))

        transforms = {name: processor.preprocess for name, processor in features.items()}
        return series_collection.process_features(transforms, num_procs=num_procs).to_array(list(features))


    @staticmethod
    def postprocess_features(data_array:     np.ndarray,
                             series_lengths: Optional[List[int]],
                             feature_order:  List[str],
                             feature_sizes:  Dict[str, int],
                             features:       Dict[str, FeatureProcessor],
                             num_procs:      int = 1) -> SeriesCollection:
        """Convert data arrays into post-processed series collections.

        Parameters
        ----------
        data_array : np.ndarray
            Data array of shape (num_series, max_timesteps, output_dim).
        series_lengths : Optional[List[int]]
            True lengths for each series. If not provided, assumes all series
            are full length.
        feature_order : List[str]
            Ordered list of output feature names corresponding to the vectorized array.
        feature_sizes : Dict[str, int]
            Mapping from feature name to output width in the vectorized array.
        features : Dict[str, FeatureProcessor]
            Feature/processor pairs used for post-processing each output feature.
        num_procs : int
            The number of parallel processors to use when post-processing the data.

        Returns
        -------
        SeriesCollection
            Series collection of predicted states, trimmed to each series length.
        """
        assert num_procs > 0, f"num_procs must be > 0, got {num_procs}"
        if series_lengths is None:
            series_lengths = [data_array.shape[1]] * data_array.shape[0]

        total_size = sum(feature_sizes[name] for name in feature_order)
        assert data_array.shape[2] == total_size, \
            f"Predicted output dim {data_array.shape[2]} does not match expected {total_size}"

        processed_collection = SeriesCollection.from_array(data_array, feature_order, feature_sizes, series_lengths)
        # NoProcessing leaves values unchanged, so skip the cost of process_features.
        if all(isinstance(processor, NoProcessing) for processor in features.values()):
            return processed_collection

        transforms = {name: features[name].postprocess for name in feature_order}
        return processed_collection.process_features(transforms, num_procs=num_procs)

    def __eq__(self, other: object) -> bool:
        """Structural equality for prediction strategies.

        Compares class/type, predicted feature, input feature mapping (keys and
        processors). Subclasses should call
        super().__eq__(other) and then compare their own configuration fields.
        """
        if self is other:
            return True
        if type(self) is not type(other):
            return False

        assert isinstance(other, PredictionStrategy)

        same_pred = (set(self.predicted_features) == set(other.predicted_features) and
                     all(proc == other.predicted_features[key]
                         for key, proc in self.predicted_features.items()))
        same_inputs = (set(self.input_features) == set(other.input_features) and
                       all(proc == other.input_features[key]
                           for key, proc in self.input_features.items()))

        return same_pred and same_inputs

    def save_model(self, file_name: str) -> None:
        """ A method for saving a trained model

        Parameters
        ----------
        file_name : str
            The name of the file to export the model to
        """
        file_name = file_name if file_name.endswith(".h5") else file_name + ".h5"
        with h5py.File(file_name, 'w') as h5_file:
            self.write_model_to_hdf5(h5_file)

    def write_model_to_hdf5(self, h5_group: h5py.Group) -> None:
        """ A method for saving base-class data for a trained model

        Parameters
        ----------
        h5_group : h5py.Group
            An opened, writeable HDF5 group or file handle
        """
        # Vector columns follow insertion order, not alphabetical feature names.
        # Track groups for older readers and store explicit order for new readers.
        pred_group = h5_group.create_group('predicted_features', track_order=True)
        pred_order = self.predicted_feature_names
        h5_group.create_dataset('predicted_feature_order', data=pred_order, dtype=h5py.string_dtype())
        for name in pred_order:
            self.predicted_features[name].to_hdf5(pred_group.create_group(name))
        if self._predicted_feature_sizes is not None:
            sizes = [self._predicted_feature_sizes[name] for name in pred_order]
            h5_group.create_dataset('predicted_feature_sizes', data=sizes)
        input_features_group = h5_group.create_group('input_features', track_order=True)
        h5_group.create_dataset('input_feature_order', data=list(self.input_features), dtype=h5py.string_dtype())
        for name, feature in self.input_features.items():
            feature.to_hdf5(input_features_group.create_group(name))

    def load_model(self, h5_group: h5py.Group) -> None:
        """ A method for loading base-class data for a trained model

        Parameters
        ----------
        h5_group : h5py.Group
            An opened HDF5 group or file handle
        """
        pred_group = h5_group['predicted_features']
        pred_order = self._read_feature_order(h5_group, 'predicted_features', 'predicted_feature_order')
        predicted_features = {}
        for name in pred_order:
            # Read the type from the HDF5 group instead of using the feature name
            processor_type = pred_group[name]['type'][()].decode('utf-8')
            predicted_features[name] = build_feature_processor(processor_type, pred_group[name])
        self.predicted_features = predicted_features
        if 'predicted_feature_sizes' in h5_group:
            sizes = [int(v) for v in h5_group['predicted_feature_sizes'][()]]
            if len(sizes) != len(pred_order):
                raise ValueError('predicted_feature_sizes does not match the output feature order')
            self._predicted_feature_sizes = dict(zip(pred_order, sizes))
        input_features = {}
        input_order = self._read_feature_order(h5_group, 'input_features', 'input_feature_order')
        for name in input_order:
            feature = h5_group['input_features'][name]
            # Read the type from the HDF5 group instead of using the feature name
            processor_type = feature['type'][()].decode('utf-8')
            input_features[name] = build_feature_processor(processor_type, feature)
        self.input_features = input_features

    @staticmethod
    def from_hdf5_group(group: h5py.Group) -> PredictionStrategy:
        """Build a registered prediction strategy from an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            HDF5 group containing a serialized prediction strategy and its
            ``strategy_type`` identifier.

        Returns
        -------
        PredictionStrategy
            Reconstructed instance of the registered prediction-strategy
            subclass identified by the group.
        """
        strategy_type = group.attrs.get('strategy_type')
        if strategy_type is None and 'strategy_type' in group:
            strategy_type = group['strategy_type'][()]
        if isinstance(strategy_type, np.ndarray):
            strategy_type = strategy_type[()]
        if isinstance(strategy_type, (bytes, np.bytes_)):
            strategy_type = strategy_type.decode('utf-8')

        strategy_cls = _PREDICTION_STRATEGY_REGISTRY.get(strategy_type)
        if strategy_cls is None:
            raise KeyError(f"Unknown PredictionStrategy type in HDF5: {strategy_type}")

        instance = strategy_cls.__new__(strategy_cls)
        PredictionStrategy.__init__(instance)
        instance.load_model(group)
        return instance

    @staticmethod
    def _read_feature_order(h5_group: h5py.Group, group_name: str, order_name: str) -> List[str]:
        if order_name not in h5_group:
            # Legacy files did not save order. Their original training order
            # cannot be inferred here; callers need the original configuration.
            if len(h5_group[group_name]) > 1:
                warnings.warn(
                    f"Legacy model has multiple {group_name} but does not record their order; "
                    "the loaded order may not match the original training order.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return list(h5_group[group_name])
        order = h5_group[order_name].asstr()[()].tolist()
        if len(order) != len(set(order)) or set(order) != set(h5_group[group_name]):
            raise ValueError(f'{order_name} does not match {group_name}')
        return order

    @classmethod
    @abstractmethod
    def read_from_file(cls, file_name: str) -> Type[PredictionStrategy]:
        """ A method for loading a trained model from a file

        Parameters
        ----------
        file_name : str
            The name of the file to load the model from
        """
        raise NotImplementedError


    def predict(self,
                series_collection: SeriesCollection,
                num_procs:         int = 1,
    ) -> SeriesCollection:
        """Approximate predicted features for each state in each series.

        Parameters
        ----------
        series_collection : SeriesCollection
            The input state series collection which to predict outputs for
        num_procs : int, optional
            The number of processes to use for parallel processing, by default 1

        Returns
        -------
        SeriesCollection
            Series collection of predicted states. Each state contains only
            the predicted features. Padding is removed, so only real timesteps
            from the input are returned.
        """
        assert num_procs > 0, f"num_procs must be > 0, got {num_procs}"
        processed_inputs = PredictionStrategy.preprocess_features(series_collection,
                                                                  self.input_features,
                                                                  num_procs=num_procs)
        raw_predictions = self.predict_processed_inputs(processed_inputs, num_procs=num_procs)
        series_lengths = [len(series) for series in series_collection]
        return PredictionStrategy.postprocess_features(raw_predictions,
                                                       series_lengths,
                                                       self.predicted_feature_names,
                                                       self._predicted_feature_sizes,
                                                       self.predicted_features,
                                                       num_procs=num_procs)


    def predict_processed_inputs(self, processed_inputs: np.ndarray, num_procs: int = 1) -> np.ndarray:
        """Predict target values from preprocessed, padded inputs.

        Parameters
        ----------
        processed_inputs : np.ndarray
            Preprocessed and padded input features.

        Returns
        -------
        np.ndarray
            Array of shape (num_series, max_timesteps, output_dim) containing
            predictions for each series. No NaN padding adjustments are made.
        """
        assert num_procs > 0, f"num_procs must be > 0, got {num_procs}"
        assert self.isTrained

        y = np.asarray(self._predict_all(processed_inputs, num_procs=num_procs), dtype=np.float32)

        return y


    def _predict_all(self, series_collection: np.ndarray, num_procs: int = 1) -> np.ndarray:
        """ The method that predicts the target values corresponding to the given state series collection

        Target value in this case refers either directly to the predicted feature if
        no bias model is present, or the error of the bias model, in the case that a
        bias model is present.

        Parameters
        ----------
        series_collection : np.ndarray
            The preprocessed and padded state series collection in np.array format for which
            to predict the target value
        num_procs : int
            The number of parallel processors to use when predicting the data

        Returns
        -------
        np.ndarray
            The predicted target values for each state in each series
        """
        assert num_procs > 0, f"num_procs must be > 0, got {num_procs}"
        if num_procs <= 1:
            return np.asarray([self._predict_one(series) for series in series_collection])

        series_list = list(series_collection)
        with ProcessPoolExecutor(max_workers=num_procs) as executor:
            return np.asarray(list(executor.map(self._predict_one, series_list)))


    def _get_targets(self, series_collection: SeriesCollection, num_procs: int = 1) -> np.ndarray:
        """ The method that extracts the target values for each state for training

        Target value in this case refers either directly to the predicted feature if
        no bias model is present, or the error of the bias model, in the case that a
        bias model is present.

        Target values are returned as a padded array if the series are of varying
        lengths, with 0.0 used for padding.

        Parameters
        ----------
        series_collection : SeriesCollection
            The state series collection to extract / derive the target values from

        Returns
        -------
        np.ndarray
            The target values of each state of each series to use in training
        """

        assert num_procs > 0, f"num_procs must be > 0, got {num_procs}"
        state = series_collection[0][0]
        self._predicted_feature_sizes = {name: int(len(state[name]))
                                         for name in self.predicted_feature_names}

        targets = PredictionStrategy.preprocess_features(series_collection,
                                                         self.predicted_features,
                                                         num_procs=num_procs)

        return targets

    @classmethod
    def from_dict(cls,
                  strategy_dict: Dict[str, Any],
                  input_features: Optional[FeatureSpec] = None,
                  predicted_features: Optional[FeatureSpec] = None) -> PredictionStrategy:
        """Construct a prediction strategy from a canonical serialized payload.

        Parameters
        ----------
        strategy_dict : Dict[str, Any]
            Strategy payload with keys:
            - ``strategy_type``: registered strategy class name
            - ``input_features``: serialized input feature/processor mapping (optional)
            - ``predicted_features``: serialized predicted feature/processor mapping (optional)
            - ``params``: strategy-specific parameter dictionary
        input_features : Optional[FeatureSpec]
            Optional feature override. If provided, ``strategy_dict`` must not contain
            ``input_features``.
        predicted_features : Optional[FeatureSpec]
            Optional predicted-feature override. If provided, ``strategy_dict`` must not contain
            ``predicted_features``.

        Returns
        -------
        PredictionStrategy
            A configured, untrained strategy instance.
        """
        strategy_type = strategy_dict.get("strategy_type")
        assert strategy_type is not None, "'strategy_type' is required in strategy_dict"
        strategy_cls = _PREDICTION_STRATEGY_REGISTRY.get(strategy_type)
        if strategy_cls is None:
            raise KeyError(f"Unknown PredictionStrategy type: {strategy_type}")

        strategy_dict_input_features = strategy_dict.get("input_features")
        strategy_dict_predicted_features = strategy_dict.get("predicted_features")

        if input_features is not None:
            assert strategy_dict_input_features is None, \
                "When 'input_features' parameter is provided, strategy_dict must not contain 'input_features'"
        if predicted_features is not None:
            assert strategy_dict_predicted_features is None, \
                "When 'predicted_features' parameter is provided, strategy_dict must not contain 'predicted_features'"

        if input_features is None:
            assert (strategy_dict_input_features is None) or isinstance(strategy_dict_input_features, dict), \
                "'input_features' in strategy_dict must be a dict when provided"
            if isinstance(strategy_dict_input_features, dict):
                resolved_input_features = strategy_cls.features_from_dict(strategy_dict_input_features)
            else:
                resolved_input_features = None
        else:
            resolved_input_features = strategy_cls.create_feature_processor_map(input_features)

        if predicted_features is None:
            assert (strategy_dict_predicted_features is None) or isinstance(strategy_dict_predicted_features, dict), \
                "'predicted_features' in strategy_dict must be a dict when provided"
            if isinstance(strategy_dict_predicted_features, dict):
                resolved_predicted_features = strategy_cls.features_from_dict(strategy_dict_predicted_features)
            else:
                resolved_predicted_features = None
        else:
            resolved_predicted_features = strategy_cls.create_feature_processor_map(predicted_features)

        params = strategy_dict.get("params", {})
        assert isinstance(params, dict), "'params' must be a dict"

        return strategy_cls._from_params_dict(  # pylint: disable=protected-access
            params=params,
            input_features=resolved_input_features,
            predicted_features=resolved_predicted_features,
        )

    @classmethod
    def _from_params_dict(cls,
                          params: Dict[str, Any],
                          input_features: Optional[FeatureSpec],
                          predicted_features: Optional[FeatureSpec]) -> PredictionStrategy:
        """Construct a strategy instance from serialized params and feature maps.

        Parameters
        ----------
        params : Dict[str, Any]
            Strategy-specific parameter dictionary. Keys and values are defined by
            each concrete strategy implementation.
        input_features : Optional[FeatureSpec]
            Normalized input feature mapping to use when constructing the
            strategy. In this method, values are expected to already be
            ``Dict[str, FeatureProcessor]`` when provided.
        predicted_features : Optional[FeatureSpec]
            Normalized predicted feature mapping to use when constructing the
            strategy. In this method, values are expected to already be
            ``Dict[str, FeatureProcessor]`` when provided.

        Returns
        -------
        PredictionStrategy
            A configured, untrained strategy instance of ``cls``.
        """
        assert input_features is not None, \
            f"{cls.__name__} requires input_features in strategy_dict or from_dict arguments"
        assert predicted_features is not None, \
            f"{cls.__name__} requires predicted_features in strategy_dict or from_dict arguments"
        instance = cls(input_features=input_features,
                       predicted_features=predicted_features,
                       **params)
        return instance

    def _serialized_input_features(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """Serialize input features, or return ``None`` when they are derived."""
        return self.features_to_dict(self.input_features)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this strategy to the canonical payload format.

        Returns
        -------
        Dict[str, Any]
            Strategy payload with ``strategy_type``, serialized or derived
            ``input_features``, serialized ``predicted_features``, and
            strategy-specific ``params``.
        """
        return {
            "strategy_type": type(self).__name__,
            "input_features": self._serialized_input_features(),
            "predicted_features": self.features_to_dict(self.predicted_features),
            "params": self._params_to_dict(),
        }

    @abstractmethod
    def _params_to_dict(self) -> Dict[str, Any]:
        """Serialize strategy-specific construction parameters.

        Returns
        -------
        Dict[str, Any]
            A dictionary containing only strategy-specific configuration needed
            to reconstruct an equivalent untrained instance via
            :meth:`PredictionStrategy.from_dict`.
        """


    @abstractmethod
    def _predict_one(self, state_series: np.ndarray) -> np.ndarray:
        """ The method that predicts the target values corresponding to the given state series

        Target value in this case refers either directly to the predicted feature if
        no bias model is present, or the error of the bias model, in the case that a
        bias model is present.

        Parameters
        ----------
        state_series : np.ndarray
            The input state series for which to predict the target values

        Returns
        -------
        np.ndarray
            The predicted target values for each state of the series
        """
