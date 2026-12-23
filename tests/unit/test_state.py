import pytest
import os
import h5py
from numpy.testing import assert_allclose, assert_almost_equal
import numpy as np
import pandas as pd
import pandas.testing as pdt
from ml_tools import State, StateSeries, SeriesCollection
from ml_tools.utils.h5_utils import get_groups_with_prefix
from ml_tools import State, RelativeNormalPerturbator


def test_read_states_from_hdf5_replace_slash(tmp_path):
    file_name = tmp_path / "nested_state.h5"
    with h5py.File(file_name, "w") as h5_file:
        state_group = h5_file.create_group("set_000001")
        outputs_group = state_group.create_group("outputs")
        outputs_group.create_dataset("cips_index", data=np.array([1.0, 2.0]))
        outputs_group.create_dataset("fine_detector", data=np.array([3.0, 4.0]))

    states = State.read_states_from_hdf5(
        file_name=str(file_name),
        features=["outputs/cips_index", "outputs/fine_detector"],
        states=["set_000001"],
        replace_slash=True,
    )

    assert len(states) == 1
    assert list(states[0].features.keys()) == ["outputs_cips_index", "outputs_fine_detector"]
    assert_allclose(states[0]["outputs_cips_index"], [1.0, 2.0])
    assert_allclose(states[0]["outputs_fine_detector"], [3.0, 4.0])


def test_read_states_from_hdf5_false_with_duplicate_basenames(tmp_path):
    file_name = tmp_path / "nested_state_duplicates.h5"
    with h5py.File(file_name, "w") as h5_file:
        state_group = h5_file.create_group("set_000001")
        outputs_group = state_group.create_group("outputs")
        results_group = state_group.create_group("results")
        # Both groups have a dataset named "index" - same basename
        outputs_group.create_dataset("index", data=np.array([1.0, 2.0]))
        results_group.create_dataset("index", data=np.array([3.0, 4.0]))

    states = State.read_states_from_hdf5(
        file_name=str(file_name),
        features=["outputs/index", "results/index"],
        states=["set_000001"],
        replace_slash=False,
    )

    assert len(states) == 1
    # First feature gets basename "index", second should fallback to "results_index"
    # due to duplicate key resolution in from_hdf5
    assert "index" in states[0].features
    assert "results_index" in states[0].features
    assert_allclose(states[0]["index"], [1.0, 2.0])
    assert_allclose(states[0]["results_index"], [3.0, 4.0])


def test_state():

    data_file    = os.path.dirname(__file__)+"/test_data.h5"
    state_groups = get_groups_with_prefix(data_file, "set_", 1)
    features     = ["average_enrichment", "boron_concentration", "measured_fixed_detector"]
    states       = State.read_states_from_hdf5(data_file, features, state_groups)

    assert len(states) == 1

    state = states[0]
    state["average_enrichment"] = np.nan_to_num(state["average_enrichment"], nan=0.)

    assert len(state["average_enrichment"])      == 9
    assert len(state["boron_concentration"])     == 1
    assert len(state["measured_fixed_detector"]) == 7

    actual_average_enrichment      = state["average_enrichment"]
    actual_boron_concentration     = state["boron_concentration"]
    actual_measured_fixed_detector = state["measured_fixed_detector"]

    expected_average_enrichment      = [0., 0., 0., 0., 4.37, 4.59, 3.87, 3.95, 4.64]
    expected_boron_concentration     = [1439.7208691037854]
    expected_measured_fixed_detector = [0.729616659550453, 1.08741813179624, 1.15960534546973, 1.16407884412748, 1.13889237591912, 1.05279742857571, 0.617740889411089]

    assert_allclose(actual_average_enrichment,      expected_average_enrichment)
    assert_allclose(actual_boron_concentration,     expected_boron_concentration)
    assert_allclose(actual_measured_fixed_detector, expected_measured_fixed_detector)

    actual_df   = SeriesCollection([StateSeries([state])]).to_dataframe(["average_enrichment", "boron_concentration"])
    expected_df = pd.DataFrame({"series_index": [0], "state_index": [0],
                                "average_enrichment_0": [   0], "average_enrichment_1": [   0], "average_enrichment_2": [   0],
                                "average_enrichment_3": [   0], "average_enrichment_4": [4.37], "average_enrichment_5": [4.59],
                                "average_enrichment_6": [3.87], "average_enrichment_7": [3.95], "average_enrichment_8": [4.64],
                                "boron_concentration": [1439.7208691037854]
    }).set_index(["series_index", "state_index"])
    pdt.assert_frame_equal(actual_df, expected_df, check_dtype=False)

    loaded_collection = SeriesCollection.from_dataframe(
        SeriesCollection([StateSeries([state])]).to_dataframe(features),
        features=features,
    )
    assert isinstance(loaded_collection[0], StateSeries)

    state = loaded_collection[0][0]
    actual_average_enrichment      = state["average_enrichment"]
    actual_boron_concentration     = state["boron_concentration"]
    actual_measured_fixed_detector = state["measured_fixed_detector"]
    assert_allclose(actual_average_enrichment,      expected_average_enrichment)
    assert_allclose(actual_boron_concentration,     expected_boron_concentration)
    assert_allclose(actual_measured_fixed_detector, expected_measured_fixed_detector)

    perturbators = {"measured_fixed_detector": RelativeNormalPerturbator(0.5),
                    "boron_concentration":     RelativeNormalPerturbator(0.2)}

    perturbed_states = State.perturb_states(perturbators, states)
    assert isinstance(perturbed_states, StateSeries)

    perturbed_boron_concentration     = perturbed_states[0]["boron_concentration"]
    perturbed_measured_fixed_detector = perturbed_states[0]["measured_fixed_detector"]

    assert not(np.allclose(actual_boron_concentration, perturbed_boron_concentration))
    assert not(np.allclose(actual_measured_fixed_detector, perturbed_measured_fixed_detector))

def test_state_mean_std_max_min():

    series = StateSeries([
        State({"feature_1": 10.0, "feature_2": 120.0}),
        State({"feature_1": 9.0, "feature_2": 115.0}),
        State({"feature_1": 12.0, "feature_2": 130.0}),
    ])

    # Test mean
    assert_almost_equal(series.mean(["feature_1"]), 10.333333333333334)
    assert_almost_equal(series.mean(["feature_2"]), 121.666666666666667)
    assert_almost_equal(series.mean(), [10.33333333333334, 121.666666666666667])

    # Test std
    assert_almost_equal(series.std(["feature_1"]), 1.247219129)
    assert_almost_equal(series.std(["feature_2"]), 6.236095645)
    assert_almost_equal(series.std(), [1.247219129, 6.236095645])

    # Test max
    assert_almost_equal(series.max(["feature_1"]), 12.0)
    assert_almost_equal(series.max(["feature_2"]), 130.0)
    assert_almost_equal(series.max(), [12.0, 130.0])

    # Test min
    assert_almost_equal(series.min(["feature_1"]), 9.0)
    assert_almost_equal(series.min(["feature_2"]), 115.0)
    assert_almost_equal(series.min(), [9.0, 115.0])

def test_state_series():
    def compare_series(series1, series2):
        assert len(series1) == len(series2)
        for i in range(len(series1)):
            assert series1[i].features == series2[i].features
            for feat in series1[i].features:
                assert_almost_equal(series1[i][feat], series2[i][feat])

    test_dir = os.path.join(os.path.dirname(__file__), "test_state")
    if not os.path.exists(test_dir):
        os.mkdir(test_dir)

    series = StateSeries([
        State({"feature1": 10.0, "feature2": 120.0}),
        State({"feature1": 9.0, "feature2": 115.0}),
        State({"feature1": 12.0, "feature2": 130.0}),
    ])

    # Test csv
    series.to_csv(os.path.join(test_dir, "test_state_series.csv"))
    loaded_series = StateSeries.from_csv(os.path.join(test_dir, "test_state_series.csv"), features=series.features)
    compare_series(series, loaded_series)

    # Test hdf5
    file_name = os.path.join(test_dir, "test_state_series.h5")
    series.to_hdf5(file_name)
    with h5py.File(file_name, "r") as h5_file:
        state_series = list(h5_file.keys())
    loaded_series = StateSeries.from_hdf5(file_name    = file_name,
                                          features     = series.features,
                                          state_series = state_series)
    compare_series(series, loaded_series)

    # Test to_dataframe
    df = series.to_dataframe(features=series.features)
    expected_df = pd.DataFrame({
        "feature1": [10.0, 9.0, 12.0],
        "feature2": [120.0, 115.0, 130.0]
    })
    pdt.assert_frame_equal(df, expected_df, check_dtype=False)

    # Test from_dataframe
    loaded_series = StateSeries.from_dataframe(expected_df, features=series.features)
    compare_series(series, loaded_series)

    # Test to numpy
    np_array = series.to_numpy()
    expected_array = np.array([[10.0, 120.0],
                                [9.0, 115.0],
                                [12.0, 130.0]])
    assert np.array_equal(np_array, expected_array)

    # Cleanup
    os.remove(os.path.join(test_dir, "test_state_series.csv"))
    os.remove(os.path.join(test_dir, "test_state_series.h5"))
    os.rmdir(test_dir)

def test_state_featurewise():
    left = State({"a": np.array([1.0, 2.0]), "b": np.array([3.0])})
    right = State({"a": np.array([10.0, 20.0]), "b": np.array([4.0])})

    combined = left.featurewise(np.add, right)
    assert set(combined.features.keys()) == {"a", "b"}
    assert_allclose(combined["a"], [11.0, 22.0])
    assert_allclose(combined["b"], [7.0])

    subset = left.featurewise(np.subtract, right, features=["a"], keep_only_modified=True)
    assert set(subset.features.keys()) == {"a"}
    assert_allclose(subset["a"], [-9.0, -18.0])

def test_state_process_features():
    state = State({"a": np.array([1.0, 2.0]), "b": np.array([3.0]), "c": np.array([4.0])})

    processed = state.process_features({
        "a": lambda data: data * 2.0,
        "b": lambda data: data + 10.0,
    })

    assert list(processed.features.keys()) == ["a", "b"]
    assert_allclose(processed["a"], [2.0, 4.0])
    assert_allclose(processed["b"], [13.0])

def test_state_series_featurewise_serial_and_parallel():
    left = StateSeries([
        State({"a": np.array([1.0]), "b": np.array([2.0])}),
        State({"a": np.array([3.0]), "b": np.array([4.0])}),
        State({"a": np.array([5.0]), "b": np.array([6.0])}),
    ])
    right = StateSeries([
        State({"a": np.array([10.0]), "b": np.array([20.0])}),
        State({"a": np.array([30.0]), "b": np.array([40.0])}),
        State({"a": np.array([50.0]), "b": np.array([60.0])}),
    ])

    serial = left.featurewise(np.subtract, right, features=["a"], num_procs=1, keep_only_modified=True)
    assert len(serial) == 3
    assert serial[0].features.keys() == {"a"}
    assert_allclose(serial[0]["a"], [-9.0])
    assert_allclose(serial[1]["a"], [-27.0])
    assert_allclose(serial[2]["a"], [-45.0])

    parallel = left.featurewise(np.subtract, right, features=["a"], num_procs=2, keep_only_modified=True)
    assert len(parallel) == 3
    assert parallel[0].features.keys() == {"a"}
    assert_allclose(parallel[0]["a"], [-9.0])
    assert_allclose(parallel[1]["a"], [-27.0])
    assert_allclose(parallel[2]["a"], [-45.0])

def test_state_series_to_array_and_from_array():
    series = StateSeries([
        State({"a": np.array([1.0, 2.0]), "b": np.array([3.0])}),
        State({"a": np.array([4.0, 5.0]), "b": np.array([6.0])}),
    ])

    actual = series.to_array(features=["a", "b"], series_length=3, pad_value=-1.0)

    assert_allclose(actual,
                    np.array([[1.0, 2.0, 3.0],
                              [4.0, 5.0, 6.0],
                              [-1.0, -1.0, -1.0]]))

    restored = StateSeries.from_array(actual,
                                      feature_order=["a", "b"],
                                      feature_sizes={"a": 2, "b": 1},
                                      series_length=2)

    assert len(restored) == 2
    assert restored.features == ["a", "b"]
    assert_allclose(restored[0]["a"], [1.0, 2.0])
    assert_allclose(restored[0]["b"], [3.0])
    assert_allclose(restored[1]["a"], [4.0, 5.0])
    assert_allclose(restored[1]["b"], [6.0])

def test_state_series_process_features():
    series = StateSeries([
        State({"a": np.array([1.0, 2.0]), "b": np.array([10.0]), "c": np.array([100.0])}),
        State({"a": np.array([3.0, 4.0]), "b": np.array([20.0]), "c": np.array([200.0])}),
    ])

    processed = series.process_features({
        "a": lambda data: data + 1.0,
        "b": lambda data: data / 10.0,
    })

    assert len(processed) == 2
    assert processed.features == ["a", "b"]
    assert_allclose(processed[0]["a"], [2.0, 3.0])
    assert_allclose(processed[1]["a"], [4.0, 5.0])
    assert_allclose(processed[0]["b"], [1.0])
    assert_allclose(processed[1]["b"], [2.0])

def test_state_series_process_features_array_like_objects():
    class Reading:
        def __init__(self, value):
            self.value = value

        def __array__(self, dtype=None, copy=None):
            return np.array([self.value], dtype=dtype)

    series = StateSeries([State({"a": Reading(1.0)}), State({"a": Reading(2.0)})])

    # Array-like objects reach the transform unconverted and can be returned from it
    doubled = series.process_features({"a": lambda batch: [Reading(2.0 * item.value) for item in batch]})
    assert [state["a"].value for state in doubled] == [2.0, 4.0]
    assert_allclose(doubled.to_array(), [[2.0], [4.0]])

    with pytest.raises(AssertionError):
        series.process_features({"a": lambda batch: [batch[0]]})

def test_series_collection_featurewise_parallel():
    left = SeriesCollection([
        StateSeries([State({"a": 1.0}), State({"a": 2.0})]),
        StateSeries([State({"a": 3.0}), State({"a": 4.0})]),
    ])
    right = SeriesCollection([
        StateSeries([State({"a": 10.0}), State({"a": 20.0})]),
        StateSeries([State({"a": 30.0}), State({"a": 40.0})]),
    ])

    combined = left.featurewise(np.add, right, num_procs=2)
    assert len(combined) == 2
    assert_allclose(combined[0][0]["a"], [11.0])
    assert_allclose(combined[0][1]["a"], [22.0])
    assert_allclose(combined[1][0]["a"], [33.0])
    assert_allclose(combined[1][1]["a"], [44.0])

def test_series_collection_to_array_and_from_array():
    collection = SeriesCollection([
        StateSeries([
            State({"a": np.array([1.0]), "b": np.array([2.0, 3.0])}),
            State({"a": np.array([4.0]), "b": np.array([5.0, 6.0])}),
        ]),
        StateSeries([
            State({"a": np.array([7.0]), "b": np.array([8.0, 9.0])}),
        ]),
    ])

    padded = collection.to_array(features=["a", "b"], pad_value=-1.0)

    assert padded.shape == (2, 2, 3)
    assert_allclose(padded,
                    np.array([[[1.0, 2.0, 3.0],
                               [4.0, 5.0, 6.0]],
                              [[7.0, 8.0, 9.0],
                               [-1.0, -1.0, -1.0]]]))

    restored = SeriesCollection.from_array(padded,
                                           feature_order=["a", "b"],
                                           feature_sizes={"a": 1, "b": 2},
                                           series_lengths=[2, 1])

    assert len(restored) == 2
    assert len(restored[0]) == 2
    assert len(restored[1]) == 1
    assert_allclose(restored[0][0]["a"], [1.0])
    assert_allclose(restored[0][0]["b"], [2.0, 3.0])
    assert_allclose(restored[0][1]["a"], [4.0])
    assert_allclose(restored[0][1]["b"], [5.0, 6.0])
    assert_allclose(restored[1][0]["a"], [7.0])
    assert_allclose(restored[1][0]["b"], [8.0, 9.0])

def test_series_collection_process_features():
    collection = SeriesCollection([
        StateSeries([
            State({"a": np.array([1.0]), "b": np.array([2.0, 3.0]), "c": np.array([100.0])}),
            State({"a": np.array([4.0]), "b": np.array([5.0, 6.0]), "c": np.array([200.0])}),
        ]),
        StateSeries([
            State({"a": np.array([7.0]), "b": np.array([8.0, 9.0]), "c": np.array([300.0])}),
        ]),
    ])

    processed = collection.process_features({
        "a": lambda data: data - 1.0,
        "b": lambda data: data * 2.0,
    })

    assert len(processed) == 2
    assert processed.features == ["a", "b"]
    assert len(processed[0]) == 2
    assert len(processed[1]) == 1
    assert_allclose(processed[0][0]["a"], [0.0])
    assert_allclose(processed[0][0]["b"], [4.0, 6.0])
    assert_allclose(processed[0][1]["a"], [3.0])
    assert_allclose(processed[0][1]["b"], [10.0, 12.0])
    assert_allclose(processed[1][0]["a"], [6.0])
    assert_allclose(processed[1][0]["b"], [16.0, 18.0])

def test_bulk_hdf5_readers_replace_slash(tmp_path):
    file_name = tmp_path / "nested_series_collection.h5"
    with h5py.File(file_name, "w") as h5_file:
        series_group = h5_file.create_group("series_000")
        for state_idx, value in enumerate((1.0, 2.0)):
            state_group = series_group.create_group(f"state_{state_idx:06d}")
            outputs_group = state_group.create_group("outputs")
            outputs_group.create_dataset("cips_index", data=np.array([value]))

    state_series_paths = [
        "series_000/state_000000",
        "series_000/state_000001",
    ]

    loaded_series = StateSeries.from_hdf5(
        file_name=str(file_name),
        features=["outputs/cips_index"],
        state_series=state_series_paths,
        replace_slash=True,
    )
    assert loaded_series.features == ["outputs_cips_index"]
    assert_allclose(loaded_series[0]["outputs_cips_index"], [1.0])
    assert_allclose(loaded_series[1]["outputs_cips_index"], [2.0])

    loaded_collection = SeriesCollection.from_hdf5(
        file_name=str(file_name),
        features=["outputs/cips_index"],
        series_collection=[state_series_paths],
        replace_slash=True,
    )
    assert loaded_collection.features == ["outputs_cips_index"]
    assert_allclose(loaded_collection[0][0]["outputs_cips_index"], [1.0])
    assert_allclose(loaded_collection[0][1]["outputs_cips_index"], [2.0])


def test_state_vector_features():
    series = StateSeries([
        State({"feature1": [10.0, 20.0, 30.0, 40.0, 50.0], "feature2": [120.0, 121.0, 126.0, 132.0, 140.0]}),
        State({"feature1": [9.0, 19.0, 29.0, 39.0, 49.0], "feature2": [115.0, 116.0, 117.0, 118.0, 119.0]}),
        State({"feature1": [12.0, 22.0, 32.0, 42.0, 52.0], "feature2": [130.0, 131.0, 132.0, 133.0, 134.0]})
    ])

    expected_array = np.array([
        [
            [10.0, 20.0, 30.0, 40.0, 50.0],
            [120.0, 121.0, 126.0, 132.0, 140.0]
        ],
        [
            [9.0, 19.0, 29.0, 39.0, 49.0],
            [115.0, 116.0, 117.0, 118.0, 119.0]
        ],
        [
            [12.0, 22.0, 32.0, 42.0, 52.0],
            [130.0, 131.0, 132.0, 133.0, 134.0]
        ]
    ])

    series_array = series.to_numpy()
    assert series_array.shape == expected_array.shape
    assert np.array_equal(series_array, expected_array)

def test_series_collection_random_sample():
    series1 = StateSeries([State({"x": 1.0})])
    series2 = StateSeries([State({"x": 2.0})])
    series3 = StateSeries([State({"x": 3.0})])
    series4 = StateSeries([State({"x": 4.0})])
    series5 = StateSeries([State({"x": 5.0})])

    full_collection = SeriesCollection([series1, series2, series3, series4, series5])
    sample_size = 3

    sampled = full_collection.random_sample(sample_size, seed=42)

    # Check sample size
    assert len(sampled) == sample_size

    # Check sampled elements are from original
    for s in sampled:
        assert s in full_collection.state_series_list

    # Check deterministic behavior with seed
    sampled_again = full_collection.random_sample(sample_size, seed=42)
    assert [s[0]["x"] for s in sampled] == [s[0]["x"] for s in sampled_again]

def test_series_collection_train_test_split():
    series1 = StateSeries([State({"x": 1.0})])
    series2 = StateSeries([State({"x": 2.0})])
    series3 = StateSeries([State({"x": 3.0})])
    series4 = StateSeries([State({"x": 4.0})])
    series5 = StateSeries([State({"x": 5.0})])

    collection = SeriesCollection([series1, series2, series3, series4, series5])

    train_split, test_split = collection.train_test_split(test_size=1, shuffle=True, seed=123)
    assert len(train_split) == len(collection) - 1
    assert len(test_split) == 1
    for s in train_split:
        assert s in collection.state_series_list
    for s in test_split:
        assert s in collection.state_series_list

    train_again, test_again = collection.train_test_split(test_size=1, shuffle=True, seed=123)
    assert len(train_again) == len(train_split)
    assert len(test_again) == len(test_split)
    for series_a, series_b in zip(test_split, test_again):
        for i in range(len(series_a)):
            for feat in collection.features:
                assert_almost_equal(series_a[i][feat], series_b[i][feat])

    # Test train_test_split fraction handling (no shuffle)
    train_frac, test_frac = collection.train_test_split(test_size=0.34, shuffle=False)
    assert len(train_frac) + len(test_frac) == len(collection)



def test_series_collection():
    def compare_collections(collection1, collection2):
        assert len(collection1) == len(collection2)
        for i in range(len(collection1)):
            assert len(collection1[i]) == len(collection2[i])
            for j in range(len(collection1[i])):
                assert list(collection1[i][j].features.keys()) == list(collection2[i][j].features.keys())
                for feature in collection1[i][j].features.keys():
                    assert_almost_equal(collection1[i][j][feature], collection2[i][j][feature])

    test_dir = os.path.join(os.path.dirname(__file__), "test_series_collection")
    if not os.path.exists(test_dir):
        os.mkdir(test_dir)

    # Create test data
    series1 = StateSeries([
        State({"feature1": 10.0, "feature2": [120.0, 121.0, 122.0]}),
        State({"feature1": 9.0, "feature2": [115.0, 116.0, 117.0]}),
    ])
    series2 = StateSeries([
        State({"feature1": 12.0, "feature2": [130.0, 131.0, 132.0]}),
        State({"feature1": 11.0, "feature2": [125.0, 126.0, 127.0]}),
    ])
    series3 = StateSeries([
        State({"feature1": 8.0, "feature2": [110.0, 111.0, 112.0]}),
    ])

    collection = SeriesCollection([series1, series2, series3])

    # Test csv
    csv_file = os.path.join(test_dir, "test_series_collection.csv")
    collection.to_csv(csv_file)
    loaded_collection_csv = SeriesCollection.from_csv(csv_file)
    compare_collections(collection, loaded_collection_csv)

    # Test hdf5
    file_name = os.path.join(test_dir, "test_series_collection.h5")
    collection.to_hdf5(file_name)

    # Create the series_collection structure for loading from the written file
    with h5py.File(file_name, "r") as h5_file:
        series_collection_groups = []
        for series_idx in range(len(collection)):
            series_group_name = f"series_{series_idx:03d}"
            if series_group_name in h5_file:
                state_groups = [f"{series_group_name}/{state_name}" for state_name in h5_file[series_group_name].keys()]
                state_groups.sort()  # Ensure consistent ordering
                series_collection_groups.append(state_groups)
            else:
                series_collection_groups.append([])

    loaded_collection = SeriesCollection.from_hdf5(
        file_name=file_name,
        features=collection.features,
        series_collection=series_collection_groups
    )
    compare_collections(collection, loaded_collection)

    # Test to_dataframe
    df = collection.to_dataframe(features=collection.features)
    expected_df = pd.DataFrame({
        "feature1": [10.0, 9.0, 12.0, 11.0, 8.0],
        "feature2_0": [120.0, 115.0, 130.0, 125.0, 110.0],
        "feature2_1": [121.0, 116.0, 131.0, 126.0, 111.0],
        "feature2_2": [122.0, 117.0, 132.0, 127.0, 112.0]
    })
    expected_df.index = pd.MultiIndex.from_tuples(
        [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)],
        names=["series_index", "state_index"]
    )
    pdt.assert_frame_equal(df, expected_df, check_dtype=False)

    # Test from_dataframe
    loaded_collection = SeriesCollection.from_dataframe(expected_df, features=collection.features)
    compare_collections(collection, loaded_collection)

    # Test append and extend
    new_series = StateSeries([State({"feature1": 15.0, "feature2": [135.0, 136.0, 137.0]})])
    collection_copy = SeriesCollection(collection.state_series_list.copy())
    collection_copy.append(new_series)
    assert len(collection_copy) == len(collection) + 1

    other_collection = SeriesCollection([new_series])
    collection_copy2 = SeriesCollection(collection.state_series_list.copy())
    collection_copy2.extend(other_collection)
    assert len(collection_copy2) == len(collection) + 1

    # Test addition operator
    combined = collection + other_collection
    assert len(combined) == len(collection) + len(other_collection)

    # Test features property
    assert collection.features == ["feature1", "feature2"]

    # Test shape and indexing
    assert len(collection) == 3
    assert len(collection[0]) == 2
    assert len(collection[1]) == 2
    assert len(collection[2]) == 1

    # Test slicing
    subset = collection[0:2]
    assert len(subset) == 2
    assert isinstance(subset, SeriesCollection)

    # Cleanup
    os.remove(csv_file)
    os.remove(file_name)
    os.rmdir(test_dir)

def test_state_combine_features():
    """Test the combine_features method of State."""

    # Create two states with different features
    state_a = State({"x": 1.0, "y": 2.0})
    state_b = State({"z": 10.0, "w": 20.0})

    # Combine features
    result = state_a.combine_features(state_b)

    # Verify result is the same object (in-place modification)
    assert result is state_a

    # Verify combined features
    assert set(state_a.features.keys()) == {"x", "y", "z", "w"}
    assert_almost_equal(state_a["x"], 1.0)
    assert_almost_equal(state_a["y"], 2.0)
    assert_almost_equal(state_a["z"], 10.0)
    assert_almost_equal(state_a["w"], 20.0)

    # Test error case: overlapping features
    state_c = State({"x": 100.0})
    state_d = State({"x": 200.0, "z": 300.0})
    with pytest.raises(AssertionError, match="must not share features"):
        state_c.combine_features(state_d)


def test_state_series_combine_features():
    """Test the combine_features method of StateSeries."""

    # Create two series with different features
    series_a = StateSeries([
        State({"x": 1.0, "y": 2.0}),
        State({"x": 3.0, "y": 4.0}),
    ])
    series_b = StateSeries([
        State({"z": 10.0, "w": 20.0}),
        State({"z": 30.0, "w": 40.0}),
    ])

    # Combine features
    result = series_a.combine_features(series_b)

    # Verify result is the same object (in-place modification)
    assert result is series_a

    # Verify combined features
    assert set(series_a.features) == {"x", "y", "z", "w"}

    # Verify first state
    assert_almost_equal(series_a[0]["x"], 1.0)
    assert_almost_equal(series_a[0]["y"], 2.0)
    assert_almost_equal(series_a[0]["z"], 10.0)
    assert_almost_equal(series_a[0]["w"], 20.0)

    # Verify second state
    assert_almost_equal(series_a[1]["x"], 3.0)
    assert_almost_equal(series_a[1]["y"], 4.0)
    assert_almost_equal(series_a[1]["z"], 30.0)
    assert_almost_equal(series_a[1]["w"], 40.0)

    # Test error case: different lengths
    series_c = StateSeries([State({"a": 1.0})])
    series_d = StateSeries([State({"b": 2.0}), State({"b": 3.0})])
    with pytest.raises(AssertionError, match="must have the same length"):
        series_c.combine_features(series_d)

    # Test error case: overlapping features
    series_e = StateSeries([State({"x": 100.0})])
    series_f = StateSeries([State({"x": 200.0, "z": 300.0})])
    with pytest.raises(AssertionError, match="must not share features"):
        series_e.combine_features(series_f)


def test_series_collection_combine_features():
    """Test the combine_features method of SeriesCollection."""

    # Create first collection with features 'x' and 'y'
    series1a = StateSeries([
        State({"x": 1.0, "y": 2.0}),
        State({"x": 3.0, "y": 4.0}),
    ])
    series2a = StateSeries([
        State({"x": 5.0, "y": 6.0}),
    ])
    collection_a = SeriesCollection([series1a, series2a])

    # Create second collection with features 'z' and 'w'
    series1b = StateSeries([
        State({"z": 10.0, "w": 20.0}),
        State({"z": 30.0, "w": 40.0}),
    ])
    series2b = StateSeries([
        State({"z": 50.0, "w": 60.0}),
    ])
    collection_b = SeriesCollection([series1b, series2b])

    # Combine features
    result = collection_a.combine_features(collection_b)

    # Verify result is the same object (in-place modification)
    assert result is collection_a

    # Verify combined features
    assert set(collection_a.features) == {"x", "y", "z", "w"}

    # Verify values in first series, first state
    assert_almost_equal(collection_a[0][0]["x"], 1.0)
    assert_almost_equal(collection_a[0][0]["y"], 2.0)
    assert_almost_equal(collection_a[0][0]["z"], 10.0)
    assert_almost_equal(collection_a[0][0]["w"], 20.0)

    # Verify values in first series, second state
    assert_almost_equal(collection_a[0][1]["x"], 3.0)
    assert_almost_equal(collection_a[0][1]["y"], 4.0)
    assert_almost_equal(collection_a[0][1]["z"], 30.0)
    assert_almost_equal(collection_a[0][1]["w"], 40.0)

    # Verify values in second series, first state
    assert_almost_equal(collection_a[1][0]["x"], 5.0)
    assert_almost_equal(collection_a[1][0]["y"], 6.0)
    assert_almost_equal(collection_a[1][0]["z"], 50.0)
    assert_almost_equal(collection_a[1][0]["w"], 60.0)

    # Test error cases

    # Test: different lengths
    collection_c = SeriesCollection([series1a])  # Only one series
    collection_d = SeriesCollection([series1b, series2b])  # Two series
    with pytest.raises(AssertionError, match="must have the same length"):
        collection_c.combine_features(collection_d)

    # Test: overlapping features
    series_overlap = StateSeries([
        State({"x": 100.0, "z": 200.0}),  # 'x' overlaps with collection_a
    ])
    collection_overlap = SeriesCollection([series_overlap])

    # Create fresh collection for this test
    collection_fresh = SeriesCollection([StateSeries([State({"x": 1.0})])])
    with pytest.raises(AssertionError, match="must not share features"):
        collection_fresh.combine_features(collection_overlap)

    # Test: series with different state lengths
    series_short = StateSeries([State({"z": 1.0})])  # Only 1 state
    series_long = StateSeries([
        State({"a": 10.0}),
        State({"a": 20.0})  # 2 states
    ])
    collection_short = SeriesCollection([series_short])
    collection_long = SeriesCollection([series_long])
    with pytest.raises(AssertionError, match="Series must have the same length"):
        collection_long.combine_features(collection_short)


def test_state_series_extend():
    """Test the extend method of StateSeries including error conditions."""

    # Test successful extend
    series_a = StateSeries([
        State({"x": 1.0, "y": 2.0}),
        State({"x": 3.0, "y": 4.0}),
    ])
    series_b = StateSeries([
        State({"x": 5.0, "y": 6.0}),
    ])

    original_length = len(series_a)
    series_a.extend(series_b)

    assert len(series_a) == original_length + len(series_b)
    assert_almost_equal(series_a[2]["x"], 5.0)
    assert_almost_equal(series_a[2]["y"], 6.0)

    # Test error case: mismatched features
    series_c = StateSeries([State({"x": 1.0, "y": 2.0})])
    series_d = StateSeries([State({"a": 10.0, "b": 20.0})])
    with pytest.raises(AssertionError, match="Features of the two StateSeries do not match"):
        series_c.extend(series_d)

    # Test error case: wrong type (string)
    series_e = StateSeries([State({"x": 1.0})])
    with pytest.raises(AssertionError, match="is not a StateSeries object"):
        series_e.extend("not a series")

    # Test error case: passing State instead of StateSeries
    series_f = StateSeries([State({"x": 1.0})])
    with pytest.raises(AssertionError, match="is not a StateSeries object"):
        series_f.extend(State({"x": 2.0}))


def test_series_collection_extend():
    """Test the extend method of SeriesCollection including error conditions."""

    # Test successful extend
    series1 = StateSeries([State({"x": 1.0, "y": 2.0})])
    series2 = StateSeries([State({"x": 3.0, "y": 4.0})])
    series3 = StateSeries([State({"x": 5.0, "y": 6.0})])

    collection_a = SeriesCollection([series1, series2])
    collection_b = SeriesCollection([series3])

    original_length = len(collection_a)
    collection_a.extend(collection_b)

    assert len(collection_a) == original_length + len(collection_b)
    assert_almost_equal(collection_a[2][0]["x"], 5.0)
    assert_almost_equal(collection_a[2][0]["y"], 6.0)

    # Test error case: mismatched features
    collection_c = SeriesCollection([StateSeries([State({"x": 1.0, "y": 2.0})])])
    collection_d = SeriesCollection([StateSeries([State({"a": 10.0, "b": 20.0})])])
    with pytest.raises(AssertionError, match="Features of the two SeriesCollections do not match"):
        collection_c.extend(collection_d)

    # Test error case: wrong type (string)
    collection_e = SeriesCollection([StateSeries([State({"x": 1.0})])])
    with pytest.raises(AssertionError, match="is not a SeriesCollection object"):
        collection_e.extend("not a collection")

    # Test error case: passing StateSeries instead of SeriesCollection
    collection_f = SeriesCollection([StateSeries([State({"x": 1.0})])])
    with pytest.raises(AssertionError, match="is not a SeriesCollection object"):
        collection_f.extend(StateSeries([State({"x": 2.0})]))
