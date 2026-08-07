from pathlib import Path
from typing import Union, Optional

import pandas as pd
from deepchem.data import Dataset as DeepchemDataset
from deepchem.data import CSVLoader, NumpyDataset
from deepchem.feat import Featurizer, create_char_to_idx, CircularFingerprint
from deepchem.trans import Transformer, BalancingTransformer, DAGTransformer
from deepchem.splits import SpecifiedSplitter

from deepchem_utils.utils import featurizer4model


class DatasetCreator:
    def __init__(self, filepath: Union[str, Path], feature_field: str, tasks: list,
                 featurizer: Featurizer, balancing: bool = True,
                 DAGtransform: bool = False, weights: Optional[list] = None):
        self.filepath = filepath
        self.featurizer = featurizer
        self.feature_field = feature_field
        self.tasks = tasks
        self.balancing = balancing
        self.DAGtransform = DAGtransform
        self.transformer = None
        self.weights = weights

    def prepare_dataset(self):
        if self.weights is None:
            loader = CSVLoader(tasks=self.tasks, feature_field=self.feature_field,
                               featurizer=self.featurizer)
            dataset = loader.create_dataset(self.filepath)
        else:
            df = pd.read_csv(self.filepath)
            features = self.featurizer.featurize(df[self.feature_field])
            dataset = NumpyDataset(X=features,
                                   y=df[self.tasks],
                                   w=df[self.weights],
                                   n_tasks=len(self.weights))
        if self.DAGtransform:
            dataset = self._dag_transform(dataset)
        self.dataset = dataset

    def _bal_transform(self, dataset: DeepchemDataset) -> DeepchemDataset:
        transformer = BalancingTransformer(dataset=dataset)
        dataset = transformer.transform(dataset)
        return dataset

    def _dag_transform(self, dataset: DeepchemDataset) -> DeepchemDataset:
        transformer = DAGTransformer()
        dataset = transformer.transform(dataset=dataset)
        self.transformer = transformer
        return dataset

    def split_dataset(
            self, valid_indices: list, test_indices: list
    ) -> tuple[DeepchemDataset, DeepchemDataset, DeepchemDataset]:
        splitter = SpecifiedSplitter(
            valid_indices=valid_indices, test_indices=test_indices
        )
        train_dataset, valid_dataset, test_dataset = splitter.train_valid_test_split(
            self.dataset
        )
        if self.balancing:
            train_dataset = self._bal_transform(train_dataset)
        return train_dataset, valid_dataset, test_dataset


def prepare_dataset(
        filepath: Union[str, Path], model_name: str, valid_indices: list,
        test_indices: list, tasks: list, balancing: bool = True,
        weights: Optional[list] = None
) -> tuple[DeepchemDataset, DeepchemDataset, DeepchemDataset, Transformer]:
    if model_name == "Smiles2Vec":
        char_to_idx = create_char_to_idx(filename=filepath, smiles_field="smiles")
        featurizer = featurizer4model(model_name, char_to_idx=char_to_idx)
    elif model_name == "GroverModel":
        fg = CircularFingerprint()
        featurizer = featurizer4model(model_name, features_generator=fg)
    else:
        featurizer = featurizer4model(model_name)
    dataset = DatasetCreator(
        filepath=filepath,
        feature_field="smiles",
        tasks=tasks,
        featurizer=featurizer,
        DAGtransform=True if model_name == "DAGModel" else False,
        balancing=balancing,
        weights=weights
    )
    dataset.prepare_dataset()
    train_dataset, valid_dataset, test_dataset = dataset.split_dataset(
                valid_indices=valid_indices, test_indices=test_indices
    )
    return train_dataset, valid_dataset, test_dataset, dataset.transformer
