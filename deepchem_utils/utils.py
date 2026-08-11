import math

from deepchem_utils.featurizers import FeaturizerFactory


def featurizer4model(model_name: str, **kwargs):
    featurizer_factory = FeaturizerFactory()
    if model_name in ["GraphConvModel", "DAGModel"]:
        featurizer = featurizer_factory.create("ConvMolFeaturizer")
    elif model_name in ["MPNNModel", "GATModel", "GCNModel", "AttentiveFPModel"]:
        featurizer = featurizer_factory.create("MolGraphConvFeaturizer", use_edges=True)
    elif model_name == "DMPNNModel":
        featurizer = featurizer_factory.create("DMPNNFeaturizer")
    elif model_name == "ChemBERTa":
        featurizer = featurizer_factory.create("DummyFeaturizer")
    elif model_name == "Smiles2Vec":
        featurizer = featurizer_factory.create("SmilesToSeq", **kwargs)
    elif model_name == "GroverModel":
        featurizer = featurizer_factory.create("GroverFeaturizer", **kwargs)
    else:
        raise NotImplementedError(f"{model_name} not available")
    return featurizer


class IntervalEpochConv:
    def __init__(self, dataset_size: int, batch_size: int):
        self.dataset_size = dataset_size
        self.batch_size = batch_size

    def calculate_interval(self, frequency: int = 2):
        steps_per_epoch = math.ceil(self.dataset_size / self.batch_size)
        interval = steps_per_epoch / frequency
        return round(interval)

    def calculate_early_stopping_epoch(self, step: int):
        steps_per_epoch = math.ceil(self.dataset_size / self.batch_size)
        return round(step / steps_per_epoch, 2)
