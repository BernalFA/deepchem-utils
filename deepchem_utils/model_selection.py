import json
import time
import warnings
from pathlib import Path
from typing import Union

import pandas as pd
from deepchem.data import Dataset
from deepchem.trans import Transformer
from deepchem.metrics import Metric
from hyperopt import fmin, tpe, Trials, STATUS_OK, space_eval
from hyperopt.early_stop import no_progress_loss
from scipy import stats
from tqdm import tqdm

from deepchem_utils.callback import CustomValidationCallback
from deepchem_utils.models import ModelFactory
from deepchem_utils.utils import IntervalEpochConv


model_factory = ModelFactory()


class Objective:
    def __init__(
            self, model_name, train_dataset, valid_dataset, metrics, transformers=[],
            epochs=10, use_sample_weights=False
    ):
        self.model_name = model_name
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        self.metrics = metrics
        self.transformers = transformers
        self.epochs = epochs
        self.use_sample_weights = use_sample_weights

    def __call__(self, params):
        model = model_factory.create(self.model_name, **params)
        model.fit(self.train_dataset, nb_epoch=self.epochs)
        score = model.evaluate(dataset=self.valid_dataset,
                               metrics=[self.metrics],
                               transformers=self.transformers,
                               use_sample_weights=self.use_sample_weights)
        if self.metrics.name in ["r2_score", "f1_score", "prc_auc_score", "recall_score",
                                 "precision_score", "roc_auc_score", "accuracy_score",
                                 "balanced_accuracy_score"]:
            loss = 1.0 - score[self.metrics.name]
        elif self.metrics.name in ["mean_squared_error", "mean_absolute_error"]:
            loss = score[self.metrics.name]
        else:
            raise ValueError(f"{self.metrics.name} not recognized.")
        return {
            "loss": loss,
            "status": STATUS_OK
        }


def run_hyperopt_search(model_name: str, train_dataset: Dataset,
                        valid_dataset: Dataset, params_dict: dict,
                        metrics: Metric,
                        use_sample_weights: bool,
                        output_filepath: Union[str, Path],
                        transformers: list,
                        n_trials: int = 100,
                        nb_epoch: int = 100,
                        iteration_stop: int = 15) -> None:
    start = time.time()
    # Instantiate trials and objective
    trials = Trials()
    objective = Objective(
        model_name=model_name,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
        metrics=metrics,
        transformers=transformers,
        epochs=nb_epoch,
        use_sample_weights=use_sample_weights
    )
    # Run search
    best_params = fmin(
        fn=objective,
        space=params_dict,
        algo=tpe.suggest,
        max_evals=n_trials,
        trials=trials,
        early_stop_fn=no_progress_loss(iteration_stop),
    )

    end = time.time()
    print("####" + "#" * len(model_name))
    print(f"# {model_name} #")
    print("####" + "#" * len(model_name))
    print("Total time required:", time.strftime("%H:%M:%S", time.gmtime(end - start)))

    best_params_dict = space_eval(params_dict, best_params)
    # Store results
    Path.mkdir(output_filepath, exist_ok=True)
    with open(output_filepath / "best_params.json", "w") as f:
        json.dump(best_params_dict, f, indent=4)

    history = [space_eval(params_dict, {k: v[0] if isinstance(v, list) else v
                                        for k, v in t["misc"]["vals"].items()})
               for t in trials.trials]
    history = pd.DataFrame(history)
    history["loss"] = [t["result"]["loss"] for t in trials.trials]
    history["status"] = [t["result"]["status"] for t in trials.trials]

    history.to_csv(output_filepath / "history.csv", index=False)


def get_best_steps_number(df: pd.DataFrame, alpha: int = 0.05, patience: int = 3,
                          max_step_fraction: float = 0.85, maximize: bool = True) -> int:
    # Define column for metrics and group dataframe
    col = [col for col in df.columns if col != "step"][0]
    grouped = df.groupby("step")[col]
    # Define keys (steps), best values as initial values
    keys = list(grouped.groups.keys())
    best_step = keys[0]
    best_val = grouped.get_group(best_step).mean()

    # Iterate over groups to find values whose difference is statistically significant
    selected_steps = []
    for step, group in grouped:
        best_vals = grouped.get_group(best_step)
        current_mean = group.mean()
        improvement = False
        # check data has variance (avoid adding useless data)
        if group.var() != 0 or best_vals.var() != 0:
            _, p = stats.ttest_ind(group, best_vals, equal_var=False)
            if maximize:
                improvement = (current_mean > best_val) and (p < alpha)
            else:
                improvement = (current_mean < best_val) and (p < alpha)

        # update best values and store selected step
        if improvement:
            best_val = current_mean
            best_step = step
            selected_steps.append(step)

    # Check any step was selected
    if selected_steps:
        # Iterate over selected steps and check differences and patience
        filtered = []
        for i in range(len(selected_steps) - 1):
            idx1 = selected_steps[i]
            idx2 = selected_steps[i + 1]
            _, p = stats.ttest_ind(grouped.get_group(idx1), grouped.get_group(idx2),
                                   equal_var=False)
            if (p < alpha) and (idx2 - idx1 > patience):
                filtered.append(idx2)
        # Define best value as maximum if reached before 85% of the validation process
        if filtered:
            overall_best_step = max(filtered)
            top = keys[-1] - keys[-1] * (1 - max_step_fraction)
            # print(selected, top)
            if overall_best_step > top:
                overall_best_step = max([i for i in filtered if i != overall_best_step])
            return overall_best_step
        else:
            msg1 = f"No statistically significant improvement found within {patience=}."
            msg2 = " Best absolute value returned."
            warnings.warn(msg1 + msg2)
            return best_step
    else:
        msg1 = "No statistically significant improvement found at any step."
        msg2 = " Best absolute value returned."
        warnings.warn(msg1 + msg2)
        # Try selection again exclusively based on higher scores
        top = keys[-1] - keys[-1] * (1 - max_step_fraction)
        for step, group in grouped:
            if step != keys[0] and step <= top:
                best_vals = grouped.get_group(best_step)
                current_mean = group.mean()
                # check data has variance (avoid adding useless data)
                if group.var() != 0 or best_vals.var() != 0:
                    if maximize:
                        if current_mean > best_val:
                            best_val = current_mean
                            best_step = step
                    else:
                        if current_mean < best_val:
                            best_val = current_mean
                            best_step = step

        return best_step


class SelectEpochs:
    def __init__(self, model_name: str, params: dict, metrics: list, patience: int,
                 frequency: int, nb_epoch: int, output_file: Union[str, Path],
                 maximize: bool = True):
        self.model_name = model_name
        self.params = params
        self.metrics = metrics
        self.patience = patience
        self.frequency = frequency
        self.nb_epoch = nb_epoch
        self.output_file = output_file
        self.maximize = maximize

    def repeated_evaluation(
        self, train_dataset: Dataset, valid_dataset: Dataset,
        transformers: list = [], n_times: int = 5
    ) -> int:
        self._set_converter(train_dataset)
        callback = self._set_callback(
            valid_dataset=valid_dataset,
            interval=self._converter.calculate_interval(self.frequency),
            transformer=transformers
        )
        for _ in tqdm(range(n_times)):
            model = model_factory.create(self.model_name, **self.params)
            model.fit(train_dataset, nb_epoch=self.nb_epoch, callbacks=callback)
        if Path.exists(self.output_file):
            epochs = self._select_early_stop()
        return epochs

    def evaluation(
            self, train_dataset: Dataset, valid_dataset: Dataset,
            transformer: Union[Transformer, list] = []
    ) -> int:
        self._set_converter(train_dataset)
        callback = self._set_callback(
            valid_dataset=valid_dataset,
            interval=self._converter.calculate_interval(self.frequency),
            transformer=transformer
        )
        model = model_factory.create(self.model_name, **self.params)
        model.fit(train_dataset, nb_epoch=self.nb_epoch, callbacks=callback)
        if Path.exists(self.output_file):
            epochs = self._select_early_stop()
        return epochs

    def _set_callback(
            self, valid_dataset: Dataset, interval: int,
            transformer: Union[Transformer, list]
    ) -> CustomValidationCallback:
        callback = CustomValidationCallback(
            valid_dataset, interval=interval, metrics=self.metrics,
            output_file=self.output_file,
            transformers=transformer,
            save_on_minimum=self.maximize
        )
        return callback

    def _set_converter(self, train_dataset: Dataset):
        self._converter = IntervalEpochConv(
            train_dataset.X.shape[0], self.params["batch_size"]
        )
        return None

    def _select_early_stop(self) -> int:
        res = pd.read_csv(self.output_file)
        best = get_best_steps_number(res, patience=self.patience, maximize=self.maximize)
        epochs = self._converter.calculate_early_stopping_epoch(best)
        return epochs

    def select_early_stop_from_data(self, train_dataset: Dataset) -> int:
        self._set_converter(train_dataset)
        epochs = self._select_early_stop()
        return epochs
