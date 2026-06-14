import argparse
import os

import yaml

from models import LQLSTM, VQSVD


def load_config(path):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def run_vqsvd(config):
    model = VQSVD(config["VQSVD"])
    model.setup()
    return model.training_step(save_parameters=True)


def run_lqlstm(config):
    os.makedirs(config["LQLSTM"]["parameter_dir"], exist_ok=True)
    model = LQLSTM(config["LQLSTM"])
    model.training_step(
        num_epochs=config["train"]["epochs"],
        save_parameters=True,
        patience=config["train"]["patience"],
    )
    test_set = model.test_set
    if len(test_set.X0) == 0:
        return None
    return model.predictor(test_set.X0[0], steps=len(test_set.X0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--stage", choices=["vqsvd", "lqlstm", "all"])
    args = parser.parse_args()

    config = load_config(args.config)
    stage = args.stage or config["train"]["stage"]

    if stage in {"vqsvd", "all"}:
        run_vqsvd(config)
    if stage in {"lqlstm", "all"}:
        run_lqlstm(config)


if __name__ == "__main__":
    main()
