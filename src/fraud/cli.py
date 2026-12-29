"""Command line: fraud run | tune | train | blend"""

import argparse
import logging
import sys
import warnings

import yaml

from fraud.blend import blend_and_submit
from fraud.config import load_config
from fraud.data import load_competition, load_original
from fraud.features import prepare
from fraud.train import train_model
from fraud.tune import tune_models


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/te.yaml", help="experiment file (default: %(default)s)")
    common.add_argument("--data-dir", help="folder with train.csv and test.csv")
    common.add_argument("--output-dir", help="where to write results")
    common.add_argument("--sample-frac", type=float, help="use a fraction of train, for a quick test")
    common.add_argument("--cpu", action="store_true", help="do not use the GPU")
    common.add_argument("--params", help="YAML file with parameters to use, such as one written by 'fraud tune'")

    parser = argparse.ArgumentParser(prog="fraud", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", parents=[common], help="everything the notebook did: tune, train, blend, submission")
    run.add_argument("--no-tune", action="store_true", help="skip tuning and use the parameters in the config")
    sub.add_parser("tune", parents=[common], help="search for better parameters and save them")
    sub.add_parser("train", parents=[common], help="train with cross-validation and save predictions")
    blend = sub.add_parser("blend", parents=[common], help="blend saved predictions and write submission.csv")
    blend.add_argument("--members", nargs="+", metavar="EXPERIMENT_MODEL",
                       help="saved predictions to blend, such as te_xgboost base_catboost")
    return parser


def config_from_args(args):
    cfg = load_config(args.config)
    if args.data_dir:
        cfg.data.dir = args.data_dir
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.sample_frac is not None:
        cfg.sample_frac = args.sample_frac
    if args.cpu:
        cfg.use_gpu = False
    if args.params:
        with open(args.params, encoding="utf-8") as f:
            for kind, values in yaml.safe_load(f).items():
                cfg.params[kind] = {**cfg.params.get(kind, {}), **values}
    return cfg.validate()


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    warnings.filterwarnings("ignore")

    cfg = config_from_args(args)
    if args.command == "tune" and not cfg.tuning.models:
        raise SystemExit("nothing to tune: list the models under tuning.models in the config")
    out_dir = cfg.resolve_output_dir()
    train, test, submission_ids = load_competition(cfg)

    tuned = False
    if args.command != "blend":
        data = prepare(cfg, train, test, load_original(cfg, train))
        if cfg.tuning.models and (args.command == "tune" or args.command == "run" and not args.no_tune):
            tune_models(cfg, data, out_dir)
            tuned = True
        if args.command in ("run", "train"):
            for kind in cfg.models:
                train_model(cfg, data, kind, out_dir, tuned=tuned)
    if args.command in ("run", "blend"):
        blend_and_submit(cfg, train, test, submission_ids, out_dir, members=getattr(args, "members", None))
