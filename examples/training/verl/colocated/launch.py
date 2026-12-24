"""Runs verl.trainer.main_ppo with a Python 3.14 argparse workaround for Hydra 1.3."""
import argparse
import runpy

# hydra-core 1.3.x passes a non-str help object; Python 3.14 argparse rejects it at add_argument time.
argparse.ArgumentParser._check_help = lambda self, action: None
runpy.run_module("verl.trainer.main_ppo", run_name="__main__", alter_sys=True)
