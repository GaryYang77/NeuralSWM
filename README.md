# NeuralWave-JAX

This branch is the JAX rewrite of NeuralWave, a hybrid physics-AI framework for ocean wave modeling. The goal of this branch is to migrate the original NeuralWave workflow to JAX while preserving the physical modeling logic, numerical behavior, and end-to-end training and inference capability of the original system.

The branch includes JAX implementations of the major NeuralWave components used in day-to-day workflows, including data loading, model execution, training, source-data inference, and end-to-end streaming inference. The rewrite was validated step by step during the migration process, with tests added at each stage to check both correctness and consistency against the intended behavior.

## Quick Start

Install the JAX branch dependencies:

```bash
git clone https://github.com/GaryYang77/NeuralWave.git
cd NeuralWave
python -m venv .venv
pip install -r requirements_jax.txt
```

Run the provided JAX examples with the demo data in examples/data:

```bash
bash examples/demo_train_jax_from_source.sh
bash examples/demo_infer_from_source_jax.sh
bash examples/demo_infer_e2e_jax.sh
```

Example outputs will be written to examples/outputs.

## Test Reproduction

You can run the full migration validation suite with:

```bash
pytest tests/ -q
```

This test suite is the accumulated validation set built throughout the full JAX rewrite process. It covers the major migration stages from the initial infrastructure work to the final integration tasks, and serves as the main reproducibility evidence for the rigor and correctness of the rewrite. On a single GPU, the full suite takes about 30 minutes in total.

## Contact

- **Author**: Gary Yang
- **Email**: yanggy25@mail2.sysu.edu.cn
- **GitHub**: [@GaryYang77](https://github.com/GaryYang77)
