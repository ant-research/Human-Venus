# Contributing to Human-Venus

Thank you for your interest in contributing to **Human-Venus** and the **Individua** benchmark! We welcome bug reports, documentation improvements, evaluation adapters, and pull requests.

## Ways to Contribute

- **Report issues**: Open a GitHub Issue on [ant-research/Human-Venus](https://github.com/ant-research/Human-Venus/issues) with reproduction steps, environment versions (`python`, `torch`, `transformers`, GPU model), and full error logs.
- **Submit pull requests**: Fix bugs, improve inference/evaluation scripts, add model adapters for Individua, or refine documentation.
- **Share benchmark results**: Open an issue or PR with reproducible evaluation scripts and logs for new models on Individua.

## Pull Request Workflow

1. Fork the repository and create a feature branch from `main`.
2. Keep changes focused and minimal; avoid committing datasets, raw media, model weights, or large binary files.
3. Verify syntax and tests before opening a PR:
   ```bash
   python -m py_compile infer.py individua_adapter.py Individua/*.py evaluation/*.py evaluation/_common/*.py
   ```
4. Ensure you do not modify `Individua/data/` benchmark questions, answers, or media recipes unless explicitly addressing a verified data erratum discussed in an issue first.
5. Open a pull request describing the motivation, changes made, and verification performed.

## Licensing of Contributions

By submitting a pull request or other contribution to this repository, you agree that your contribution will be licensed under the [Apache License 2.0](LICENSE) governing this project, and that you have the right to grant such a license.

## Community Standards

All participants are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
