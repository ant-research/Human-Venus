# Security Policy

## Supported Versions

Security fixes are applied to the latest commit on the default branch of [ant-research/Human-Venus](https://github.com/ant-research/Human-Venus) and the latest released model checkpoints on [Hugging Face](https://huggingface.co/AntResearch/Human-Venus).

## Reporting a Vulnerability

If you discover a security vulnerability, data/privacy issue, or unsafe behavior in the code, custom modeling files, or benchmark scripts, please **do not** disclose it in a public GitHub issue.

Instead, report it privately through one of the following channels:

1. **GitHub Security Advisories**: Open a private vulnerability report at [https://github.com/ant-research/Human-Venus/security/advisories/new](https://github.com/ant-research/Human-Venus/security/advisories/new).
2. **Maintainer Contact**: Reach out to the corresponding maintainers listed in the paper with a clear description, affected files/versions, and minimal reproduction steps.

We aim to acknowledge receipt within 5 business days and work with you to validate and resolve confirmed issues before public disclosure.

## Responsible Use Note

Human-Venus loads custom model code via `trust_remote_code=True` when using Hugging Face `transformers`. Always verify that you are loading checkpoints directly from the official `AntResearch/Human-Venus` or `AntResearch/Human-Venus-FP8` repositories (or a verified local mirror).
