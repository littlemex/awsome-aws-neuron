# Contributing Guidelines

Thank you for your interest in contributing to this project. Whether it's a bug report, new feature, correction, or additional
documentation, we greatly value feedback and contributions from the community.

Please read through this document before submitting any issues or pull requests to ensure we have all the necessary
information to effectively respond to your bug report or contribution.

## Reporting Bugs/Feature Requests

We welcome you to use the GitHub issue tracker to report bugs or suggest features.

When filing an issue, please check existing open, or recently closed, issues to make sure somebody else hasn't already
reported the issue. Please try to include as much information as you can. Details like these are incredibly useful:

* A reproducible test case or series of steps
* The version of the code being used
* Any modifications you've made relevant to the bug
* Anything unusual about your environment or deployment

## Contributing via Pull Requests

> **Prerequisite**: This repository uses [Git LFS](https://git-lfs.github.com/) for large binary files (images, archives). Before cloning, install Git LFS:
>
> ```bash
> git lfs install
> ```

Contributions via pull requests are much appreciated. Before sending a pull request, please ensure that:

1. You are working against the latest source on the *main* branch.
2. You check existing open, and recently merged, pull requests to make sure someone else hasn't addressed the problem already — in this repository and, for anything generic enough to belong there, in [awslabs/awsome-distributed-ai](https://github.com/awslabs/awsome-distributed-ai) as well (see [AGENTS.md](./AGENTS.md)).
3. You open an issue to discuss any significant work — it would be a shame for your time to be wasted.

To send a pull request, please:

1. Fork the repository.
2. Modify the source; please focus on the specific change you are contributing. If you also reformat all the code, it will be hard for us to focus on your change.
3. Ensure local tests and linters pass.
4. Commit to your fork using clear commit messages.
5. Send a pull request, answering any default questions in the pull request interface.
6. Pay attention to any automated CI failures reported in the pull request, and stay involved in the conversation.

GitHub provides additional documentation on [forking a repository](https://help.github.com/articles/fork-a-repo/) and
[creating a pull request](https://help.github.com/articles/creating-a-pull-request/).

## Contributions format

Assets in this repository are organized differently depending on their nature, but regardless of that, each test example or architecture must have the following:

* Must be self-contained with documentation and scripts. Dependencies are accepted for the network architecture (VPC templates) and if they are within the repository. If your scripts depend on external software (libraries, frameworks, containers...) then fix the versions via a tag, commit ID, or image digest to ensure reproducibility, and do not use a `latest` tag.
* A README file in markdown format with the prerequisites, instructions on deploying the architecture or running the test case, a verified-environment table (see [AGENTS.md](./AGENTS.md)), and notes for known edge cases or common issues.
* If a user must run more than one script by hand, number them in usage order starting at 0. Example: `0.deploy-cluster.sh`, `1.add-neuron-nodegroup.sh`. An example with a single entry point (`run.sh`, `terraform apply`) needs no numbering. Files the user does not run directly (scripts executed inside containers, launchers) are listed with their purpose in the README.
* Every example has a `run.sh` that runs it end to end after only environment variables are set, and writes a short result file that proves the run. A pull request pastes one command block that reproduces its runs and the result files they wrote; see "Reproducible test results" in [AGENTS.md](./AGENTS.md).
* All contributions must be done through PRs, with the exception of hotfixes.
* Contributions should follow a KISS principle, **K**eep **I**t **S**imple and **S**tupid. Users should expect to copy-paste commands, reproduce tests as is, and have some guidance on what to modify if they need to.
* This repository does not host model definitions or operator implementations — see [docs/model-support-policy.md](./docs/model-support-policy.md).

For guidance specific to assets:

* *Architectures*: self-contained; stick to AWS CloudFormation, the AWS CDK, or Terraform.
* *Reference implementations (examples)*: self-contained training or inference test cases on real Trainium/Inferentia hardware; please ensure these are tested and run at the target scale (if you say 16 `trn2.48xlarge`, test on that scale).
* *Validation scripts*: self-contained, keep them simple enough — no need to boil the ocean.

## Finding contributions to work on

Looking at the existing issues is a great way to find something to contribute on. As this project, by default, uses the default GitHub issue labels (enhancement/bug/duplicate/help wanted/invalid/question/wontfix), looking at any 'help wanted' issues is a great place to start.

## Code of Conduct

This project has adopted the [Contributor Covenant](https://www.contributor-covenant.org/version/2/1/code_of_conduct/), version 2.1, as its code of conduct.

## Security issue notifications

If you discover a potential security vulnerability in this project, please report it through GitHub's private vulnerability reporting: <https://github.com/littlemex/awsome-aws-neuron/security/advisories/new>. Please do **not** create a public GitHub issue.

## Licensing

See the [LICENSE](LICENSE) file for this project's licensing (MIT-0). We will ask you to confirm the licensing of your contribution.
