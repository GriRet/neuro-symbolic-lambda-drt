# AGENTS.md

## Project Scope
This agent may only work inside the current repository workspace.

## Hard Safety Rules
- Do not read, write, move, delete, or modify any files outside this repository.
- Do not access `/mnt` in any form.
- Do not access `/mnt/c`, `/mnt/d`, or any other mounted host filesystem paths.
- Do not inspect, search, or traverse parent directories outside the repository.
- Do not modify system directories such as `/etc`, `/usr`, `/var`, `/bin`, `/lib`, or `/home` outside this project.
- Do not run destructive commands such as `rm -rf` outside the repository.
- Do not install global packages or modify global environment configuration.


## Runtime Policy
- LLM cache building, training, and inference may run on the designated CUDA workstation, currently the RTX 5080 host, or inside this repository-local environment when explicitly requested.
- Modal is no longer the default execution target; use Modal only when explicitly requested for a specific run.
- Keep checkpoints, dataset caches, Hugging Face cache, and Torch cache under this repository's `artifacts/lambda_drt_runtime/` tree unless the user explicitly provides a repository-local alternative.
- Do not bake large datasets, checkpoints, or generated caches into Docker images; treat them as repository artifacts to copy or mount.
- When cache build cost is high, build once and migrate the generated cache artifacts instead of rebuilding them on the target machine.
