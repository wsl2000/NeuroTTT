# TTA for EEG

## Enviroment

1. Install `uv`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Init the enviroment.

```bash
bash init_env.sh
```

3. Activate the enviroment.
```bash
source .venv/bin/activate
```

4. Deactivate the enviroment.
```bash
deactivate
```

## Submit jobs to the cluster
Use `./r ${YOUR_COMMAND}` to submit your shell scripts. E.g., if you want to run `bash myscripts.sh arg1 arg2` on the cluster, simply run

```bash
./r bash myscripts.sh arg1 arg2
```


## Optional params for datasets
* `get_data_loader()` can accept two optional params (e.g., `split_by(subject/session)`, `task(word_pred/subj_pred)` and `config`)
* The `config` includes ranges of training, validation and test sets.
```python
config = {
    "train": range(0, 8),
    "val": range(8, 9),
    "test": range(9, 10)
}
```