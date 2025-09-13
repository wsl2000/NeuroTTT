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


## Dataset Configuration
* `get_data_loader()` can accept two optional params (`split_by` and `config`)
* For `split_by="subject"`, the config contains the ranges of subj ids, e.g.,
```python
config = {
    "train": range(1, 12), 
    "val": range(12, 14), 
    "test": range(14, 16)
}
```