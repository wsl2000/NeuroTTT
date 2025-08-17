rm -rf .venv 
uv venv --python=3.10
source .venv/bin/activate

# uv pip install -r tent/requirements.txt
uv pip install -r CBraMod/requirements.txt
uv pip install -e CBraMod
uv pip install -e tent