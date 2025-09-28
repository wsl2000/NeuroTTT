rm -rf .venv 
uv venv --python=3.10
source .venv/bin/activate

uv pip update
# uv pip install -r tent/requirements.txt
uv pip install -r CBraMod/requirements.txt
uv pip install -e CBraMod
uv pip install -e tent

# fix numpy version bugs
uv pip install --upgrade numpy pandas scipy scikit-learn