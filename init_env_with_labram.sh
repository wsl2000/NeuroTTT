echo "Removing old virtual environment"
rm -rf .venv 
echo "Creating new virtual environment"
uv venv --python=3.10
source .venv/bin/activate

uv pip update
# uv pip install -r tent/requirements.txt
uv pip install -r CBraMod/requirements.txt
uv pip install -r BIOT/requirements.txt
uv pip install -r the-brains-bitter-lesson/requirements.txt
uv pip install -r LaBraM_TTT/requirements.txt
uv pip install -e CBraMod
uv pip install -e tent
uv pip install -e the-brains-bitter-lesson
uv pip install -e BIOT
uv pip install -e LaBraM_TTT

# fix numpy version bugs
uv pip install --upgrade numpy pandas scipy scikit-learn