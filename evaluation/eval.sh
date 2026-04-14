set -x

which python
which pip
echo "Using Python: $PYTHON"
$PYTHON --version


python3 eval.py --model our_models/GRASP-4B --save_name GRASP-4B --gpu 2