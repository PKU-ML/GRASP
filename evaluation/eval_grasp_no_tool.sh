set -x

which python
which pip
echo "Using Python: $PYTHON"
$PYTHON --version

python3 main.py \
  --model models/Qwen3-4B-Thinking-2507
