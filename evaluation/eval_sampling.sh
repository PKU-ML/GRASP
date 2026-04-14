set -x

# 显式指定Python路径
PYTHON="/usr/local/python3.12.11/bin/python3.12"
export PATH="/usr/local/python3.12.11/bin:$PATH"


which python
which pip
echo "Using Python: $PYTHON"
$PYTHON --version



python3 main_sampling.py \
 --model models/Qwen3-4B-Thinking-2507 \
 --min_nodes 15000 \
 --max_nodes 16500 \
 --num_tests 50 
 

python3 main_sampling.py \
 --model models/Qwen3-4B-Thinking-2507 \
 --min_nodes 10000 \
 --max_nodes 11000 \
 --num_tests 50 
 

python3 main_sampling.py \
 --model models/Qwen3-4B-Thinking-2507 \
 --min_nodes 8000 \
 --max_nodes 8800 \
 --num_tests 50
 
 
python3 main_sampling.py \
 --model models/Qwen3-4B-Thinking-2507 \
 --min_nodes 5000 \
 --max_nodes 5500 \
 --num_tests 50
 
 
python3 main_sampling.py \
 --model models/Qwen3-4B-Thinking-2507 \
 --min_nodes 3000 \
 --max_nodes 3300 \
 --num_tests 50
 
 
python3 main_sampling.py \
 --model models/Qwen3-4B-Thinking-2507 \
 --min_nodes 1000 \
 --max_nodes 1100 \
 --num_tests 50
 

python3 main_sampling.py \
 --model models/Qwen3-4B-Thinking-2507 \
 --min_nodes 100 \
 --max_nodes 110 \
 --num_tests 50

