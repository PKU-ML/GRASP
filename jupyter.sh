#!/bin/bash
# http_proxy=http://172.18.130.72:8420
# https_proxy=http://172.18.130.72:8420

export PATH=$HOME/.local/bin:$PATH
echo "Current PATH: $PATH"

IPS=`ifconfig -a|grep inet|grep -v 127.0.0.1|grep -v inet6|awk '{print $2}'|tr -d "addr:"`
array_=(${IPS})
IP=${array_[0]}

cd /mnt/dolphinfs/ssd_pool/docker
echo "Setting up jupyter ..."

which pip
which pip3
pip3 -V
python3 -m pip -V
python3 -V
which python3
python3 -m pip install jupyter -i http://pip.sankuai.com/simple --trusted-host pip.sankuai.com
pip3 list | grep

python3 -m jupyter lab --port 8420 --ip $IP

wait