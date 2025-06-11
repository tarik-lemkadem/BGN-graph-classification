#!/bin/sh

echo "Cora residual benchmark"

echo "====== 0.0 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=0.0


echo "====== 0.1 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=0.1

echo "====== 0.15 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=0.15

echo "====== 0.2 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=0.2

echo "====== 0.25 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=0.25

echo "====== 0.3 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=0.3

echo "====== 0.35 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=0.35

echo "====== 0.4 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=0.4


echo "====== 0.6 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=0.6


echo "====== 0.8 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=0.8


echo "====== 1.0 ================================================================================================"
python gcn.py --dataset=Cora --split=public --optimizer=Adam --logger=RBMsampler-concrete --epochs=1000  --runs=1 --model=RBMConvNet --k=5 --residual=1.0
