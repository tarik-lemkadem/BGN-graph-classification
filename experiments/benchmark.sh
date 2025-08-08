#!/bin/sh

sampling_methods=(
  "bernoulli"
  "sigmoid"
  "gumbel_softmax"
  "concrete"
  "straight_through"
  "gaussian"
  "uniform_threshold"
  "relaxed_bernoulli"
  "spike_and_slab"
)

learning_rates=(
  0.01
  0.005
  0.001
  0.0005
  0.0001
  )

residuals=(
  0.1
  0.2
  0.3
  0.35
  0.4
  0.5
  0.6
  0.7
  0.8
  0.9
  1.0
)
alphas=(
  0.0
  0.1
  0.2
  0.3
  0.4
  0.5
  0.6
  0.7
  0.8
  0.9
  1.0
)

datasets=(
  "Cora"
  "CiteSeer"
  "PubMed"
)

splits=(
  "fixed"
  "public"
  "full"
  "complete"
)


steps=(
  1
  2
  3
  4
  5
  7
  10
  15
  20
  25
)

num_layers=(
  1
  2
  3
  4
  5
  6
  7
)

echo "Cora  benchmark"


for d in "${datasets[@]}"; do
  for l in "${num_layers[@]}"; do
    #for r in "${sampling_methods[@]}"; do
    echo "|====================================================================|"
    echo "|====         Running with dataset=$d num_layers=$l =====|"
    echo "|====================================================================|"
    python gcn.py \
      --dataset=$d \
      --split=public \
      --optimizer=Adam \
      --logger=record-RBMconvNet-${d}_num_layers_${l} \
      --epochs=1000 \
      --runs=1 \
      --model=RBMConvNet \
      --lr=0.01 \
      --k=5 \
      --residual=0.35 \
      --num_layers=$l \
      --forward_sampling=gumbel_softmax \
      --backward_sampling=sigmoid
    #done
    #echo "===================================================================="
  done
  echo "===================================================================="
done


#    python gcn.py --dataset=Cora --split=fixed --optimizer=Adam --logger=learning_curve   --epochs=1000  --runs=1   --model=RBMConvNet   --lr=0.01   --k=5  --residual=0.1   --forward_sampling=gumbel_softmax   --backward_sampling=sigmoid