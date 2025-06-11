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
  0.4
  0.5
  0.6
  0.7
  0.8
  0.9
  1.0
)
alphas=(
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

Datasets=(
  "CiteSeer"
  "PubMed"
  "Cora"
)

Splits=(
  "public"
  "full"
  "complete"
)



echo "Cora  benchmark"


for sp in "${Splits[@]}"; do
  for a in "${alphas[@]}"; do
    echo "Running with split=$sp and alpha=$a"
    python gcn.py \
      --dataset=Cora \
      --split=$sp \
      --optimizer=Adam \
      --logger=benchmark_alpha_sp_{$sp}_a{$a} \
      --epochs=1000 \
      --runs=1 \
      --model=RBMConvNet \
      --lr=0.01 \
      --k=5 \
      --residual=0.35 \
      --alpha=$a \
      --forward_sampling=gumbel_softmax \
      --backward_sampling=sigmoid
    echo "===================================================================="
  done
  echo "===================================================================="
done


