#!/bin/bash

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

for forward in "${sampling_methods[@]}"; do
  for backward in "${sampling_methods[@]}"; do
    echo "Running with forward_sampling=$forward and backward_sampling=$backward"
    python gcn.py \
      --dataset=Cora \
      --split=public \
      --optimizer=Adam \
      --logger=samplers-${forward}-${backward} \
      --epochs=1000 \
      --runs=1 \
      --model=RBMConvNet \
      --k=5 \
      --residual=0.35 \
      --forward_sampling=$forward \
      --backward_sampling=$backward
  done
done
