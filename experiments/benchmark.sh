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


split2=(
  "fixed"
  "full"
  "custom-70-15-15"
  "custom-60-20-20"
  "custom-50-25-25"
  "custom-80-10-10"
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


losses=(
  #"supervised_contrastive"
  #"focal_classification"
  "cross_entropy"
  "graph_smoothing"
  "cd"
  "reconstruction"
  "normalized_reconstruction"
  "contrastive_divergence"
  "free_energy"
  "kl_divergence"
  "huber"
)


lambdas=(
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

echo "Cora  benchmark"





for lm in "${lambdas[@]}"; do
  for l in "${losses[@]}"; do
    for r in "${residuals[@]}"; do
      echo "|==========================================================================================================|"
      echo "|==== ==        Running with  loss=$l     lambda=$lm       res=$r   == =====|"
      echo "|==========================================================================================================|"

    python gcn.py \
      --dataset=Cora \
      --split=public\
      --optimizer=Adam \
      --logger=splits-Cora-RBMNet-${l}_${lm}_${r} \
      --epochs=200 \
      --runs=1 \
      --model=RBMNet \
      --lr=0.01 \
      --loss_type=${l} \
      --lambda_rbm=${lm}\
      --k=5 \
      --residual=${r} \
      --num_layers=2 \
      --forward_sampling=gumbel_softmax \
      --backward_sampling=sigmoid
    done
    #echo "===================================================================="
  done
  echo "===================================================================="
done


