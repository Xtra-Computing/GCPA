gpu=0
datasets=("citeseer" "cora" "pubmed" "arxiv" "products" "flickr" "reddit")
ratios_citeseer_cora_pubmed=("r025" "r05" "r1")
ratios_arxiv=("r0.001" "r0.005" "r0.01")
ratios_products=("r0.003" "r0.006" "r0.012")
ratios_flickr=("r0.001" "r0.005" "r0.01")
ratios_reddit=("r0.0005" "r0.001" "r0.002")

for ratio in "${ratios_citeseer_cora_pubmed[@]}"; do
  python train.py --gpu_id $gpu --config config/citeseer-${ratio}-gcn.yaml
  python train.py --gpu_id $gpu --config config/cora-${ratio}-gcn.yaml
  python train.py --gpu_id $gpu --config config/pubmed-${ratio}-gcn.yaml
done

for ratio in "${ratios_arxiv[@]}"; do
  python train.py --gpu_id $gpu --config config/arxiv-${ratio}-gcn.yaml
done

for ratio in "${ratios_products[@]}"; do
  python train.py --gpu_id $gpu --config config/products-${ratio}-gcn.yaml
done

for ratio in "${ratios_flickr[@]}"; do
  python train.py --gpu_id $gpu --config config/flickr-${ratio}-gcn.yaml
done

for ratio in "${ratios_reddit[@]}"; do
  python train.py --gpu_id $gpu --config config/reddit-${ratio}-gcn.yaml
done
