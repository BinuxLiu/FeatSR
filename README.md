# FeatSR: Feature Super-resolution


```shell
source /root/miniconda3/etc/profile.d/conda.sh

# if the dataset have splited as train and val, use --use_predefined_split
python train_precomputed.py --image_dir ../data/cityscapes/leftImg8bit/ --precompute_dir ./features_cache/cityscapes/ --use_predefined_split --lambda_cos 1.0
python train_precomputed.py --image_dir ./datasets/SPair-71k/JPEGImages --precompute_dir ./features_cache/spair/ --lambda_cos 1.0
# FeatSR
python train.py --image_dir ./datasets/SPair-71k/JPEGImages
# Cityscapes Semantic Segmentation
python train_semantic.py --model denseaspp --backbone dinov3_vits_lvd --dataset citys --batch-size 32 --epochs 20 --use-upsampler
python eval_semantic.py --model denseaspp --backbone dinov3_vits_lvd --dataset citys
# SPair-71k
python eval_spair.py --dataroot ./datasets/SPair-71k --model_type vits_lvd --imsize 224
python eval_spair.py --dataroot ./datasets/SPair-71k --model_type vits_lvd  --imsize 224  --upsampler_path ./logs/models/upsampler_best_model.pth
# Visualization
python vis_feature.py --dataroot ../data/SPair-71k/JPEGImages/cat_cute/2008_003499.jpg --upsampler_path logs/models/upsampler_best_model_google_2.pth --output_dir vis/dinov3_google_2/ --imsize 224
python exp/demo.py --image_path ../data/image.jpg
```