#!/bin/bash
source activate /iag_ad_01/ad/yuanweizhong/miniconda/pow3r
python demo_high_res.py \
 --img1 /iag_ad_01/ad/yuanweizhong/datasets/senseauto/2024_09_08_07_53_23_pathway_pilotGtParser/camera/example_dataset/example_scene/images/1725782003499999845.jpg \
 --img2 /iag_ad_01/ad/yuanweizhong/datasets/senseauto/2024_09_08_07_53_23_pathway_pilotGtParser/camera/example_dataset/example_scene/images/1725782003799999885.jpg --pose1 /iag_ad_01/ad/yuanweizhong/datasets/senseauto/2024_09_08_07_53_23_pathway_pilotGtParser/camera/example_dataset/example_scene/poses/1725782003499999850.txt \
 --pose2 /iag_ad_01/ad/yuanweizhong/datasets/senseauto/2024_09_08_07_53_23_pathway_pilotGtParser/camera/example_dataset/example_scene/poses/1725782003799999850.txt \