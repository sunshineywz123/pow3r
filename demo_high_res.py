# Copyright (C) 2025-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

from ast import parse
import os
import os.path as osp
os.environ['PYOPENGL_PLATFORM'] = 'egl'
import numpy as np
import torch
import tempfile
import matplotlib.pyplot as pl
from copy import deepcopy

import pow3r.tools.path_to_dust3r
from dust3r.utils.device import todevice, to_numpy
from dust3r.utils.image import load_images
from dust3r.viz import rgb, SceneViz

from pow3r.model import inference as supr
from pow3r.tools.video_maker import (pyrender, Image, MovieMaker, CameraPose, 
    PointCloud, Text, Arrow, RoundedBoxWithText, ResizedImage, 
    ScreenShift, ScreenTrf, Rectangle, linear, smooth)


def save_ply(filename, pts, colors=None):
                # pts: (B, H, W, 3) or (H, W, 3)
                if pts.ndim == 4:
                    pts = pts[0]
                pts_flat = pts.reshape(-1, 3)
                if colors is not None:
                    if colors.ndim == 4:
                        colors = colors[0]
                    colors_flat = colors.reshape(-1, 3)
                else:
                    colors_flat = np.zeros_like(pts_flat, dtype=np.uint8)
                valid = np.isfinite(pts_flat).all(axis=1)
                pts_flat = pts_flat[valid]
                colors_flat = colors_flat[valid]
                with open(filename, 'w') as f:
                    f.write('ply\nformat ascii 1.0\n')
                    f.write(f'element vertex {len(pts_flat)}\n')
                    f.write('property float x\nproperty float y\nproperty float z\n')
                    f.write('property uchar red\nproperty uchar green\nproperty uchar blue\n')
                    f.write('end_header\n')
                    for p, c in zip(pts_flat, colors_flat):
                        f.write(f'{p[0]} {p[1]} {p[2]} {int(c[0])} {int(c[1])} {int(c[2])}\n')


def extract_data(
            pose1,
            pose2,
            img1 = 'assets/img1.jpg',
            img2 = 'assets/img2.jpg',
            ckpt_path = "/iag_ad_01/ad/yuanweizhong/ckpt/Pow3R_ViTLarge_BaseDecoder_512_linear.pth",
            resolution = 1280,
            device = 'cuda'):

    supr.DUMP_TMP_FOLDER = os.path.join("./","output")
    os.makedirs(supr.DUMP_TMP_FOLDER, exist_ok=True)
    print('saving temporary stuff in', supr.DUMP_TMP_FOLDER)
    if osp.isfile(osp.join(supr.DUMP_TMP_FOLDER,'done')):
        return supr.DUMP_TMP_FOLDER
    
    K = np.array([
        [7342.31982421875, 0.0, 1809.0699462890626],
        [0.0, 7341.9501953125, 1042.280029296875],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)
    # load images
    imgs_hd ,K= load_images([img1, img2], size=resolution,intrinsics = K)

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    crop_res = (384,512)

    view1, view2 = todevice(imgs_hd, device)

    cam_pose1 = torch.tensor([[[ 0.737833  , -0.03606968,  0.6740188 ,  2.77848096],
                        [-0.67421079,  0.00837751,  0.73849139,  3.42185495],
                        [-0.03228375, -0.99931406, -0.01813737,  0.50713872],
                        [ 0.        ,  0.        ,  0.        ,  1.        ]]],dtype=torch.float32).to(device)
    cam_pose2 = torch.tensor([[[ 0.69306368, -0.03160229,  0.72018326,  3.84426541],
                        [-0.72037877,  0.00675046,  0.69354795,  4.3419314 ],
                        [-0.02677928, -0.99947763, -0.01808712,  0.49484981],
                        [ 0.        ,  0.        ,  0.        ,  1.        ]]],dtype=torch.float32).to(device)

    with torch.no_grad():
        try:
            pred1, pred2 = np.load(supr.DUMP_TMP_FOLDER+'fine.npz', allow_pickle=True)['preds']

        except IOError:
            slider = supr.AsymmetricSliding(crop_res, bootstrap_depth='c2f_both', fix_rays='full', sparsify_depth=1.1)
            slider.load_from_checkpoint(ckpt)
            slider = slider.to(device)

            K1 = K2 = K
            def ensure_batch_view(view, K):
                view = {k: (v.clone() if isinstance(v, torch.Tensor) else deepcopy(v)) for k, v in view.items()}

                if isinstance(K, np.ndarray):
                    K = torch.tensor(K, dtype=view['img'].dtype, device=view['img'].device)
                if K.ndim == 2:
                    K = K[None].repeat(view['img'].shape[0], 1, 1)
                return view, K

            view1_, K1_ = ensure_batch_view(view1, K1)
            view2_, K2_ = ensure_batch_view(view2, K2)

            pred1, pred2 = to_numpy(slider.inference_with_info(
                view1_, view2_, 
                K1=K1_, 
                K2=K2_,
                cam1=cam_pose1,
                cam2=cam_pose2
            ))

            pts1 = pred1.get('pts3d', None)
            img1 = view1_['img'][0].cpu().numpy().transpose(1,2,0) if 'img' in view1_ else None
            if pts1 is not None:
                color1 = ((img1+1) * 255/2).astype(np.uint8) if img1 is not None else None
                save_ply(osp.join(supr.DUMP_TMP_FOLDER, 'pred1.ply'), pts1, color1)
            # 保存pred2
            pts2 = pred2.get('pts3d2', None)
            img2 = view2_['img'][0].cpu().numpy().transpose(1,2,0) if 'img' in view2_ else None
            if pts2 is not None:
                color2 = ((img2+1) * 255/2).astype(np.uint8) if img2 is not None else None
                save_ply(osp.join(supr.DUMP_TMP_FOLDER, 'pred2.ply'), pts2, color2)


    open(osp.join(supr.DUMP_TMP_FOLDER,'done'),'w')
    return supr.DUMP_TMP_FOLDER


def RGB8(img): 
    img = rgb(img.squeeze())
    assert img.ndim == 3, breakpoint()
    img = np.uint8(255*img + 0.5)
    return img

def norm_ptcloud( pts, factor=1, depth=1 ): 
    scale = factor / np.sqrt(pts.reshape(-1,3).var(axis=0).sum())
    pts = pts * scale
    pts[...,2] += depth - pts[...,2].mean()
    return pts

def between0and1( x ): 
    x = x - x.min()
    x /= x.max() 
    return x


def show_preds_3d(views, preds, max_grad=0.01, **kw): 
    views = to_numpy(views)
    preds = to_numpy(preds)

    def grad(pts3d):
        depth = pts3d[...,2]
        grad = np.gradient(depth)
        grad = np.sqrt(grad[0]**2 + grad[1]**2)
        return grad / depth

    viz = SceneViz()
    for i in range(len(views)):
        img1 = rgb(views[i]['img'][0])
        pred11 = preds[i].get('pts3d', preds[i].get('pts3d_in_other_view'))[0]
        conf = preds[i]['conf']
        mask = views[i].get('valid_mask', conf>1.5)[0]
        mask &= grad(pred11) < max_grad

        viz.add_pointcloud(pred11, img1, mask=mask)
    viz.show(**kw)


def parse_args():
    import argparse
    parser = argparse.ArgumentParser('Pow3R demo for high-res inference')

    parser.add_argument('--img1', type=str, default='/iag_ad_01/ad/yuanweizhong/datasets/senseauto/2024_09_08_07_53_23_pathway_pilotGtParser/camera/example_dataset/example_scene/images/1725782003499999845.jpg')
    parser.add_argument('--img2', type=str, default='/iag_ad_01/ad/yuanweizhong/datasets/senseauto/2024_09_08_07_53_23_pathway_pilotGtParser/camera/example_dataset/example_scene/images/1725782003799999885.jpg')
    parser.add_argument('--pose1',type=str,default="/iag_ad_01/ad/yuanweizhong/datasets/senseauto/2024_09_08_07_53_23_pathway_pilotGtParser/camera/example_dataset/example_scene/poses/1725782003499999850.txt")
    parser.add_argument('--pose2',type=str,default="/iag_ad_01/ad/yuanweizhong/datasets/senseauto/2024_09_08_07_53_23_pathway_pilotGtParser/camera/example_dataset/example_scene/poses/1725782003799999850.txt")
    parser.add_argument('--ckpt_path', type=str, default='/iag_ad_01/ad/yuanweizhong/ckpt/Pow3R_ViTLarge_BaseDecoder_512_linear.pth')
    
    parser.add_argument('--generate_frames', action='store_true', help='flag to generate a mp4 video')
    parser.add_argument('--video_dir', type=str, default='output/')

    parser.add_argument('--show_preds', action='store_true', help='visualize 3D reconstruction before generating the video')

    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()

    root = extract_data(args.pose1,args.pose2,args.img1, args.img2,ckpt_path=args.ckpt_path)

    if args.generate_frames:
        os.makedirs(args.video_dir, exist_ok=True)

    # sliding_video(root, generate_frames=args.generate_frames, video_dir=args.video_dir, show_preds=args.show_preds)

    if args.generate_frames:
        cmd = f'cd {args.video_dir}; ffmpeg -framerate 25 -i frame-%05d.jpg -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p output.mp4'
        print(cmd)
        os.system(cmd)
