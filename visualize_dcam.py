"""Inspect a trained DCAM using forward-only CUDA inference, without changing weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from utils.feature_heatmaps import (plan_inputs, resize_response, normalize_pair,
    heatmap_overlay, default_palette, load_gt, indexed_mask, panel)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--input', required=True, type=Path, help='512x512 image or selected image directory')
    p.add_argument('--output', required=True, type=Path, help='New/empty output directory')
    p.add_argument('--gt-dir', type=Path, help='Matching relative stems with .png extension')
    p.add_argument('--mask-encoding', choices=['index','binary255'], default='index')
    p.add_argument('--level', type=int, choices=[0,1,2], default=0, help='Select fem[0], fem[1] or fem[2]')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cmap', choices=['turbo','viridis','jet'], default='turbo')
    p.add_argument('--alpha', type=float, default=.45)
    p.add_argument('--save-arrays', action='store_true', help='Save native-resolution mean-absolute responses')
    return p


class DCAMCapture:
    """Hooks only observe tensors; no forward replacement or parameter update."""
    def __init__(self, module):
        self.maps = {}
        self.shapes = {}
        self.handles = []
        try:
            self.handles.append(module.project_high.register_forward_hook(self.capture('projected_deep')))
            self.handles.append(module.register_forward_hook(self.capture('dcam_output')))
        except Exception:
            self.close()
            raise

    def capture(self, name):
        def hook(module, inputs, output):
            self.shapes[name] = list(output.shape)
            # Copy only the reduced map, not full CxHxW features.
            self.maps[name] = output.detach().float().abs().mean(dim=1)[0].cpu().numpy().copy()
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main(args):
    if not 0 <= args.alpha <= 1:
        raise ValueError('alpha must be in [0,1]')
    # Check CUDA before constructing/loading the neural network; never fall back to CPU.
    import torch
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; no CPU neural-network inference')
    torch.cuda.set_device(device)
    from utils.runtime import load_model
    from utils.dataloader_medical import image_tensor
    from model.dynamic_fusion import CrossScaleDynamicModulation
    output = args.output.resolve()
    plan = plan_inputs(args.input, output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new/empty output directory; existing figures are preserved')
    if args.gt_dir:
        gt_root = args.gt_dir.resolve()
        if gt_root == output or gt_root in output.parents or output in gt_root.parents:
            raise ValueError('GT and output directories must be non-nested')
    else:
        gt_root = None
    model, checkpoint = load_model(args.weights, device)
    module = model.fem[args.level]
    if not isinstance(module, CrossScaleDynamicModulation):
        raise ValueError('Selected checkpoint does not enable DCAM; use dcam or another DCAM-enabled variant')
    classes = model.model_config['num_classes']
    # Preflight images and GT before creating any result files.
    for path,relative,_ in plan:
        with Image.open(path) as image:
            if image.size != (512,512) or image.n_frames != 1 or image.getexif().get(274,1) != 1:
                raise ValueError(f'Expected single-frame 512x512 image without EXIF rotation: {path}')
        if gt_root:
            load_gt(gt_root/relative.with_suffix('.png'), classes, (512,512), args.mask_encoding)
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(schema='dcam-feature-response-v1', weights_sha256=digest(args.weights),
        checkpoint_epoch_index=checkpoint.get('epoch'), model_config=model.model_config,
        source=str(args.input.resolve()), gt_root=str(gt_root) if gt_root else None,
        mask_encoding=args.mask_encoding, layer=f'fem.{args.level}', precision='FP32',
        aggregation='mean(abs(feature), channel)', normalization='joint min/max per image pair after upsampling',
        interpolation='bilinear', cmap=args.cmap, alpha=args.alpha,
        meaning='Projected deep feature H versus DCAM fused output Y; not baseline versus DCAM, not class attention or Grad-CAM',
        script_sha256=digest(__file__), images=[])
    capture = DCAMCapture(module)
    try:
        with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
            for index,(path,relative,destination) in enumerate(plan,1):
                capture.maps.clear(); capture.shapes.clear()
                with Image.open(path) as file:
                    image = file.convert('RGB')
                try:
                    logits = model(image_tensor(image)[None].to(device))
                except torch.OutOfMemoryError:
                    raise RuntimeError('CUDA OOM: no automatic resizing, tiling or CPU fallback') from None
                prediction = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
                before = resize_response(capture.maps['projected_deep'], image.size)
                after = resize_response(capture.maps['dcam_output'], image.size)
                bnorm,anorm,bounds = normalize_pair(before,after)
                before_image = heatmap_overlay(image,bnorm,args.cmap,args.alpha)
                after_image = heatmap_overlay(image,anorm,args.cmap,args.alpha)
                palette = default_palette(classes)
                images,titles = [image],['Input']
                if gt_root:
                    gt,palette = load_gt(gt_root/relative.with_suffix('.png'),classes,image.size,args.mask_encoding)
                    images.append(indexed_mask(gt,palette));titles.append('Ground truth')
                mask = indexed_mask(prediction,palette)
                images.extend([before_image,after_image,mask]);titles.extend(['Projected deep H','DCAM output Y','Prediction'])
                destination.mkdir(parents=True,exist_ok=True)
                before_image.save(destination/'projected_deep_overlay.jpg',quality=95)
                after_image.save(destination/'dcam_output_overlay.jpg',quality=95)
                mask.save(destination/'prediction.png')
                panel(images,titles).save(destination/'comparison.png')
                # Explicit shared colorbar, including degenerate all-constant maps.
                from matplotlib.figure import Figure
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.colors import Normalize
                from matplotlib.cm import ScalarMappable
                fig=Figure(figsize=(6,1.2));FigureCanvasAgg(fig)
                bar=fig.add_axes([.12,.5,.76,.22])
                vmin,vmax=bounds
                norm=Normalize(vmin,vmax if vmax>vmin else vmin+1)
                fig.colorbar(ScalarMappable(norm=norm,cmap=args.cmap),cax=bar,orientation='horizontal')
                bar.set_xlabel('Mean absolute feature response (shared H / Y scale)')
                if vmin==vmax:
                    bar.set_xticks([vmin]);bar.set_title('Constant pair: no spatial contrast',fontsize=9)
                fig.savefig(destination/'colorbar.png',dpi=160)
                if args.save_arrays:
                    for name,array in capture.maps.items():
                        np.save(destination/(name+'.npy'),array,allow_pickle=False)
                row=dict(image=relative.as_posix(),input_sha256=digest(path),feature_shapes=dict(capture.shapes),
                         shared_vmin=vmin,shared_vmax=vmax,output=str(destination.relative_to(output)),
                         palette=palette.tolist(), gt_sha256=digest(gt_root/relative.with_suffix('.png')) if gt_root else None)
                metadata['images'].append(row)
                # Commit metadata after each image, so partial batches remain traceable.
                temp=output/'run.json.tmp';temp.write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(output/'run.json')
                print(f'[{index}/{len(plan)}] {relative} | fem[{args.level}] | shared range {vmin:.5g}..{vmax:.5g}',flush=True)
    finally:
        capture.close()
    print(f'Saved DCAM figures: {output}',flush=True)


if __name__ == '__main__':
    main(parser().parse_args())
